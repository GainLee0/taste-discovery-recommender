#!/usr/bin/env python3
"""Evaluate historical preference features for future long-view prediction."""
import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             log_loss, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

SEED = 42
TRAIN_END = pd.Timestamp('2022-04-29')
TEST_START = pd.Timestamp('2022-05-02')
EVAL_START = pd.Timestamp('2022-04-22')
EVAL_END = pd.Timestamp('2022-05-09')
BOOTSTRAPS = 500


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_data(db, features):
    import duckdb
    con = duckdb.connect(str(db), read_only=True)
    try:
        count = con.execute('SELECT count(*) FROM v_tab1_strict').fetchone()[0]
        require(count == 2236264, 'Unexpected validated snapshot count')
        count = con.execute('SELECT count(*) FROM read_parquet(?)', [str(features)]).fetchone()[0]
        require(count == 1069786, 'Unexpected Step 06 feature snapshot count')
        # Recover event dates and known video duration; use no current engagement as a feature.
        frame = con.execute('''
            WITH history AS (
                SELECT f.user_id, avg(f.long_view) AS historical_long_rate
                FROM v_tab1_strict f JOIN dim_video v USING(video_id)
                WHERE f.source_log='historical' AND f.valid_watch_ratio_flag
                    AND v.has_tag_flag GROUP BY f.user_id
            )
            SELECT s.source_log,s.source_row_number,s.user_id,s.video_id,
                CAST(f.event_date_local AS DATE) AS event_day,
                s.history_n,s.user_watch_baseline,h.historical_long_rate,
                f.duration_ms,s.matched_tag_weight,s.preference_score,
                s.long_view AS target,
                (s.long_view=f.long_view AND s.user_id=f.user_id AND s.video_id=f.video_id)
                    AS key_label_match
            FROM read_parquet(?) s
            JOIN v_tab1_strict f ON s.source_log=f.source_log
                AND s.source_row_number=f.source_row_number
            JOIN history h ON s.user_id=h.user_id
            WHERE NOT s.seen_in_history
            ORDER BY s.source_log,s.source_row_number
        ''', [str(features)]).fetchdf()
        tags = con.execute('SELECT video_id,tag_id,tag_weight FROM bridge_video_tag').fetchdf()
    finally:
        con.close()
    require(len(frame)==1069686, f'Unexpected novel event count: {len(frame)}')
    require(not frame.duplicated(['source_log','source_row_number']).any(), 'Duplicate event key')
    require(frame.key_label_match.fillna(False).all(), 'Feature/label key mismatch')
    require(frame.target.isin([0,1]).all(), 'Non-binary or missing long-view label')
    require(frame.event_day.notna().all(), 'Missing event date')
    require(tags.tag_id.nunique()==46, 'Unexpected tag inventory')
    frame['event_day'] = pd.to_datetime(frame.event_day)
    frame['target'] = frame.target.astype('int8')
    return frame, tags


def make_features(frame, tags):
    # The ordinary baseline contains user history and content features, not user/video IDs.
    x = pd.DataFrame(index=frame.index)
    x['log_history_n'] = np.log1p(frame.history_n)
    x['historical_watch_ratio'] = frame.user_watch_baseline
    x['historical_long_rate'] = frame.historical_long_rate
    duration = pd.to_numeric(frame.duration_ms, errors='coerce')
    known = duration.notna() & (duration > 0)
    x['log_duration_seconds'] = np.log1p(duration.where(known, 0) / 1000)
    x['duration_missing'] = (~known).astype(float)
    weights = tags.pivot(index='video_id', columns='tag_id', values='tag_weight').fillna(0)
    weights.columns = [f'tag_{t}' for t in weights.columns]
    tag_features = weights.reindex(frame.video_id, fill_value=0).reset_index(drop=True)
    tag_features.index = frame.index
    x = pd.concat([x,tag_features],axis=1)
    x['has_content_tag'] = (tag_features.sum(axis=1)>0).astype(float)
    base = list(x.columns)
    # Explicit missingness preserves rows without a usable preference score.
    x['matched_tag_weight'] = frame.matched_tag_weight.fillna(0)
    x['preference_available'] = frame.preference_score.notna().astype(float)
    x['preference_score'] = frame.preference_score.fillna(0)
    require(np.isfinite(x.to_numpy()).all(),'Non-finite model features')
    return x.astype('float32'),base,list(x.columns)


def get_splits(frame):
    day=frame.event_day
    standard=frame.source_log.eq('standard')
    random=frame.source_log.eq('random')
    splits={
        'train_standard': standard & day.ge(EVAL_START) & day.lt(TRAIN_END),
        'validation_standard': standard & day.ge(TRAIN_END) & day.lt(TEST_START),
        'test_standard':standard & day.ge(TEST_START) & day.lt(EVAL_END),
        'test_random':random & day.ge(TEST_START) & day.lt(EVAL_END),
    }
    require(pd.DataFrame(splits).sum(axis=1).le(1).all(),'Overlapping splits')
    summary=[]
    for name,mask in splits.items():
        group=frame.loc[mask]
        require(len(group)>0 and group.target.nunique()==2, f'Empty or single-class split: {name}')
        summary.append(dict(split=name,events=len(group),users=group.user_id.nunique(),
                            start=str(group.event_day.min().date()),end=str(group.event_day.max().date()),
                            positive_rate=group.target.mean(),
                            preference_coverage=group.preference_score.notna().mean()))
    require(frame.loc[splits['train_standard'],'event_day'].max() <
            frame.loc[splits['validation_standard'],'event_day'].min(),'Train/validation time overlap')
    for name in ('test_standard','test_random'):
        require(frame.loc[splits['validation_standard'],'event_day'].max() <
                frame.loc[splits[name],'event_day'].min(),'Validation/test time overlap')
    return splits,pd.DataFrame(summary)


def user_auc(y,p,users):
    # Mann-Whitney rank identity; mean AUC over users with both label classes.
    t=pd.DataFrame({'user':np.asarray(users),'y':np.asarray(y,dtype=np.int64),'p':np.asarray(p,dtype=float)})
    t['positive_rank']=t.groupby('user').p.rank(method='average')*t.y
    agg=t.groupby('user').agg(n=('y','size'),positive=('y','sum'),rank_sum=('positive_rank','sum'))
    agg['positive']=agg.positive.astype('int64')
    agg['negative']=agg.n.astype('int64')-agg.positive
    agg=agg[(agg.positive>0)&(agg.negative>0)]
    if agg.empty:
        return np.nan,0
    auc=(agg.rank_sum-agg.positive*(agg.positive+1)/2)/(agg.positive*agg.negative)
    require(auc.between(-1e-12,1+1e-12).all(),'Invalid per-user AUC')
    return float(auc.mean()),len(auc)


def measures(y,p,users):
    p=np.clip(np.asarray(p,dtype=float),1e-7,1-1e-7)
    y=np.asarray(y)
    a,n=user_auc(y,p,users)
    return dict(roc_auc=roc_auc_score(y,p),average_precision=average_precision_score(y,p),
                log_loss=log_loss(y,p,labels=[0,1]),brier=brier_score_loss(y,p),
                user_mean_auc=a,users_with_both_labels=n)


def bootstrap_loss_gain(y,base,full,users):
    # Positive base-minus-full loss indicates better probability estimates with preferences.
    y=np.asarray(y,dtype=float)
    def losses(p):
        p=np.clip(p,1e-7,1-1e-7)
        return -(y*np.log(p)+(1-y)*np.log1p(-p))
    t=pd.DataFrame({'user':np.asarray(users),'gain':losses(base)-losses(full)})
    group=t.groupby('user').gain.agg(['sum','size'])
    gains=group['sum'].to_numpy(); sizes=group['size'].to_numpy()
    rng=np.random.default_rng(SEED)
    samples=np.empty(BOOTSTRAPS)
    for i in range(BOOTSTRAPS):
        idx=rng.integers(0,len(group),size=len(group))
        samples[i]=gains[idx].sum()/sizes[idx].sum()
    return float(gains.sum()/sizes.sum()),float(np.quantile(samples,.025)),float(np.quantile(samples,.975))


def experiment(frame,tags):
    x,base,full=make_features(frame,tags)
    coverage=[c for c in full if c!='preference_score']
    splits,split_summary=get_splits(frame)
    train=splits['train_standard']
    y_train=frame.loc[train,'target']
    prior=float(y_train.mean())
    specifications={
        'logistic_base':(make_pipeline(StandardScaler(),LogisticRegression(max_iter=400,random_state=SEED)),base),
        'logistic_coverage':(make_pipeline(StandardScaler(),LogisticRegression(max_iter=400,random_state=SEED)),coverage),
        'logistic_preference':(make_pipeline(StandardScaler(),LogisticRegression(max_iter=400,random_state=SEED)),full),
        'gbdt_base':(HistGradientBoostingClassifier(max_iter=120,learning_rate=.08,max_leaf_nodes=31,
            min_samples_leaf=40,l2_regularization=1.0,early_stopping=False,random_state=SEED),base),
        'gbdt_coverage':(HistGradientBoostingClassifier(max_iter=120,learning_rate=.08,max_leaf_nodes=31,
            min_samples_leaf=40,l2_regularization=1.0,early_stopping=False,random_state=SEED),coverage),
        'gbdt_preference':(HistGradientBoostingClassifier(max_iter=120,learning_rate=.08,max_leaf_nodes=31,
            min_samples_leaf=40,l2_regularization=1.0,early_stopping=False,random_state=SEED),full),
    }
    print('\nTime-based splits:\n'+split_summary.to_string(index=False),flush=True)
    with threadpool_limits(limits=4):
        for name,(model,columns) in specifications.items():
            print(f'Fitting {name}...',flush=True)
            model.fit(x.loc[train,columns],y_train)
        metrics=[]; gains=[]; calibration=[]
        for split,mask in splits.items():
            if split=='train_standard':
                continue
            f=frame.loc[mask]
            preds={
                'global_baseline':np.full(len(f),prior),
                'historical_user_baseline':f.historical_long_rate.to_numpy(float),
            }
            for name,(model,columns) in specifications.items():
                preds[name]=model.predict_proba(x.loc[mask,columns])[:,1]
            print(f'Evaluating {split} ({len(f):,} events)...',flush=True)
            cohorts={'all':np.ones(len(f),dtype=bool),'scorable':f.preference_score.notna().to_numpy(),
                     'unscorable':f.preference_score.isna().to_numpy()}
            for cohort,idx in cohorts.items():
                y=f.target.to_numpy()[idx]; u=f.user_id.to_numpy()[idx]
                if len(y)==0 or len(np.unique(y))<2:
                    continue
                for name,p in preds.items():
                    measured=measures(y,p[idx],u)
                    if name in ('global_baseline','historical_user_baseline') and measured['users_with_both_labels']:
                        require(abs(measured['user_mean_auc']-0.5)<1e-12,'Constant within-user baseline AUC is not 0.5')
                    metrics.append(dict(split=split,cohort=cohort,model=name,events=len(y),
                                        positive_rate=y.mean(),**measured))
                # Cluster bootstrap on the primary all-event cohort only.
                if cohort=='all':
                    for algo in ('logistic','gbdt'):
                        for contrast,left,right in [('base_to_coverage','base','coverage'),('coverage_to_full','coverage','preference'),('base_to_full','base','preference')]:
                            b=preds[algo+'_'+left][idx]; a=preds[algo+'_'+right][idx]
                            est,lo,hi=bootstrap_loss_gain(y,b,a,u)
                            gains.append(dict(split=split,algorithm=algo,contrast=contrast,events=len(y),
                                users=len(np.unique(u)),log_loss_gain=est,ci95_low=lo,ci95_high=hi))
                if cohort=='all':
                    for name,p in preds.items():
                        p=np.clip(p[idx],0,1)
                        bins=np.minimum((p*10).astype(int),9)
                        tab=pd.DataFrame({'bin':bins,'p':p,'y':y}).groupby('bin').agg(
                            events=('y','size'),mean_prediction=('p','mean'),observed_rate=('y','mean'))
                        for r in tab.reset_index().itertuples(index=False):
                            calibration.append(dict(split=split,model=name,bin=int(r.bin),
                                events=int(r.events),mean_prediction=r.mean_prediction,observed_rate=r.observed_rate))
    m=pd.DataFrame(metrics)
    ablation=[]
    for (split,cohort),group in m.groupby(['split','cohort']):
        g=group.set_index('model')
        for algo in ('logistic','gbdt'):
            for contrast,left,right in [('base_to_coverage','base','coverage'),('coverage_to_full','coverage','preference'),('base_to_full','base','preference')]:
                b=g.loc[algo+'_'+left]; a=g.loc[algo+'_'+right]
                ablation.append(dict(split=split,cohort=cohort,algorithm=algo,contrast=contrast,events=int(a.events),
                    auc_base=b.roc_auc,auc_preference=a.roc_auc,auc_delta=a.roc_auc-b.roc_auc,
                    ap_base=b.average_precision,ap_preference=a.average_precision,
                    ap_delta=a.average_precision-b.average_precision,
                    log_loss_base=b.log_loss,log_loss_preference=a.log_loss,
                    log_loss_gain=b.log_loss-a.log_loss,user_auc_base=b.user_mean_auc,
                    user_auc_preference=a.user_mean_auc,user_auc_delta=a.user_mean_auc-b.user_mean_auc))
    coefficients=[]
    for name in ('logistic_base','logistic_coverage','logistic_preference'):
        model,cols=specifications[name]
        for feature,value in zip(cols,model.named_steps['logisticregression'].coef_[0]):
            coefficients.append(dict(model=name,feature=feature,standardized_coefficient=float(value)))
    return ({'split_summary':split_summary,'model_metrics':m,'ablation_results':pd.DataFrame(ablation),
             'bootstrap_log_loss':pd.DataFrame(gains),'calibration':pd.DataFrame(calibration),
             'logistic_coefficients':pd.DataFrame(coefficients)},base,full,
            int((~pd.DataFrame(splits).any(axis=1)).sum()))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--db',type=Path,default=Path('data/processed/v1/taste.duckdb'))
    p.add_argument('--features',type=Path,default=Path('data/processed/preference_v1/scored_interactions.parquet'))
    p.add_argument('--output',type=Path,default=Path('reports/modeling_v2'))
    args=p.parse_args()
    db,features,out=args.db.resolve(),args.features.resolve(),args.output.resolve()
    require(db.is_file() and features.is_file(),'Missing database or Step 06 feature file')
    require(not out.exists(),f'Output already exists: {out}')
    require(not out.is_relative_to(Path('data').resolve()),'Report output must be outside data/')
    # Regression test: tied scores must give exactly 0.5 even for large per-user counts.
    y=np.array([1]*40+[0]*40,dtype=np.int8)
    require(user_auc(y,np.full(80,0.5),np.zeros(80,dtype=int))==(0.5,1),'User AUC tie regression failed')
    require(user_auc(y,y.astype(float),np.zeros(80,dtype=int))==(1.0,1),'User AUC perfect ranking regression failed')
    print('Loading validated feature snapshot...',flush=True)
    frame,tags=load_data(db,features)
    reports,base,full,excluded=experiment(frame,tags)
    summary=dict(target='long_view',primary_split='test_random',primary_cohort='all',
        novel_events=len(frame),not_used_by_chronological_design=excluded,
        baseline_features=base,added_preference_features=[c for c in full if c not in base],
        train_positive_rate=float(reports['split_summary'].iloc[0].positive_rate),
        train_window='2022-04-22 to 2022-04-28 standard only',
        validation_window='2022-04-29 to 2022-05-01 standard only',
        test_window='2022-05-02 to 2022-05-08 standard and random separately',
        seed=SEED,bootstrap_replicates=BOOTSTRAPS,
        note=['V2 corrects integer overflow in per-user AUC and adds coverage-only ablation.',
              'Coverage-only experiment is exploratory and was motivated by the V1 test results; not independent confirmation.',
              'All preference/history features frozen at historical cutoff.',
              'Labels from current events are never input features; no raw IDs or source policy used as predictors.',
              'Eligibility is conditional on presence in both exposure logs, inherited from Step 06; not a cold-start benchmark.',
              'All novel events included regardless of watch-ratio validity.',
              'Video tags/duration treated as content metadata available at exposure; tag as-of history is unverified.',
              'Fixed hyperparameters; validation is diagnostic only; no tuning or refitting on test.',
              'Random data previously examined in Step 06; held out from model fitting, not a pristine blind test.',
              'Average precision is reported, not trapezoidal PR-AUC.',
              'User-cluster bootstrap is conditional on fitted models and observed users; no causal claim.',
              'GBDT is scikit-learn HistGradientBoostingClassifier. No row-level data exported.'])
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.modeling-',dir=out.parent) as tmp:
        stage=Path(tmp)/'results'; stage.mkdir()
        for name,report in reports.items():
            report.to_csv(stage/f'{name}.csv',index=False)
        (stage/'modeling_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
        require(not out.exists(),'Output appeared during execution')
        stage.rename(out)
    print('\nPrimary test metrics (all novel random exposures):',flush=True)
    m=reports['model_metrics']
    print(m[(m.split=='test_random')&(m.cohort=='all')].to_string(index=False),flush=True)
    a=reports['ablation_results']
    print('\nPrimary ablation results:\n'+a[(a.split=='test_random')&(a.cohort=='all')].to_string(index=False),flush=True)
    print('\nBootstrap log-loss gain:\n'+reports['bootstrap_log_loss'].to_string(index=False),flush=True)
    print(f'Predictive modeling complete: {out}',flush=True)


if __name__=='__main__':
    main()
