#!/usr/bin/env python3
"""Compare pooled and segment-aware top-K policies on logged random candidates."""
import argparse
import importlib.util
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

SEED = 42
TOP_K = 5
MIN_CANDIDATES = 10
BOOTSTRAPS = 500
NOVELTY_GRID = (0.0, .01, .025, .05, .10)
MAX_LONG_VIEW_DROP = .01
NOVEL_TAG_THRESHOLD = .5
START = pd.Timestamp('2022-04-22')
TRAIN_END = pd.Timestamp('2022-04-29')
TEST_START = pd.Timestamp('2022-05-02')
END = pd.Timestamp('2022-05-09')
SEGMENTS = ('S01', 'S02')
METRICS = ['long_view_at5','watch_ratio_at5','like_rate_at5','hate_rate_at5',
           'unseen_tag_weight_at5','novel_tag_share_at5','qualified_discovery_at5',
           'valid_watch_share_at5']


def require(condition, message):
    if not condition:
        raise ValueError(message)


def import_script(path, name):
    require(path.is_file(), f'Missing prerequisite script: {path}')
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_inputs(db, profiles, features, s07, s08):
    import duckdb
    m07=import_script(s07,'prior_modeling')
    m08=import_script(s08,'prior_segmentation')
    # Recover the selected historical-only K=2 partition, using the original fit settings.
    h,t,unused_future,unused_pref=m08.load_data(db,profiles,features)
    del unused_future,unused_pref
    users=m08.build_user_features(h,t)
    x=StandardScaler().fit_transform(users[m08.CLUSTER_FEATURES])
    with threadpool_limits(limits=4):
        model=KMeans(n_clusters=2,n_init=20,random_state=SEED).fit(x)
    order=sorted(range(2),key=lambda j:(model.cluster_centers_[j,m08.CLUSTER_FEATURES.index('mean_watch_ratio')],j))
    labels={j:f'S{i+1:02d}' for i,j in enumerate(order)}
    users['segment_id']=[labels[j] for j in model.labels_]
    counts=users.segment_id.value_counts().to_dict()
    require(counts=={'S01':9179,'S02':8667},f'Historical segment counts differ from Step 08: {counts}')
    print(f'Reconstructed Step 08 segments: {counts}',flush=True)
    frame,tags=m07.load_data(db,features)
    frame=frame[frame.source_log.eq('random')].copy()
    require(len(frame)==881847,'Unexpected novel random exposure count')
    con=duckdb.connect(str(db),read_only=True)
    try:
        outcomes=con.execute('''
            SELECT s.source_log,s.source_row_number,f.time_ms,
                s.watch_ratio_capped,s.is_like,s.is_hate
            FROM read_parquet(?) s
            JOIN v_tab1_strict f ON s.source_log=f.source_log
                AND s.source_row_number=f.source_row_number
            WHERE s.source_log='random' AND NOT s.seen_in_history
        ''',[str(features)]).fetchdf()
    finally:
        con.close()
    require(len(outcomes)==len(frame),'Random outcome join count mismatch')
    frame=frame.merge(outcomes,on=['source_log','source_row_number'],validate='one_to_one')
    frame=frame.merge(users[['user_id','segment_id']],on='user_id',validate='many_to_one')
    require(len(frame)==881847,'Unexpected event count after segment join')
    require(frame.time_ms.notna().all(),'Missing timestamps')
    require(frame.is_like.isin([0,1]).all() and frame.is_hate.isin([0,1]).all(),'Invalid feedback labels')
    # Use first random encounter for each pair across the evaluation period.
    # This prevents duplicate user-video pairs from crossing train/validation/test.
    frame=frame.sort_values(['time_ms','source_row_number']).drop_duplicates(['user_id','video_id'],keep='first').reset_index(drop=True)
    require(not frame.duplicated(['user_id','video_id']).any(),'Repeated candidate pair')
    x,base,full=m07.make_features(frame,tags)
    cols=[c for c in full if c!='preference_score']
    # Use the prior coverage feature set. Preference score had no clear incremental value.
    require(len(cols)==54,'Unexpected coverage feature count')
    frame['novelty_weight']=np.where(x.has_content_tag.gt(0),
        1-frame.matched_tag_weight.clip(0,1),0.0)
    frame['novel_tag']=((frame.novelty_weight>=NOVEL_TAG_THRESHOLD-1e-9)&x.has_content_tag.gt(0)).astype('int8')
    frame['qualified_discovery']=(frame.novel_tag.astype(int)*frame.target.astype(int)).astype('int8')
    frame['valid_watch']=frame.watch_ratio_capped.notna().astype('int8')
    return frame,x[cols],counts


def split_masks(frame):
    d=frame.event_day
    masks={'train': d.ge(START)&d.lt(TRAIN_END),
           'validation': d.ge(TRAIN_END)&d.lt(TEST_START),
           'test': d.ge(TEST_START)&d.lt(END)}
    require(pd.DataFrame(masks).sum(axis=1).le(1).all(),'Time split overlap')
    return masks


def get_eval_pool(frame, mask):
    p=frame.loc[mask].copy()
    count=p.groupby('user_id').video_id.transform('size')
    p=p.loc[count>=MIN_CANDIDATES].copy()
    require(not p.duplicated(['user_id','video_id']).any(),'Repeated video in candidate pool')
    require(set(p.segment_id)==set(SEGMENTS),'Missing evaluation segment')
    require(p.groupby('user_id').size().ge(MIN_CANDIDATES).all(),'Insufficient candidate count')
    return p


def fit_models(frame,x,train):
    def gbdt():
        return HistGradientBoostingClassifier(max_iter=120,learning_rate=.08,max_leaf_nodes=31,
            min_samples_leaf=40,l2_regularization=1.0,early_stopping=False,random_state=SEED)
    def logistic():
        return make_pipeline(StandardScaler(),LogisticRegression(max_iter=400,random_state=SEED))
    models={}
    for key,msk,model in [('pooled_gbdt',train,gbdt())]+[
            (f'{s}_{name}',train & frame.segment_id.eq(s),cls())
            for s in SEGMENTS for name,cls in [('logistic',logistic),('gbdt',gbdt)]]:
        require(frame.loc[msk,'target'].nunique()==2,f'Single-class training data: {key}')
        print(f'Fitting {key} on {int(msk.sum()):,} randomized exposures...',flush=True)
        model.fit(x.loc[msk],frame.loc[msk,'target'])
        models[key]=model
    return models


def predictions(pool,x,models,segment):
    f=pool[pool.segment_id.eq(segment)].copy()
    for col,key in [('pooled','pooled_gbdt'),('local_logistic',segment+'_logistic'),('local_gbdt',segment+'_gbdt')]:
        f[col]=models[key].predict_proba(x.loc[f.index])[:,1]
    return f


def user_metrics(rows):
    p=rows.groupby('user_id',sort=True).agg(
        long_view_at5=('target','mean'),watch_ratio_at5=('watch_ratio_capped','mean'),
        like_rate_at5=('is_like','mean'),hate_rate_at5=('is_hate','mean'),
        unseen_tag_weight_at5=('novelty_weight','mean'),novel_tag_share_at5=('novel_tag','mean'),
        qualified_discovery_at5=('qualified_discovery','mean'),valid_watch_share_at5=('valid_watch','mean'))
    return p


def rank_policy(f,model,weight):
    # Tie breaking uses item ID only for deterministic ordering; it is not a predictor.
    tmp=f.assign(rank_score=f[model]+weight*f.novelty_weight)
    selected=tmp.sort_values(['user_id','rank_score','video_id'],ascending=[True,False,True],
                             kind='mergesort').groupby('user_id',sort=False).head(TOP_K)
    require(selected.groupby('user_id').size().eq(TOP_K).all(),'Incomplete top-K list')
    require(selected.user_id.nunique()==f.user_id.nunique(),'Missing ranked user')
    return user_metrics(selected)


def summarize(user):
    return {**{c:float(user[c].mean()) for c in METRICS},'users':len(user),
            'selected_slots':TOP_K*len(user),'watch_users':int(user.watch_ratio_at5.notna().sum())}


def choose_policy(f,segment):
    rows=[]
    for model in ('pooled','local_logistic','local_gbdt'):
        for weight in (NOVELTY_GRID if segment=='S02' else (0.,)):
            r=summarize(rank_policy(f,model,weight))
            rows.append(dict(segment_id=segment,model=model,novelty_lambda=weight,**r))
    table=pd.DataFrame(rows)
    pure=table[table.novelty_lambda.eq(0)].sort_values(
        ['long_view_at5','model'],ascending=[False,True],kind='mergesort')
    best=pure.iloc[0]
    local=pure[pure.model.ne('pooled')].iloc[0]
    # S02: maximize relevant new-tag discovery with a pre-set absolute engagement guardrail.
    if segment=='S02':
        floor=float(best.long_view_at5)-MAX_LONG_VIEW_DROP
        feasible=table[table.long_view_at5.ge(floor-1e-12)]
        chosen=feasible.sort_values(['qualified_discovery_at5','long_view_at5','novelty_lambda','model'],
            ascending=[False,False,True,True],kind='mergesort').iloc[0]
    else:
        floor=float(best.long_view_at5)
        chosen=best
    policy=dict(segment_id=segment,best_pure_model=str(best.model),
        best_local_model=str(local.model),adaptive_model=str(chosen.model),
        adaptive_novelty_lambda=float(chosen.novelty_lambda),
        validation_pure_long_view_at5=float(best.long_view_at5),
        validation_guardrail_floor=floor,
        validation_adaptive_long_view_at5=float(chosen.long_view_at5),
        validation_adaptive_discovery_at5=float(chosen.qualified_discovery_at5))
    return table,policy


def probability_metrics(f):
    y=f.target.to_numpy()
    require(len(np.unique(y))==2,'Single-class test candidate group')
    rows=[]
    for name in ('pooled','local_logistic','local_gbdt'):
        p=np.clip(f[name].to_numpy(),1e-7,1-1e-7)
        rows.append(dict(model=name,events=len(f),observed_rate=y.mean(),mean_prediction=p.mean(),
            roc_auc=roc_auc_score(y,p),average_precision=average_precision_score(y,p),
            log_loss=log_loss(y,p,labels=[0,1]),brier=brier_score_loss(y,p)))
    return rows


def compare_policies(user_sets,segment):
    base=user_sets['pooled_ranker'];rng=np.random.default_rng(SEED)
    rows=[]
    for name,other in user_sets.items():
        if name=='pooled_ranker':
            continue
        require(base.index.equals(other.index),'Evaluation user mismatch')
        for metric in METRICS:
            d=(other[metric]-base[metric]).dropna().to_numpy()
            if not len(d):continue
            samples=np.array([rng.choice(d,size=len(d),replace=True).mean() for _ in range(BOOTSTRAPS)])
            delta=float(d.mean())
            rows.append(dict(segment_id=segment,policy=name,metric=metric,paired_users=len(d),
                pooled_mean=float(base.loc[other[metric].notna() & base[metric].notna(),metric].mean()),
                comparison_mean=float(other.loc[other[metric].notna() & base[metric].notna(),metric].mean()),
                mean_delta=delta,ci95_low=float(np.quantile(samples,.025)),ci95_high=float(np.quantile(samples,.975)),
                extra_per_1000_selected_slots=1000*delta if metric in ('long_view_at5','qualified_discovery_at5') else np.nan))
    return rows


def experiment(frame,x):
    masks=split_masks(frame)
    val=get_eval_pool(frame,masks['validation']);test=get_eval_pool(frame,masks['test'])
    reports=[];split_rows=[]
    for split,mask in masks.items():
        for s in SEGMENTS:
            f=frame.loc[mask & frame.segment_id.eq(s)]
            pool=val if split=='validation' else test if split=='test' else None
            z=pool[pool.segment_id.eq(s)] if pool is not None else f
            split_rows.append(dict(split=split,segment_id=s,events=len(f),users=f.user_id.nunique(),
                eligible_pool_events=len(z),eligible_pool_users=z.user_id.nunique(),
                long_view_rate=f.target.mean(),mean_pool_candidates=len(z)/z.user_id.nunique()))
    print('\nCandidate pools:\n'+pd.DataFrame(split_rows).to_string(index=False),flush=True)
    tables=[];chosen=[];by_segment={};probs=[]
    with threadpool_limits(limits=4):
        models=fit_models(frame,x,masks['train'])
        # Policy choice uses validation only. No test results are consulted here.
        for s in SEGMENTS:
            v=predictions(val,x,models,s)
            table,policy=choose_policy(v,s)
            tables.append(table);chosen.append(policy)
        print('\nValidation-selected policies:\n'+pd.DataFrame(chosen).to_string(index=False),flush=True)
        for policy in chosen:
            s=policy['segment_id'];f=predictions(test,x,models,s)
            # Uniform policy reports the exact expected mean of the observed candidate pool.
            user_sets={'uniform_candidate_pool':user_metrics(f),
                       'pooled_ranker':rank_policy(f,'pooled',0),
                       'dedicated_ranker':rank_policy(f,policy['best_local_model'],0),
                       'adaptive_policy':rank_policy(f,policy['adaptive_model'],policy['adaptive_novelty_lambda'])}
            by_segment[s]=user_sets
            for row in probability_metrics(f):probs.append(dict(segment_id=s,**row))
    by_segment['ALL']={name:pd.concat([by_segment[s][name] for s in SEGMENTS]).sort_index()
                       for name in by_segment['S01']}
    impact=[]
    for s,user_sets in by_segment.items():
        for name,data in user_sets.items():
            reports.append(dict(segment_id=s,policy=name,**summarize(data)))
        impact.extend(compare_policies(user_sets,s))
    return dict(candidate_splits=pd.DataFrame(split_rows),validation_policy_grid=pd.concat(tables,ignore_index=True),
        selected_policies=pd.DataFrame(chosen),test_policy_metrics=pd.DataFrame(reports),
        paired_policy_impact=pd.DataFrame(impact),probability_metrics=pd.DataFrame(probs))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--db',type=Path,default=Path('data/processed/v1/taste.duckdb'))
    parser.add_argument('--profiles',type=Path,default=Path('data/processed/preference_v1/user_tag_profiles.parquet'))
    parser.add_argument('--features',type=Path,default=Path('data/processed/preference_v1/scored_interactions.parquet'))
    parser.add_argument('--output',type=Path,default=Path('reports/recommendation_v1'))
    parser.add_argument('--modeling-script',type=Path,default=Path(__file__).with_name('07_predictive_modeling_v2.py'))
    parser.add_argument('--segmentation-script',type=Path,default=Path(__file__).with_name('08_user_segmentation_v2.py'))
    args=parser.parse_args()
    db,profiles,features,out=(q.resolve() for q in (args.db,args.profiles,args.features,args.output))
    require(all(q.is_file() for q in (db,profiles,features)),'Missing input file')
    require(not out.exists(),f'Output already exists: {out}')
    require(not out.is_relative_to(Path('data').resolve()),'Report output must be outside data/')
    print('Loading validated data and rebuilding frozen historical segments...',flush=True)
    frame,x,counts=load_inputs(db,profiles,features,args.modeling_script.resolve(),args.segmentation_script.resolve())
    print(f'Unique novel randomized user-video pairs: {len(frame):,}',flush=True)
    reports=experiment(frame,x)
    summary=dict(segment_counts=counts,unique_novel_random_pairs=len(frame),top_k=TOP_K,
        min_candidates=MIN_CANDIDATES,novelty_grid=list(NOVELTY_GRID),novel_tag_threshold=NOVEL_TAG_THRESHOLD,
        allowed_validation_long_view_drop=MAX_LONG_VIEW_DROP,bootstrap_replicates=BOOTSTRAPS,seed=SEED,
        train='Apr 22-28 Random',validation='Apr 29-May 1 Random',test='May 2-8 Random',
        features=list(x.columns),
        notes=['Frozen historical K=2 segment assignments and coverage features; no preference score.',
               'Random-only training reduces mismatch with random evaluation; no current outcome as a feature.',
               'First observed randomized user-video encounter across period retained; novel relative to historical period.',
               'Users evaluated only when at least 10 distinct logged candidates exist in the split.',
               'Candidate sets span several days; not a simultaneous recommendation slate or full catalog.',
               'Top-five ranking uses logged outcomes for offline comparison; no propensity-weighted or causal policy value.',
               'Uniform candidate policy is the expected average of observed candidate outcomes, not a deployed system.',
               'Qualified discovery = observed long view on tagged item with at least half its tag weight unseen in historical profile.',
               'Unknown/missing tags are not counted as novelty. This is a proxy, not measured satisfaction or confirmed taste discovery.',
               'S01 selects highest validation Precision@5; S02 selects qualified discovery under 1 percentage point absolute engagement guardrail.',
               'All-model selection uses validation only; the test window was previously explored in earlier project steps.',
               'Impact per 1000 selected slots is offline descriptive difference, not business/revenue or causal lift.',
               'Bootstrap intervals resample paired users, conditional on trained policies; no multiplicity adjustment.',
               'No user IDs or row-level predictions are exported.'])
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.recommend-',dir=out.parent) as tmp:
        stage=Path(tmp)/'results';stage.mkdir()
        for name,report in reports.items():report.to_csv(stage/f'{name}.csv',index=False)
        (stage/'recommendation_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
        require(not out.exists(),'Output appeared during execution')
        stage.rename(out)
    print('\nHeld-out top-five policy metrics:\n'+reports['test_policy_metrics'].to_string(index=False),flush=True)
    impact=reports['paired_policy_impact']
    print('\nAdaptive policy vs pooled ranker (primary metrics):\n'+impact[
        impact.policy.eq('adaptive_policy')&impact.metric.isin(['long_view_at5','qualified_discovery_at5','hate_rate_at5'])
        ].to_string(index=False),flush=True)
    print(f'Segment-aware recommendation evaluation complete: {out}',flush=True)


if __name__=='__main__':
    main()
