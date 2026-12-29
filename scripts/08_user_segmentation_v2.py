#!/usr/bin/env python3
"""Segment historical users and validate segment behavior on future exposures."""
import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

SEED = 42
K_VALUES = range(2, 7)
MIN_SHARE = 0.05
MIN_STABILITY = 0.75
SILHOUETTE_SAMPLE = 3000
BOOTSTRAPS = 500
CLUSTER_FEATURES = ['log_history_n', 'mean_watch_ratio', 'long_view_rate',
                    'tag_entropy', 'affinity_rms']
EXPECTED_USERS = 17846
EXPECTED_NOVEL = 1069686
EXPECTED_TAGS = 46


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_tag_universe(tags, full_tag_ids):
    # The full catalog has 46 tags; eligible historical profiles may contain fewer.
    universe=set(full_tag_ids)
    require(len(universe)==EXPECTED_TAGS,'Unexpected full catalog tag universe')
    require(tags.tag_id.notna().all(),'Null profile tag ID')
    observed=set(tags.tag_id)
    require(bool(observed) and observed.issubset(universe),'Profile tags outside full catalog')
    return len(observed),sorted(universe-observed)


def load_data(db, profiles, features):
    import duckdb
    con = duckdb.connect(str(db), read_only=True)
    try:
        require(con.execute('SELECT count(*) FROM v_tab1_strict').fetchone()[0] == 2236264,
                'Unexpected validated database snapshot')
        h = con.execute('''
            SELECT f.user_id, count(*) AS history_n,
                count(DISTINCT CAST(f.event_date_local AS DATE)) AS active_days,
                count(DISTINCT f.video_id) AS unique_videos,
                avg(f.watch_ratio_capped) AS mean_watch_ratio,
                avg(f.long_view) AS long_view_rate, avg(f.is_like) AS like_rate
            FROM v_tab1_strict f JOIN dim_video v USING(video_id)
            WHERE f.source_log='historical' AND f.valid_watch_ratio_flag AND v.has_tag_flag
            GROUP BY f.user_id
        ''').fetchdf()
        tags = con.execute('SELECT user_id,tag_id,tag_support,tag_affinity FROM read_parquet(?)',
                           [str(profiles)]).fetchdf()
        catalog=con.execute('SELECT DISTINCT tag_id FROM bridge_video_tag').fetchdf()
        observed_count,missing_tags=validate_tag_universe(tags,catalog.tag_id)
        print(f'Catalog tags: {EXPECTED_TAGS}; observed eligible-profile tags: {observed_count}; absent profile tags: {missing_tags}',flush=True)
        require(len(tags)==248077 and tags.user_id.nunique()==EXPECTED_USERS,
                'Unexpected Step 06 user-tag profile snapshot')
        require(con.execute('SELECT count(*) FROM read_parquet(?)',[str(features)]).fetchone()[0]==1069786,
                'Unexpected Step 06 scored interaction snapshot')
        # Outcomes are loaded separately and never used for clustering or k selection.
        future = con.execute('''
            SELECT source_log,user_id,count(*) AS events,
                count(watch_ratio_capped) AS watch_n,
                coalesce(sum(watch_ratio_capped),0) AS watch_sum,
                sum(long_view) AS long_sum,sum(is_like) AS like_sum,sum(is_hate) AS hate_sum,
                count(*) FILTER (WHERE preference_score IS NOT NULL) AS scored_n
            FROM read_parquet(?) WHERE NOT seen_in_history
            GROUP BY source_log,user_id ORDER BY source_log,user_id
        ''',[str(features)]).fetchdf()
        pref = con.execute('''
            SELECT source_log,user_id,preference_group,count(*) AS n,
                avg(watch_ratio_capped) AS watch_rate,avg(long_view) AS long_rate,
                avg(is_like) AS like_rate
            FROM read_parquet(?)
            WHERE NOT seen_in_history AND valid_watch_ratio_flag
                AND preference_group IN ('positive','negative')
            GROUP BY source_log,user_id,preference_group HAVING count(*)>=3
            ORDER BY source_log,user_id,preference_group
        ''',[str(features)]).fetchdf()
    finally:
        con.close()
    require(int(future.events.sum())==EXPECTED_NOVEL,'Novel-event count mismatch')
    require(set(future.source_log)=={'standard','random'},'Unexpected evaluation sources')
    require(not future.duplicated(['source_log','user_id']).any(),'Duplicate future user/source')
    require(set(future.user_id).issubset(set(tags.user_id)),'Unknown future user')
    return h,tags,future,pref


def build_user_features(h,tags):
    require(not tags.duplicated(['user_id','tag_id']).any(),'Duplicate user/tag pair')
    require(tags.tag_support.gt(0).all() and tags.tag_affinity.notna().all(),'Invalid tag profile')
    require(tags.tag_id.notna().all() and 1<=tags.tag_id.nunique()<=EXPECTED_TAGS,'Invalid observed profile tag count')
    t=tags.copy()
    t['total_support']=t.groupby('user_id').tag_support.transform('sum')
    t['p']=t.tag_support/t.total_support
    t['entropy_term']=-t.p*np.log(t.p)
    t['affinity_square']=t.p*t.tag_affinity.pow(2)
    g=t.groupby('user_id',as_index=False).agg(tag_support=('tag_support','sum'),
        unique_tags=('tag_id','nunique'),tag_entropy=('entropy_term','sum'),
        affinity_variance_proxy=('affinity_square','sum'))
    # Normalize by the complete tag vocabulary; weights are fractional exposures.
    g['tag_entropy']=g.tag_entropy/np.log(EXPECTED_TAGS)
    g['affinity_rms']=np.sqrt(g.affinity_variance_proxy)
    users=h.merge(g,on='user_id',how='inner',validate='one_to_one').sort_values('user_id').reset_index(drop=True)
    require(len(users)==len(g),'Unmatched historical user')
    require(np.allclose(users.history_n,users.tag_support,rtol=1e-8,atol=1e-6),
            'Historical exposure and tag support reconciliation failed')
    require(users.history_n.ge(10).all(),'Insufficient historical support')
    users['log_history_n']=np.log1p(users.history_n)
    require(np.isfinite(users[CLUSTER_FEATURES].to_numpy()).all(),'Non-finite cluster features')
    require(users.tag_entropy.between(-1e-9,1+1e-9).all(),'Entropy out of bounds')
    return users


def choose_clusters(users):
    scaler=StandardScaler()
    x=scaler.fit_transform(users[CLUSTER_FEATURES])
    require(np.isfinite(x).all(),'Invalid standardized features')
    require((scaler.var_>0).all(),'Constant cluster feature')
    rng=np.random.default_rng(SEED)
    sample=rng.choice(len(x),min(len(x),SILHOUETTE_SAMPLE),replace=False)
    candidates=[]; fitted={}
    with threadpool_limits(limits=4):
        for k in K_VALUES:
            print(f'Evaluating k={k}...',flush=True)
            model=KMeans(n_clusters=k,n_init=20,random_state=SEED).fit(x)
            labels=model.labels_
            require(len(np.unique(labels))==k,f'Empty fitted cluster at k={k}')
            sizes=np.bincount(labels,minlength=k)
            require(len(np.unique(labels[sample]))>1,'Insufficient silhouette sample groups')
            score=silhouette_score(x[sample],labels[sample])
            stability=[]
            for seed in (43,44,45):
                other=KMeans(n_clusters=k,n_init=10,random_state=seed).fit_predict(x)
                stability.append(adjusted_rand_score(labels,other))
            candidates.append(dict(k=k,silhouette=score,inertia=model.inertia_,
                smallest_cluster_share=sizes.min()/len(x),largest_cluster_share=sizes.max()/len(x),
                mean_seed_ari=np.mean(stability),min_seed_ari=np.min(stability),
                eligible=bool(sizes.min()/len(x)>=MIN_SHARE and min(stability)>=MIN_STABILITY)))
            fitted[k]=model
    table=pd.DataFrame(candidates)
    eligible=table[table.eligible]
    if not eligible.empty:
        pool=eligible; rule='highest silhouette among size- and stability-eligible candidates'
    elif not table[table.smallest_cluster_share>=MIN_SHARE].empty:
        pool=table[table.smallest_cluster_share>=MIN_SHARE]
        rule='fallback: highest silhouette among size-eligible candidates; stability threshold not met'
    else:
        pool=table
        rule='fallback: highest silhouette; size and stability constraints not met'
    k=int(pool.sort_values(['silhouette','k'],ascending=[False,True]).iloc[0].k)
    table['selected']=table.k.eq(k)
    model=fitted[k]
    # Order neutral segment IDs by historical watch ratio, not future performance.
    order=sorted(range(k),key=lambda j:(model.cluster_centers_[j,CLUSTER_FEATURES.index('mean_watch_ratio')],j))
    name={j:f'S{i+1:02d}' for i,j in enumerate(order)}
    result=users.copy()
    result['segment_id']=[name[j] for j in model.labels_]
    profiles=result.groupby('segment_id',as_index=False).agg(
        users=('user_id','size'),mean_history_n=('history_n','mean'),median_history_n=('history_n','median'),
        mean_active_days=('active_days','mean'),mean_unique_videos=('unique_videos','mean'),
        mean_watch_ratio=('mean_watch_ratio','mean'),mean_long_view_rate=('long_view_rate','mean'),
        mean_like_rate=('like_rate','mean'),mean_unique_tags=('unique_tags','mean'),
        mean_tag_entropy=('tag_entropy','mean'),mean_affinity_rms=('affinity_rms','mean'))
    profiles['user_share']=profiles.users/len(result)
    centers=pd.DataFrame([dict(segment_id=name[j],**dict(zip(CLUSTER_FEATURES,model.cluster_centers_[j])))
                          for j in order])
    pca=PCA(n_components=2,random_state=SEED)
    coords=pca.fit_transform(x)
    # Release only aggregate coordinates, not row-level user points or IDs.
    points=pd.DataFrame({'segment_id':result.segment_id,'pc1':coords[:,0],'pc2':coords[:,1]})
    pc_centers=points.groupby('segment_id',as_index=False).agg(pc1=('pc1','mean'),pc2=('pc2','mean'),users=('pc1','size'))
    points['pc1_bin']=np.floor(points.pc1/.4)*.4+.2
    points['pc2_bin']=np.floor(points.pc2/.4)*.4+.2
    density=points.groupby(['segment_id','pc1_bin','pc2_bin'],as_index=False).size().rename(columns={'size':'users'})
    density=density[density.users>=10].copy()
    require(profiles.users.sum()==len(users),'Cluster population reconciliation failed')
    return result,table,profiles,centers,pc_centers,density,k,rule,pca.explained_variance_ratio_.tolist()


def attach_segments(future,users):
    f=future.merge(users[['user_id','segment_id']],on='user_id',how='left',validate='many_to_one')
    require(f.segment_id.notna().all(),'Missing future user segment')
    for rate,num,den in [('watch_rate','watch_sum','watch_n'),('long_rate','long_sum','events'),
                         ('like_rate','like_sum','events'),('hate_rate','hate_sum','events'),
                         ('coverage','scored_n','events')]:
        f[rate]=f[num]/f[den].replace(0,np.nan)
    return f


def summarize_future(f):
    rows=[]
    for (segment,source),g in f.groupby(['segment_id','source_log']):
        row=dict(segment_id=segment,source_log=source,users=g.user_id.nunique(),
                 events=int(g.events.sum()),valid_watch_events=int(g.watch_n.sum()),
                 mean_events_per_user=g.events.mean())
        for rate,num,den in [('watch_ratio','watch_sum','watch_n'),('long_view','long_sum','events'),
                             ('like','like_sum','events'),('hate','hate_sum','events'),
                             ('score_coverage','scored_n','events')]:
            denom=g[den].sum()
            row['event_'+rate]=g[num].sum()/denom if denom else np.nan
            row['user_'+rate]=(g[num]/g[den].replace(0,np.nan)).mean()
        rows.append(row)
    out=pd.DataFrame(rows)
    require(out.events.sum()==f.events.sum(),'Future segment event reconciliation failed')
    return out


def paired_gap(a,b,rng):
    d=np.asarray(a,dtype=float)-np.asarray(b,dtype=float)
    d=d[np.isfinite(d)]
    if len(d)<30:
        return len(d),float(d.mean()) if len(d) else np.nan,np.nan,np.nan
    samples=np.array([rng.choice(d,size=len(d),replace=True).mean() for _ in range(BOOTSTRAPS)])
    return len(d),float(d.mean()),float(np.quantile(samples,.025)),float(np.quantile(samples,.975))


def summarize_exposure_gap(f):
    s=f[f.source_log.eq('standard')]; r=f[f.source_log.eq('random')]
    paired=s.merge(r,on=['user_id','segment_id'],suffixes=('_standard','_random'),validate='one_to_one')
    rows=[];rng=np.random.default_rng(SEED)
    for segment,g in paired.groupby('segment_id'):
        for metric in ('watch_rate','long_rate','like_rate','hate_rate','coverage'):
            a=g[metric+'_standard']; b=g[metric+'_random']
            ok=a.notna() & b.notna(); a=a[ok]; b=b[ok]
            n,gap,lo,hi=paired_gap(a,b,rng)
            rows.append(dict(segment_id=segment,metric=metric,paired_users=n,
                standard_user_mean=a.mean(),random_user_mean=b.mean(),standard_minus_random=gap,
                ci95_low=lo,ci95_high=hi))
    return pd.DataFrame(rows)


def summarize_preference_gap(pref,users):
    f=pref.merge(users[['user_id','segment_id']],on='user_id',how='left',validate='many_to_one')
    require(f.segment_id.notna().all(),'Missing paired preference segment')
    p=f[f.preference_group.eq('positive')];n=f[f.preference_group.eq('negative')]
    pair=p.merge(n,on=['user_id','source_log','segment_id'],suffixes=('_pos','_neg'),validate='one_to_one')
    rows=[];rng=np.random.default_rng(SEED+1)
    for (segment,source),g in pair.groupby(['segment_id','source_log']):
        for metric in ('watch_rate','long_rate','like_rate'):
            a=g[metric+'_pos'];b=g[metric+'_neg'];ok=a.notna() & b.notna();a=a[ok];b=b[ok]
            size,gap,lo,hi=paired_gap(a,b,rng)
            rows.append(dict(segment_id=segment,source_log=source,metric=metric,paired_users=size,
                positive_user_mean=a.mean(),negative_user_mean=b.mean(),positive_minus_negative=gap,
                ci95_low=lo,ci95_high=hi))
    return pd.DataFrame(rows,columns=['segment_id','source_log','metric','paired_users','positive_user_mean',
        'negative_user_mean','positive_minus_negative','ci95_low','ci95_high'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--db',type=Path,default=Path('data/processed/v1/taste.duckdb'))
    p.add_argument('--profiles',type=Path,default=Path('data/processed/preference_v1/user_tag_profiles.parquet'))
    p.add_argument('--features',type=Path,default=Path('data/processed/preference_v1/scored_interactions.parquet'))
    p.add_argument('--output',type=Path,default=Path('reports/segmentation_v1'))
    args=p.parse_args()
    db,profiles,features,out=(q.resolve() for q in (args.db,args.profiles,args.features,args.output))
    require(all(q.is_file() for q in (db,profiles,features)),'Missing database or Step 06 parquet input')
    require(not out.exists(),f'Output already exists: {out}')
    require(not out.is_relative_to(Path('data').resolve()),'Report output must be outside data/')
    print('Loading historical features and separate future validation data...',flush=True)
    h,tags,future,pref=load_data(db,profiles,features)
    users=build_user_features(h,tags)
    require(len(users)==EXPECTED_USERS,'Unexpected eligible population')
    print(f'Clustering {len(users):,} historical user profiles...',flush=True)
    users,selection,profiles,centers,pc_centers,density,k,rule,variance=choose_clusters(users)
    f=attach_segments(future,users)
    future_summary=summarize_future(f)
    exposures=summarize_exposure_gap(f)
    preferences=summarize_preference_gap(pref,users)
    correlations=users[CLUSTER_FEATURES].corr().rename_axis('feature').reset_index()
    reports=dict(k_selection=selection,segment_profiles=profiles,standardized_centroids=centers,
        pca_centroids=pc_centers,pca_density=density,feature_correlations=correlations,
        future_segment_metrics=future_summary,paired_exposure_gap=exposures,
        paired_preference_validation=preferences)
    summary=dict(eligible_users=len(users),selected_k=k,selection_rule=rule,
        cluster_features=CLUSTER_FEATURES,full_catalog_tags=EXPECTED_TAGS,observed_profile_tags=int(tags.tag_id.nunique()),history_period='Apr 8-21, 2022',
        future_period='Apr 22-May 8, 2022',future_novel_interactions=int(f.events.sum()),
        min_cluster_share=MIN_SHARE,min_seed_ari=MIN_STABILITY,silhouette_sample=min(len(users),SILHOUETTE_SAMPLE),
        pca_explained_variance=variance,bootstrap_replicates=BOOTSTRAPS,seed=SEED,
        notes=['Full catalog checked against profile tag subset; entropy normalized by full tag catalog.',
               'Historical-only clustering features; future outcomes do not select k.',
               'Eligible population inherited from Step 06 and conditional on both exposure sources.',
               'Tag entropy describes observed exposure diversity, not intrinsic exploration intent.',
               'Affinity RMS is a support-weighted magnitude of shrunk affinity, not preference certainty.',
               'Feature scales are equal after standardization; correlated features may overweight engagement.',
               'Seed ARI checks initialization stability, not temporal or external stability.',
               'Future comparisons are descriptive; no new causal or blind-test claims.',
               'Watch ratios use valid watch outcomes; other engagement rates use all novel events.',
               'Paired preference comparisons require at least three valid exposures per group.',
               'Intervals are user-bootstrap descriptive intervals; no multiplicity correction.',
               'PCA density suppresses cells with fewer than 10 users; no row-level IDs exported.'])
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.segments-',dir=out.parent) as tmp:
        stage=Path(tmp)/'results';stage.mkdir()
        for name,report in reports.items():report.to_csv(stage/f'{name}.csv',index=False)
        (stage/'segmentation_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
        require(not out.exists(),'Output appeared during execution')
        stage.rename(out)
    print('\nK selection:\n'+selection.to_string(index=False),flush=True)
    print(f'\nSelected k={k}: {rule}',flush=True)
    print('\nHistorical segment profiles:\n'+profiles.to_string(index=False),flush=True)
    cols=['segment_id','source_log','users','events','user_watch_ratio','user_long_view','user_like','user_score_coverage']
    print('\nFuture segment metrics (user-weighted):\n'+future_summary[cols].to_string(index=False),flush=True)
    print('\nRandom within-user preference validation:\n'+preferences[preferences.source_log.eq('random')].to_string(index=False),flush=True)
    print(f'User segmentation complete: {out}',flush=True)


if __name__=='__main__':
    main()
