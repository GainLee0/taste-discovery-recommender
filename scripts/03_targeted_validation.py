"""Read-only targeted validation for KuaiRand-Pure. Requires pandas and numpy."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

FILES = {'historical':'log_standard_4_08_to_4_21_pure.csv', 'standard':'log_standard_4_22_to_5_08_pure.csv', 'random':'log_random_4_22_to_5_08_pure.csv'}
KEY = ['user_id','video_id','time_ms','tab']
FLAGS = ['is_click','is_like','is_follow','is_comment','is_forward','is_hate','long_view','is_profile_enter']

def counts(s):
    return {str(k):int(v) for k,v in s.value_counts(dropna=False).items()}

def metrics(df):
    valid = df.duration_ms.gt(0) & df.play_time_ms.ge(0)
    ratio = df.loc[valid,'play_time_ms']/df.loc[valid,'duration_ms']
    return {'rows':len(df), 'valid_ratio_rows':int(valid.sum()), 'mean_capped_ratio':float(ratio.clip(upper=1).mean()) if len(ratio) else None, 'signal_rates':{c:float(df[c].mean()) if len(df) else None for c in FLAGS}}

def audit(df, name, videos):
    # Exact duplicates are removed only from an in-memory comparison copy.
    clean = df.drop_duplicates()
    conflicts = clean[clean.duplicated(KEY,keep=False)]
    grouped = conflicts.groupby(KEY,dropna=False)
    varying = grouped[[c for c in df if c not in KEY]].nunique(dropna=False).gt(1)
    conflict_summary = {'groups':len(varying),'rows':len(conflicts),'extra_rows':len(conflicts)-len(varying), 'varying_column_group_counts':{c:int(v) for c,v in varying.sum().items()}, 'examples':json.loads(conflicts.head(12).to_json(orient='records'))}
    # Test alternative encodings without changing source time values.
    local = pd.to_datetime(df.time_ms,unit='ms',utc=True).dt.tz_convert('Asia/Shanghai')
    utc = local.dt.tz_convert('UTC')
    source_date = pd.to_datetime(df.date.astype(str),format='%Y%m%d',errors='coerce')
    hm = pd.to_numeric(df.hourmin,errors='coerce')
    time_report = {'hourmin_min':float(hm.min()),'hourmin_max':float(hm.max()),'hourmin_unique':int(hm.nunique()),'hourmin_top_values':{str(k):int(v) for k,v in hm.value_counts().head(20).items()},'comparisons':{}}
    for label,ts in [('UTC',utc),('Asia/Shanghai',local)]:
        date_diff = (source_date-ts.dt.tz_localize(None).dt.normalize()).dt.days
        hour, minute = ts.dt.hour,ts.dt.minute
        time_report['comparisons'][label] = {'date_offset_days_source_minus_timestamp':counts(date_diff),'hhmm_matches':int(hm.eq(hour*100+minute).sum()),'minutes_since_midnight_matches':int(hm.eq(hour*60+minute).sum()),'hour_matches':int(hm.eq(hour).sum()),'hhmmss_matches':int(hm.eq(hour*10000+minute*100+ts.dt.second).sum())}
    boundary = pd.Timestamp('2022-04-22',tz='Asia/Shanghai')
    time_report['rows_before_local_cutoff']=int(local.lt(boundary).sum())
    time_report['rows_on_or_after_local_cutoff']=int(local.ge(boundary).sum())
    mismatch = source_date.ne(local.dt.tz_localize(None).dt.normalize())
    sample = df.loc[mismatch,['date','hourmin','time_ms']].head(12).copy()
    sample['local_timestamp']=local.loc[sample.index].astype(str)
    time_report['date_mismatch_examples']=json.loads(sample.to_json(orient='records'))
    meta = df.video_id.map(videos.set_index('video_id').video_duration)
    zero = df.duration_ms.eq(0)
    missing = meta.isna()
    duration = {'zero_and_missing':int((zero&missing).sum()),'zero_only':int((zero&~missing).sum()),'missing_only':int((~zero&missing).sum()),'neither':int((~zero&~missing).sum())}
    # Compare three policies without treating candidate keys as confirmed event IDs.
    policies={'raw':df,'exact_deduplicated':clean,'exclude_all_conflicting_keys':clean.loc[~clean.duplicated(KEY,keep=False)]}
    results={p:{'all_tabs':metrics(x),'tab1':metrics(x[x.tab.eq(1)])} for p,x in policies.items()}
    return {'duplicates':conflict_summary,'exact_duplicate_extras':len(df)-len(clean),'time':time_report,'duration_alignment':duration,'policy_comparison':results}, clean

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('data/raw/KuaiRand-Pure/data'))
    args=parser.parse_args()
    videos=pd.read_csv(args.root/'video_features_basic_pure.csv')
    users=pd.read_csv(args.root/'user_features_pure.csv',usecols=['user_id'])
    if videos.video_id.duplicated().any() or users.user_id.duplicated().any():
        raise ValueError('Dimension IDs must be unique.')
    report={'scope':'Read-only diagnostics; no event deletion on disk or causal claims','logs':{}}
    profiles=pd.DataFrame(index=pd.Index(users.user_id,name='user_id'))
    # Deduplicate tag tokens and validate fractional weights.
    tags=videos.tag.astype('string').map(lambda x:sorted(set(t.strip() for t in x.split(',') if t.strip())) if pd.notna(x) else [])
    bridge=pd.DataFrame({'video_id':videos.video_id,'tag':tags}).explode('tag').dropna()
    bridge['weight']=1/bridge.groupby('video_id').tag.transform('size')
    weight_sums=bridge.groupby('video_id').weight.sum()
    report['category_bridge']={'rows':len(bridge),'tagged_videos':len(weight_sums),'untagged_videos':len(videos)-len(weight_sums),'unique_tags':int(bridge.tag.nunique()),'duplicate_pairs':int(bridge.duplicated(['video_id','tag']).sum()),'weight_sum_failures':int((~np.isclose(weight_sums,1)).sum()),'non_numeric_tokens':sorted(bridge.loc[~bridge.tag.str.fullmatch(r'\d+'),'tag'].unique().tolist())}
    for name,filename in FILES.items():
        print(f'Validating {name} ...',flush=True)
        df=pd.read_csv(args.root/filename,low_memory=False)
        report['logs'][name],clean=audit(df,name,videos)
        for label,x in [('all',clean),('tab1',clean[clean.tab.eq(1)])]:
            profiles[f'{name}_{label}']=x.groupby('user_id').size().reindex(profiles.index,fill_value=0)
            valid=x.duration_ms.gt(0)&x.play_time_ms.ge(0)&x.video_id.isin(weight_sums.index)
            profiles[f'{name}_{label}_valid_tagged']=x[valid].groupby('user_id').size().reindex(profiles.index,fill_value=0)
    report['eligibility']={}
    for label in ['all','tab1']:
        h,s,r=[profiles[f'{n}_{label}'] for n in FILES]
        hv=profiles[f'historical_{label}_valid_tagged']
        paired=s.gt(0)&r.gt(0)
        report['eligibility'][label]={'paired_users':int(paired.sum()),'all_three_users':int((paired&h.gt(0)).sum()),'thresholds':[{'minimum_history':k,'history_users':int(h.ge(k).sum()),'paired_with_history':int((paired&h.ge(k)).sum()),'paired_with_valid_tagged_history':int((paired&hv.ge(k)).sum())} for k in [1,5,10,20,30,50,100]]}
    print('\n=== TARGETED VALIDATION REPORT ===')
    print(json.dumps(report,indent=2,allow_nan=False))

if __name__=='__main__':
    main()
