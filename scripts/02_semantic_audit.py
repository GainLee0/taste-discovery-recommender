"""Read-only semantic audit of KuaiRand-Pure. Requires pandas and numpy."""
import argparse
import itertools
import json
from pathlib import Path
import numpy as np
import pandas as pd

FILES = {
    'historical': 'log_standard_4_08_to_4_21_pure.csv',
    'standard': 'log_standard_4_22_to_5_08_pure.csv',
    'random': 'log_random_4_22_to_5_08_pure.csv',
    'users': 'user_features_pure.csv',
    'videos': 'video_features_basic_pure.csv',
    'statistics': 'video_features_statistic_pure.csv',
}
FLAGS = ['is_click','is_like','is_follow','is_comment','is_forward','is_hate',
         'long_view','is_profile_enter','is_rand']
KEY = ['user_id','video_id','time_ms','tab']

def counts(s):
    return {str(k): int(v) for k,v in s.value_counts(dropna=False).items()}

def quantiles(s):
    s = pd.to_numeric(s, errors='coerce').replace([np.inf,-np.inf],np.nan).dropna()
    return {str(q): float(s.quantile(q)) for q in [0,.01,.1,.25,.5,.75,.9,.95,.99,.999,1]} if len(s) else {}

def numeric(s):
    return pd.to_numeric(s, errors='coerce')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('data/raw/KuaiRand-Pure/data'))
    args = parser.parse_args()
    frames = {}
    for name, filename in FILES.items():
        path = args.root / filename
        print(f'Reading {path.name} ...', flush=True)
        frames[name] = pd.read_csv(path, low_memory=False)
    users, videos, stats = (frames[k] for k in ['users','videos','statistics'])
    report = {'scope': 'Read-only descriptive diagnostics; no cleaning or causal claims', 'logs': {}, 'dimensions': {}}
    # Inspect category tokens without assigning semantic labels.
    tags = videos['tag'].astype('string').str.split(',').map(lambda x: sorted(set(t.strip() for t in x if t.strip())) if isinstance(x,list) else [])
    tag_n = tags.map(len)
    tag_counts = tags.explode().dropna().value_counts()
    report['dimensions']['videos'] = {'rows':len(videos), 'duplicate_id_rows':int(videos.video_id.duplicated(keep=False).sum()), 'tag_count_distribution':counts(tag_n), 'unique_tag_tokens':int(len(tag_counts)), 'tag_video_counts':{str(k):int(v) for k,v in tag_counts.items()}, 'video_duration_quantiles':quantiles(videos.video_duration), 'missing':{c:int(v) for c,v in videos.isna().sum().items() if v}}
    report['dimensions']['users'] = {'rows':len(users), 'duplicate_id_rows':int(users.user_id.duplicated(keep=False).sum()), 'missing':{c:int(v) for c,v in users.isna().sum().items() if v}, 'indicator_distributions':{c:counts(users[c]) for c in users if c.startswith('is_')}, 'negative_numeric_values':{c:counts(users.loc[users[c]<0,c]) for c in users.select_dtypes(include='number') if (users[c]<0).any()}}
    anon = [c for c in users if c.startswith('onehot_feat')]
    if anon:
        patterns = users[anon].isna().apply(lambda row: ','.join(row.index[row]),axis=1)
        report['dimensions']['users']['anonymous_missing_patterns'] = counts(patterns.replace('', 'none'))
    report['dimensions']['statistics'] = {'rows':len(stats), 'duplicate_id_rows':int(stats.video_id.duplicated(keep=False).sum()), 'aggregation_asof_verified':False}
    user_sets, video_sets, keys = {}, {}, {}
    for name in ['historical','standard','random']:
        print(f'Auditing {name} ...', flush=True)
        df = frames[name]
        required = set(KEY + FLAGS + ['date','hourmin','play_time_ms','duration_ms'])
        if required - set(df): raise ValueError(f'{name}: missing columns {required-set(df)}')
        user_sets[name] = set(df.user_id.dropna())
        video_sets[name] = set(df.video_id.dropna())
        keys[name] = pd.MultiIndex.from_frame(df[KEY]).unique()
        p,d = numeric(df.play_time_ms),numeric(df.duration_ms)
        valid = p.ge(0)&d.gt(0)&np.isfinite(p)&np.isfinite(d)
        ratio = p[valid]/d[valid]
        utc = pd.to_datetime(numeric(df.time_ms),unit='ms',utc=True,errors='coerce')
        local = utc.dt.tz_convert('Asia/Shanghai')
        date = df.date.astype('string')
        time_str = df.hourmin.astype('string').str.zfill(4)
        # Compare plausible time-zone conventions; do not assume the source convention.
        date_checks = {}
        for label,ts in [('UTC',utc),('Asia/Shanghai',local)]:
            date_checks[label] = {'date_mismatch':int((ts.dt.strftime('%Y%m%d').astype('string')!=date).fillna(True).sum()), 'hourmin_mismatch':int((ts.dt.strftime('%H%M').astype('string')!=time_str).fillna(True).sum()), 'min':str(ts.min()),'max':str(ts.max())}
        valid_rows = df.loc[valid,['tab']].copy()
        valid_rows['ratio'] = ratio
        tab_results = []
        for tab,g in df.groupby('tab',dropna=False):
            ix = g.index
            v = valid.loc[ix]
            rr = ratio.reindex(ix).dropna()
            tab_results.append({'tab':str(tab),'rows':len(g),'users':int(g.user_id.nunique()),'videos':int(g.video_id.nunique()),'signals':{c:{'positive':int(g[c].eq(1).sum()),'valid_binary':int(g[c].isin([0,1]).sum())} for c in FLAGS},'valid_ratio_rows':int(v.sum()),'mean_capped_ratio':float(rr.clip(upper=1).mean()) if len(rr) else None,'excess_play_rows':int(rr.gt(1).sum())})
        # Match metadata only if the dimension key is unique.
        duration_check = {'status':'skipped: duplicate dimension IDs'}
        if not videos.video_id.duplicated().any():
            meta = numeric(df.video_id.map(videos.set_index('video_id').video_duration))
            both = d.gt(0)&meta.gt(0)&np.isfinite(d)&np.isfinite(meta)
            diff = (d[both]-meta[both]).abs()
            duration_check = {'both_positive_rows':int(both.sum()),'exact_numeric_match':int(diff.eq(0).sum()),'within_100_numeric_units':int(diff.le(100).sum()),'absolute_difference_quantiles':quantiles(diff),'metadata_missing_rows':int(meta.isna().sum()),'note':'Numeric comparison only; metadata units must be verified before interpreting discrepancies.'}
        day_counts = counts(df.date)
        report['logs'][name] = {'rows':len(df),'columns':list(df.columns),'exact_duplicate_extra_rows':int(df.duplicated().sum()),'candidate_key_duplicate_extra_rows':int(df.duplicated(KEY).sum()),'candidate_key_duplicate_all_rows':int(df.duplicated(KEY,keep=False).sum()),'candidate_key_null_rows':int(df[KEY].isna().any(axis=1).sum()),'candidate_key':KEY,'binary_distributions':{c:counts(df[c]) for c in FLAGS},'invalid_binary_counts':{c:int((~df[c].isin([0,1])).sum()) for c in FLAGS},'date_counts':dict(sorted(day_counts.items())),'timestamp_checks':date_checks,'invalid_timestamp_rows':int(utc.isna().sum()),'watch':{'nonpositive_duration':int(d.le(0).sum()),'negative_play':int(p.lt(0).sum()),'invalid_or_missing_numeric':int((~np.isfinite(p)|~np.isfinite(d)).sum()),'valid_ratio_rows':int(valid.sum()),'excess_play_valid_duration':int(ratio.gt(1).sum()),'zero_play_rows':int(p.eq(0).sum()),'ratio_quantiles':quantiles(ratio),'play_ms_quantiles':quantiles(p),'duration_ms_quantiles':quantiles(d)},'user_interaction_count_quantiles':quantiles(df.groupby('user_id').size()),'user_tab1_interaction_count_quantiles':quantiles(df[df.tab.eq(1)].groupby('user_id').size()),'tab_breakdown':tab_results,'duration_cross_table':duration_check,'unmatched_user_rows':int((~df.user_id.isin(users.user_id)).sum()),'unmatched_video_rows':int((~df.video_id.isin(videos.video_id)).sum()),'untagged_video_rows':int(df.video_id.isin(videos.loc[tag_n.eq(0),'video_id']).sum())}
    report['overlap'] = {}
    for a,b in itertools.combinations(user_sets,2):
        report['overlap'][f'{a}_vs_{b}'] = {'shared_users':len(user_sets[a]&user_sets[b]),'only_first_users':len(user_sets[a]-user_sets[b]),'only_second_users':len(user_sets[b]-user_sets[a]),'shared_videos':len(video_sets[a]&video_sets[b]),'shared_candidate_keys':len(keys[a].intersection(keys[b]))}
    report['overlap']['all_three_users'] = len(set.intersection(*user_sets.values()))
    print('\n=== SEMANTIC AUDIT REPORT ===')
    print(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False))

if __name__ == '__main__':
    main()
