#!/usr/bin/env python3
"""Build versioned analytical Parquet tables without changing raw data."""
import argparse
import json
import tempfile
from pathlib import Path
import pandas as pd
import numpy as np

KEY = ['user_id', 'video_id', 'time_ms', 'tab']
FILES = {
    'historical': ('log_standard_4_08_to_4_21_pure.csv', 1141112, 15609, 1942, 1123561),
    'standard': ('log_standard_4_22_to_5_08_pure.csv', 295497, 6378, 1030, 288089),
    'random': ('log_random_4_22_to_5_08_pure.csv', 1186059, 10, 0, 1186049),
}
CUTOFF = pd.Timestamp('2022-04-22', tz='Asia/Shanghai')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def clean_log(raw, name):
    # Preserve source columns; identify duplicates before adding provenance.
    cols = list(raw.columns)
    raw = raw.copy()
    raw['source_row_number'] = np.arange(1, len(raw) + 1)
    raw['source_log'] = name
    exact = raw.duplicated(cols, keep='first')
    q1 = raw.loc[exact].copy().assign(exclusion_reason='exact_duplicate')
    distinct = raw.loc[~exact].copy()
    conflict = distinct.duplicated(KEY, keep=False)
    q2 = distinct.loc[conflict].copy().assign(exclusion_reason='candidate_key_conflict')
    clean = distinct.loc[~conflict].copy()
    require(not clean.duplicated(KEY).any(), 'Candidate key not unique')
    require(not clean[KEY].isna().any().any(), 'Null candidate key')
    require(len(raw) == len(clean) + len(q1) + len(q2), 'Row reconciliation failed')
    # Preserve source date and hour bucket, and derive timestamp independently.
    clean['event_timestamp_utc'] = pd.to_datetime(clean.time_ms, unit='ms', utc=True)
    local = clean.event_timestamp_utc.dt.tz_convert('Asia/Shanghai')
    clean['event_date_local'] = local.dt.tz_localize(None).dt.normalize()
    source_date = pd.to_datetime(clean.date.astype(str), format='%Y%m%d', errors='raise')
    clean['date_mismatch_flag'] = source_date.ne(clean.event_date_local)
    clean['period_boundary_flag'] = local.ge(CUTOFF) if name == 'historical' else local.lt(CUTOFF)
    # Undefined ratios remain null; other behavioral signals are preserved.
    valid = clean.duration_ms.gt(0) & clean.play_time_ms.ge(0)
    clean['valid_watch_ratio_flag'] = valid
    clean['watch_ratio_raw'] = clean.play_time_ms.where(valid) / clean.duration_ms.where(valid)
    clean['watch_ratio_capped'] = clean.watch_ratio_raw.clip(upper=1)
    clean['potential_replay_flag'] = clean.watch_ratio_raw.gt(1).astype('boolean').where(valid)
    return clean, pd.concat([q1, q2], ignore_index=True), len(q1), len(q2)


def make_bridge(videos):
    tags = videos.tag.astype('string').map(lambda x: sorted(set(t.strip() for t in x.split(',') if t.strip())) if pd.notna(x) else [])
    bridge = pd.DataFrame({'video_id': videos.video_id, 'tag_id': tags}).explode('tag_id').dropna()
    require(bridge.tag_id.str.fullmatch(r'\d+').all(), 'Unexpected tag token')
    bridge['tag_id'] = bridge.tag_id.astype('int64')
    bridge['tag_weight'] = 1 / bridge.groupby('video_id').tag_id.transform('size')
    require(not bridge.duplicated(['video_id', 'tag_id']).any(), 'Duplicate tag pair')
    require(np.allclose(bridge.groupby('video_id').tag_weight.sum(), 1), 'Invalid tag weights')
    return bridge


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--output', type=Path, default=Path('data/processed/v1'))
    args = p.parse_args()
    root, out = args.root.resolve(), args.output.resolve()
    require(not out.exists(), f'Output already exists: {out}')
    require(not out.is_relative_to(root), 'Output must be outside raw input directory')
    require(not out.is_relative_to(Path('data/raw').resolve()), 'Output must be outside data/raw')
    import pyarrow  # Fail before creating output if dependencies are missing.
    import duckdb
    users = pd.read_csv(root/'user_features_pure.csv')
    videos = pd.read_csv(root/'video_features_basic_pure.csv')
    stats = pd.read_csv(root/'video_features_statistic_pure.csv')
    for d, k, n in [(users,'user_id',27285),(videos,'video_id',7583),(stats,'video_id',7583)]:
        require(len(d)==n and d[k].notna().all() and d[k].is_unique, f'Invalid dimension: {k}')
    require(set(stats.video_id)==set(videos.video_id), 'Statistics ID mismatch')
    bridge = make_bridge(videos)
    require(len(bridge)==9310 and bridge.tag_id.nunique()==46 and bridge.video_id.nunique()==7487, 'Unexpected bridge coverage')
    videos['has_tag_flag'] = videos.video_id.isin(bridge.video_id)
    out.parent.mkdir(parents=True, exist_ok=True)
    report = {'policy':'exact deduplication then exclude all unresolved candidate key groups', 'logs':{}, 'bridge_rows':len(bridge), 'statistics_asof_verified':False}
    # Stage all outputs before publishing the directory.
    with tempfile.TemporaryDirectory(prefix='.prepare-', dir=out.parent) as tmp:
        stage = Path(tmp)/'v1'; stage.mkdir()
        (stage/'quarantine').mkdir()
        users.to_parquet(stage/'dim_user.parquet', index=False)
        videos.to_parquet(stage/'dim_video.parquet', index=False)
        stats.to_parquet(stage/'video_statistics_unverified.parquet', index=False)
        bridge.to_parquet(stage/'bridge_video_tag.parquet', index=False)
        for name,(filename,n,e,c,expected) in FILES.items():
            print(f'Preparing {name} ...', flush=True)
            raw = pd.read_csv(root/filename, low_memory=False)
            clean, quarantine, exact, conflict = clean_log(raw, name)
            require((len(raw),exact,conflict,len(clean))==(n,e,c,expected), f'Unexpected row counts: {name}')
            require(clean.user_id.isin(users.user_id).all() and clean.video_id.isin(videos.video_id).all(), 'Foreign key mismatch')
            require(clean.is_rand.eq(int(name=='random')).all(), 'Exposure policy mismatch')
            clean.to_parquet(stage/f'interactions_{name}.parquet', index=False)
            quarantine.to_parquet(stage/'quarantine'/f'{name}.parquet', index=False)
            report['logs'][name] = {'raw':n,'exact_duplicate_extras':exact,'conflicting_rows':conflict,'clean':len(clean),'tab1_rows':int(clean.tab.eq(1).sum()),'boundary_flagged':int(clean.period_boundary_flag.sum()),'date_mismatch':int(clean.date_mismatch_flag.sum()),'valid_watch_ratio':int(clean.valid_watch_ratio_flag.sum())}
        # Materialize portable DuckDB tables; avoid absolute-path views.
        con=duckdb.connect(str(stage/'taste.duckdb'))
        try:
            for table in ['dim_user','dim_video','bridge_video_tag','video_statistics_unverified']:
                con.execute(f'CREATE TABLE {table} AS SELECT * FROM read_parquet(?)',[str(stage/f'{table}.parquet')])
            parts=[]; params=[]
            for name in FILES:
                parts.append('SELECT * FROM read_parquet(?)'); params.append(str(stage/f'interactions_{name}.parquet'))
            con.execute('CREATE TABLE fact_interaction AS '+' UNION ALL '.join(parts),params)
            con.execute('CREATE VIEW v_tab1_strict AS SELECT * FROM fact_interaction WHERE tab=1 AND NOT period_boundary_flag')
            total=con.execute('SELECT count(*) FROM fact_interaction').fetchone()[0]
            require(total==2597699,'DuckDB count mismatch')
            require(con.execute('SELECT count(*) FROM (SELECT user_id,video_id,time_ms,tab FROM fact_interaction GROUP BY ALL HAVING count(*)>1)').fetchone()[0]==0,'Cross-log candidate key overlap')
            report['duckdb_rows']=total
            report['tab1_strict_rows']=con.execute('SELECT count(*) FROM v_tab1_strict').fetchone()[0]
            report['strict_tab1_eligible_users']={str(k):con.execute('''WITH u AS (SELECT user_id, count(*) FILTER (WHERE source_log='historical' AND valid_watch_ratio_flag AND has_tag_flag) h, count(*) FILTER (WHERE source_log='standard') s, count(*) FILTER (WHERE source_log='random') r FROM v_tab1_strict JOIN dim_video USING(video_id) GROUP BY user_id) SELECT count(*) FROM u WHERE h>=? AND s>0 AND r>0''',[k]).fetchone()[0] for k in [1,5,10,20,30,50,100]}
        finally:
            con.close()
        (stage/'preparation_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        require(not out.exists(), 'Output appeared during preparation')
        stage.rename(out)
    print(json.dumps(report,indent=2))
    print(f'Preparation complete: {out}')

if __name__=='__main__':
    main()
