#!/usr/bin/env python3
"""Produce descriptive EDA tables from the validated KuaiRand DuckDB snapshot."""
import argparse
import json
import tempfile
from pathlib import Path

# Keep analytical populations separate and retain metric-specific denominators.
SCOPES = {'all_clean': 'fact_interaction', 'strict_tab1': 'v_tab1_strict'}
SIGNALS = ['is_click','is_like','long_view','is_follow','is_comment','is_forward','is_hate','is_profile_enter']
METRICS = ', '.join(f'avg({c}) AS {c}_rate' for c in SIGNALS)
QUERIES = {
    'daily_activity': '''SELECT source_log, date, count(*) AS events, count(DISTINCT user_id) AS users,
        count(DISTINCT video_id) AS videos, avg(is_like) AS like_rate,
        avg(watch_ratio_capped) AS mean_capped_ratio FROM {table} GROUP BY 1,2 ORDER BY 1,2''',
    'overview': f'''SELECT source_log, count(*) AS events, count(DISTINCT user_id) AS users,
        count(DISTINCT video_id) AS videos, count(watch_ratio_raw) AS valid_ratio_events,
        avg(watch_ratio_capped) AS mean_capped_ratio, avg(CAST(potential_replay_flag AS INTEGER)) AS excess_play_rate,
        median(play_time_ms) AS median_play_ms, median(watch_ratio_raw) AS median_raw_ratio,
        {METRICS} FROM {{table}} GROUP BY 1 ORDER BY 1''',
    'duration_bands': f'''WITH b AS (SELECT *, CASE WHEN duration_ms<=0 THEN 'unknown'
        WHEN duration_ms<=15000 THEN '01_0-15s' WHEN duration_ms<=30000 THEN '02_15-30s'
        WHEN duration_ms<=60000 THEN '03_30-60s' WHEN duration_ms<=120000 THEN '04_60-120s'
        ELSE '05_over120s' END AS duration_band FROM {{table}})
        SELECT source_log,duration_band,count(*) AS events,count(watch_ratio_raw) AS valid_ratio_events,
        avg(watch_ratio_capped) AS mean_capped_ratio, {METRICS} FROM b GROUP BY 1,2 ORDER BY 1,2''',
    'watch_ratio_bands': '''WITH b AS (SELECT *, CASE WHEN watch_ratio_raw IS NULL THEN 'unknown'
        WHEN watch_ratio_raw=0 THEN '00_zero' WHEN watch_ratio_raw<0.1 THEN '01_under10pct'
        WHEN watch_ratio_raw<0.5 THEN '02_10-50pct' WHEN watch_ratio_raw<1 THEN '03_50-100pct'
        WHEN watch_ratio_raw=1 THEN '04_equal100pct' ELSE '05_over100pct' END AS ratio_band FROM {table})
        SELECT source_log,ratio_band,count(*) AS events,avg(is_like) AS like_rate,
        avg(long_view) AS long_view_rate,avg(is_hate) AS negative_feedback_rate
        FROM b GROUP BY 1,2 ORDER BY 1,2''',
    'tag_metrics': '''SELECT f.source_log,b.tag_id,count(*) AS joined_rows,
        sum(b.tag_weight) AS weighted_exposures, sum(b.tag_weight*f.is_like) AS weighted_likes,
        sum(b.tag_weight*f.long_view) AS weighted_long_views,
        sum(b.tag_weight*f.is_like)/sum(b.tag_weight) AS like_rate,
        sum(b.tag_weight*f.long_view)/sum(b.tag_weight) AS long_view_rate,
        sum(b.tag_weight*f.watch_ratio_capped)/nullif(sum(b.tag_weight) FILTER (WHERE f.watch_ratio_capped IS NOT NULL),0) AS mean_capped_ratio
        FROM {table} f JOIN bridge_video_tag b USING(video_id) GROUP BY 1,2 ORDER BY 1,2''',
    'tag_coverage': '''SELECT source_log,count(*) AS events,count(*) FILTER (WHERE has_tag_flag) AS tagged_events,
        avg(CAST(has_tag_flag AS INTEGER)) AS tagged_rate FROM {table} JOIN dim_video USING(video_id) GROUP BY 1 ORDER BY 1''',
    'user_activity_distribution': '''WITH u AS (SELECT source_log,user_id,count(*) AS n,avg(is_like) AS like_rate,
        avg(long_view) AS long_view_rate,avg(watch_ratio_capped) AS watch_ratio FROM {table} GROUP BY 1,2)
        SELECT source_log,count(*) AS users,min(n) AS min_events,quantile_cont(n,0.25) AS p25_events,
        median(n) AS median_events,quantile_cont(n,0.75) AS p75_events,quantile_cont(n,0.95) AS p95_events,
        max(n) AS max_events,avg(like_rate) AS user_mean_like_rate,avg(long_view_rate) AS user_mean_long_view_rate,
        avg(watch_ratio) AS user_mean_watch_ratio,count(watch_ratio) AS users_valid_watch FROM u GROUP BY 1 ORDER BY 1''',
}
PAIRED = '''WITH u AS (SELECT user_id,source_log,count(*) AS n,avg(is_like) AS like_rate,
    avg(long_view) AS long_view_rate,avg(watch_ratio_capped) AS watch_ratio,avg(is_hate) AS hate_rate
    FROM v_tab1_strict WHERE source_log IN ('standard','random') GROUP BY 1,2),
    p AS (SELECT s.user_id,s.n AS standard_n,r.n AS random_n,s.like_rate AS standard_like,r.like_rate AS random_like,
    s.long_view_rate AS standard_long,r.long_view_rate AS random_long,s.watch_ratio AS standard_watch,r.watch_ratio AS random_watch,
    s.hate_rate AS standard_hate,r.hate_rate AS random_hate FROM u s JOIN u r USING(user_id)
    WHERE s.source_log='standard' AND r.source_log='random') SELECT * FROM p ORDER BY user_id'''
HISTORY = '''WITH h AS (SELECT f.user_id,count(*) AS history_n,
    count(*) FILTER (WHERE valid_watch_ratio_flag AND has_tag_flag) AS valid_tagged_history_n,
    avg(long_view) AS historical_long_view_rate FROM v_tab1_strict f JOIN dim_video USING(video_id)
    WHERE source_log='historical' GROUP BY 1), p AS (''' + PAIRED + ''')
    SELECT p.user_id,coalesce(h.history_n,0) AS history_n,coalesce(h.valid_tagged_history_n,0) AS valid_tagged_history_n,
    h.historical_long_view_rate,p.standard_n,p.random_n FROM p LEFT JOIN h USING(user_id) ORDER BY p.user_id'''


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--db',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    db,out=args.db.resolve(),args.output.resolve()
    if not db.is_file(): raise FileNotFoundError(db)
    if out.exists(): raise FileExistsError(out)
    if out.is_relative_to(Path('data').resolve()): raise ValueError('Output must be outside data directory')
    import duckdb
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.eda-',dir=out.parent) as tmp:
        stage=Path(tmp)/'results'; stage.mkdir()
        con=duckdb.connect(str(db),read_only=True)
        try:
            counts={k:con.execute(f'SELECT count(*) FROM {v}').fetchone()[0] for k,v in SCOPES.items()}
            if counts != {'all_clean':2597699,'strict_tab1':2236264}: raise ValueError(f'Unexpected snapshot counts: {counts}')
            summary={'scope_counts':counts,'notes':['Descriptive only; no causal claims.','Rates use all events unless a valid watch ratio is required.','Tag metrics exclude untagged videos and use fractional weights.','Daily activity uses source date, not reconstructed event date.','User-weighted metrics and event-weighted metrics are different estimands.']}
            for scope,table in SCOPES.items():
                for name,sql in QUERIES.items():
                    print(f'Running {scope}: {name}',flush=True)
                    frame=con.execute(sql.format(table=table)).fetchdf()
                    frame.to_csv(stage/f'{scope}_{name}.csv',index=False)
                    if name=='overview':
                        print(frame.to_string(index=False),flush=True)
                # Check fractional exposure conservation against tagged event count.
                tags=con.execute(QUERIES['tag_metrics'].format(table=table)).fetchdf()
                coverage=con.execute(QUERIES['tag_coverage'].format(table=table)).fetchdf()
                totals=tags.groupby('source_log').weighted_exposures.sum()
                for row in coverage.itertuples():
                    if abs(totals.get(row.source_log,0)-row.tagged_events)>1e-5: raise ValueError('Tag weight reconciliation failed')
            paired=con.execute(PAIRED).fetchdf()
            history=con.execute(HISTORY).fetchdf()
            if not paired.user_id.is_unique or len(history)!=len(paired): raise ValueError('Paired population mismatch')
            summary['paired_users']=len(paired)
            summary['history_thresholds']={str(k):int((history.valid_tagged_history_n>=k).sum()) for k in [1,5,10,20,30,50,100]}
            if summary['history_thresholds']!={'1':23067,'5':20587,'10':17846,'20':13215,'30':9709,'50':5349,'100':1199}: raise ValueError('Eligibility reconciliation failed')
            rows=[]
            for metric in ['like','long','watch','hate']:
                valid=paired[[f'standard_{metric}',f'random_{metric}']].dropna()
                rows.append({'metric':metric,'paired_users':len(valid),'standard_user_mean':valid.iloc[:,0].mean(),'random_user_mean':valid.iloc[:,1].mean(),'mean_paired_difference':(valid.iloc[:,0]-valid.iloc[:,1]).mean()})
            import pandas as pd
            pd.DataFrame(rows).to_csv(stage/'strict_tab1_paired_metrics.csv',index=False)
            print(pd.DataFrame(rows).to_string(index=False),flush=True)
            # Export aggregate eligibility only; avoid publishing individual user IDs.
            pd.DataFrame([{'minimum_history':k,'eligible_users':v} for k,v in summary['history_thresholds'].items()]).to_csv(stage/'strict_tab1_eligibility.csv',index=False)
            (stage/'eda_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
            print(json.dumps(summary,indent=2),flush=True)
        finally:
            con.close()
        if out.exists(): raise FileExistsError(out)
        stage.rename(out)
    print(f'EDA complete: {out}')

if __name__=='__main__': main()
