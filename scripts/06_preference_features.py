#!/usr/bin/env python3
"""Build historical user-tag affinity features and evaluate an initial preference signal."""
import argparse
import json
import tempfile
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

MIN_HISTORY = 10
SHRINKAGE = 5.0
MIN_COVERAGE = 0.5
MARGIN = 0.02
MIN_GROUP_EVENTS = 3
BOOTSTRAPS = 1000
SEED = 42


def require(condition, message):
    if not condition:
        raise ValueError(message)


def build_features(con):
    # Build profiles exclusively from historical, tagged, valid-watch events.
    con.execute('''CREATE TEMP TABLE history AS
        SELECT f.user_id, f.video_id, f.watch_ratio_capped
        FROM v_tab1_strict f JOIN dim_video v USING(video_id)
        WHERE f.source_log='historical' AND f.valid_watch_ratio_flag AND v.has_tag_flag''')
    con.execute(f'''CREATE TEMP TABLE user_profile AS
        WITH paired AS (
            SELECT user_id FROM v_tab1_strict
            WHERE source_log IN ('standard','random') GROUP BY user_id
            HAVING count(DISTINCT source_log)=2)
        SELECT h.user_id, count(*) AS history_n,
               avg(h.watch_ratio_capped) AS user_watch_baseline
        FROM history h JOIN paired p USING(user_id)
        GROUP BY h.user_id HAVING count(*) >= {MIN_HISTORY}''')
    require(con.execute('SELECT count(*) FROM user_profile').fetchone()[0] == 17846,
            'Unexpected eligible user count; use the validated v1 snapshot')
    con.execute(f'''CREATE TEMP TABLE tag_profile AS
        SELECT h.user_id, b.tag_id, sum(b.tag_weight) AS tag_support,
            sum(b.tag_weight*(h.watch_ratio_capped-u.user_watch_baseline))
                / (sum(b.tag_weight)+{SHRINKAGE}) AS tag_affinity
        FROM history h JOIN user_profile u USING(user_id)
        JOIN bridge_video_tag b USING(video_id)
        GROUP BY h.user_id,b.tag_id''')
    # Previously seen videos are identified using all strict historical exposures.
    con.execute('''CREATE TEMP TABLE historical_pairs AS
        SELECT DISTINCT user_id, video_id FROM v_tab1_strict
        WHERE source_log='historical' ''')
    con.execute('''CREATE TEMP TABLE evaluation AS
        SELECT f.source_log, f.source_row_number, f.user_id, f.video_id,
            u.history_n, u.user_watch_baseline,
            (h.user_id IS NOT NULL) AS seen_in_history,
            f.valid_watch_ratio_flag, f.watch_ratio_capped,
            f.long_view, f.is_like, f.is_hate
        FROM v_tab1_strict f JOIN user_profile u USING(user_id)
        LEFT JOIN historical_pairs h ON h.user_id=f.user_id AND h.video_id=f.video_id
        WHERE f.source_log IN ('standard','random')''')
    # Weighted average over known tags, with explicit coverage for missing tags.
    con.execute(f'''CREATE TEMP TABLE scored AS
        WITH matches AS (
            SELECT e.source_log,e.source_row_number,
                sum(b.tag_weight) FILTER (WHERE p.tag_id IS NOT NULL) AS matched_weight,
                sum(b.tag_weight*p.tag_affinity) AS weighted_affinity
            FROM evaluation e JOIN bridge_video_tag b USING(video_id)
            LEFT JOIN tag_profile p ON e.user_id=p.user_id AND b.tag_id=p.tag_id
            GROUP BY e.source_log,e.source_row_number),
        raw AS (
            SELECT e.*,coalesce(m.matched_weight,0.0) AS matched_tag_weight,
                CASE WHEN m.matched_weight >= {MIN_COVERAGE}-1e-9
                THEN m.weighted_affinity/nullif(m.matched_weight,0) END AS preference_score
            FROM evaluation e LEFT JOIN matches m USING(source_log,source_row_number))
        SELECT *, CASE WHEN preference_score IS NULL THEN 'unscored'
            WHEN preference_score > {MARGIN} THEN 'positive'
            WHEN preference_score < -{MARGIN} THEN 'negative'
            ELSE 'neutral' END AS preference_group
        FROM raw''')
    count = con.execute('SELECT count(*) FROM evaluation').fetchone()[0]
    require(con.execute('SELECT count(*) FROM scored').fetchone()[0] == count,
            'Scored event count mismatch')
    require(con.execute('''SELECT count(*) FROM scored WHERE matched_tag_weight < -1e-9
        OR matched_tag_weight > 1.000000001 OR abs(preference_score) > 1.000000001''').fetchone()[0] == 0,
        'Feature bounds failed')
    require(con.execute('''SELECT count(*) FROM (SELECT source_log,source_row_number
        FROM scored GROUP BY ALL HAVING count(*)>1)''').fetchone()[0] == 0,
        'Duplicate evaluation event')


def paired_metrics(con):
    # Compare positive and negative scores for the same user and exposure source.
    # Restrict every outcome to novel videos with valid watch-ratio labels.
    frame = con.execute(f'''WITH g AS (
        SELECT source_log,user_id,preference_group,count(*) AS n,
            avg(watch_ratio_capped) AS watch,avg(long_view) AS long_view,
            avg(is_like) AS like_rate,avg(is_hate) AS hate_rate
        FROM scored WHERE NOT seen_in_history AND valid_watch_ratio_flag
            AND preference_group IN ('positive','negative')
        GROUP BY source_log,user_id,preference_group HAVING count(*) >= {MIN_GROUP_EVENTS})
        SELECT p.source_log,p.user_id,p.n AS positive_n,n.n AS negative_n,
            p.watch AS positive_watch,n.watch AS negative_watch,
            p.long_view AS positive_long,n.long_view AS negative_long,
            p.like_rate AS positive_like,n.like_rate AS negative_like,
            p.hate_rate AS positive_hate,n.hate_rate AS negative_hate
        FROM g p JOIN g n USING(source_log,user_id)
        WHERE p.preference_group='positive' AND n.preference_group='negative'
        ORDER BY p.source_log,p.user_id''').fetchdf()
    rng = np.random.default_rng(SEED)
    rows = []
    for source, group in frame.groupby('source_log'):
        for metric in ('watch','long','like','hate'):
            a, b = group[f'positive_{metric}'], group[f'negative_{metric}']
            valid = a.notna() & b.notna()
            a, b = a[valid].to_numpy(float), b[valid].to_numpy(float)
            d = a-b
            if not len(d):
                continue
            # Resample users, not individual correlated events.
            bootstrap = np.array([rng.choice(d, size=len(d), replace=True).mean()
                                  for _ in range(BOOTSTRAPS)])
            rows.append(dict(source_log=source, metric=metric, paired_users=len(d),
                positive_user_mean=a.mean(), negative_user_mean=b.mean(),
                mean_difference=d.mean(), ci95_low=np.quantile(bootstrap,.025),
                ci95_high=np.quantile(bootstrap,.975)))
    return pd.DataFrame(rows, columns=['source_log','metric','paired_users','positive_user_mean',
        'negative_user_mean','mean_difference','ci95_low','ci95_high'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--db', type=Path, default=Path('data/processed/v1/taste.duckdb'))
    parser.add_argument('--output', type=Path, default=Path('data/processed/preference_v1'))
    args = parser.parse_args()
    db, out = args.db.resolve(), args.output.resolve()
    require(db.is_file(), f'Database not found: {db}')
    require(not out.exists(), f'Output already exists: {out}')
    require(not out.is_relative_to(Path('data/raw').resolve()), 'Cannot write into raw data')
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.preference-', dir=out.parent) as tmp:
        stage = Path(tmp)/'results'
        stage.mkdir()
        con = duckdb.connect(str(db), read_only=True)
        try:
            require(con.execute('SELECT count(*) FROM v_tab1_strict').fetchone()[0] == 2236264,
                    'Unexpected strict snapshot size')
            print('Building historical preference profiles...', flush=True)
            build_features(con)
            print('Summarizing evaluation coverage...', flush=True)
            coverage = con.execute('''SELECT source_log,count(*) AS eligible_events,
                count(*) FILTER (WHERE NOT seen_in_history) AS novel_events,
                count(*) FILTER (WHERE NOT seen_in_history AND valid_watch_ratio_flag) AS novel_valid_events,
                count(*) FILTER (WHERE NOT seen_in_history AND valid_watch_ratio_flag
                    AND preference_score IS NOT NULL) AS scored_novel_valid_events,
                count(DISTINCT user_id) AS eligible_users
                FROM scored GROUP BY source_log ORDER BY source_log''').fetchdf()
            coverage['score_coverage'] = (coverage.scored_novel_valid_events /
                                           coverage.novel_valid_events.replace(0,np.nan))
            group = con.execute('''SELECT source_log,preference_group,count(*) AS events,
                count(DISTINCT user_id) AS users,avg(preference_score) AS mean_preference_score,
                avg(watch_ratio_capped) AS mean_watch_ratio,avg(long_view) AS long_view_rate,
                avg(is_like) AS like_rate,avg(is_hate) AS hate_rate
                FROM scored WHERE NOT seen_in_history AND valid_watch_ratio_flag
                GROUP BY source_log,preference_group ORDER BY source_log,preference_group''').fetchdf()
            paired = paired_metrics(con)
            for name, frame in [('coverage',coverage),('score_groups',group),('paired_validation',paired)]:
                frame.to_csv(stage/f'{name}.csv',index=False)
                print(f'\n{name}:\n{frame.to_string(index=False)}',flush=True)
            # Private row-level feature table for later modeling; never publish user IDs.
            for table, filename in [('scored','scored_interactions.parquet'),
                                    ('tag_profile','user_tag_profiles.parquet')]:
                destination = str(stage/filename).replace("'", "''")
                con.execute(f"COPY {table} TO '{destination}' (FORMAT PARQUET)")
            summary = dict(eligible_users=con.execute('SELECT count(*) FROM user_profile').fetchone()[0],
                           user_tag_profiles=con.execute('SELECT count(*) FROM tag_profile').fetchone()[0],
                           scored_table_rows=con.execute('SELECT count(*) FROM scored').fetchone()[0],
                           min_history=MIN_HISTORY, shrinkage=SHRINKAGE, min_tag_coverage=MIN_COVERAGE,
                           score_margin=MARGIN,min_events_per_group=MIN_GROUP_EVENTS,
                           bootstrap_replicates=BOOTSTRAPS, seed=SEED,
                           notes=['Historical-only profile; no video aggregate statistics used.',
                                  'Random is primary evaluation; standard is descriptive comparison.',
                                  'Evaluation excludes historical user-video pairs and invalid watch ratios.',
                                  'Paired bootstrap intervals are descriptive and conditional on selected users.',
                                  'Score thresholds are predefined heuristics, not optimized model parameters.',
                                  'Parquet outputs contain pseudonymous IDs; keep private.'])
            (stage/'preference_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
            print(json.dumps(summary,indent=2),flush=True)
        finally:
            con.close()
        require(not out.exists(), f'Output appeared during execution: {out}')
        stage.rename(out)
    print(f'Preference feature engineering complete: {out}')


if __name__ == '__main__':
    main()
