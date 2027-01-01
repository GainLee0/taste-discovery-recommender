# Technical methodology

## 1. Data integrity and analytical scopes

The source includes three interaction logs (one historical standard window, one later standard window, and one later randomized window), one user dimension, and two video feature tables. Audits check schemas, value domains, IDs, duplicates, timestamps and candidate-key contradictions. Cleaning removes exact duplicates and excludes unresolved conflicting groups. The strict Tab 1 view narrows the analysis to the interface with more consistent engagement semantics. Watch ratios are capped and invalid ratios excluded where necessary. Video statistics without verified as-of timestamps are not used as predictive features.

Data are staged in Parquet and DuckDB. The pipeline preserves original data and uses output paths that must not already exist. No individual records are published.

## 2. Historical preferences

For each eligible historical user, the profile estimates watch-ratio residuals by tag relative to the user's baseline. Multi-tag events contribute fractional weights. The profile applies shrinkage (strength 5) toward zero, requires at least 10 valid tagged historical events, and scores a new exposure only when sufficient tag weight is covered (threshold 0.5). Positive and negative affinity are defined by a score margin of 0.02. The validation compares higher- and lower-affinity exposures for the same user, using later randomized exposures as the primary scope and requiring at least three eligible events in each group.

The 17,846-user cohort is conditional on the historical eligibility and future exposure availability rules. The within-user watch-ratio contrast is descriptive, not causal. Likes and negative feedback do not show comparably clear differences.

## 3. Prediction and model ablation

Long view is the binary prediction target. The standard-log train, validation and test windows are April 22–28, April 29–May 1 and May 2–8, 2022. The same last interval of randomized exposures is evaluated separately. The base model uses historical behavior and item/tag features. Coverage adds information about tag overlap and score availability; full affinity adds the historical residual score. Logistic regression and histogram GBDT are compared with baselines. Evaluation includes ROC AUC, average precision, log loss, Brier score, calibration and mean within-user AUC among users with both labels.

The randomized exposure distribution has a lower positive rate than the standard training distribution, so absolute probability calibration does not transfer automatically. Within-user AUC and paired bootstrap loss differences complement pooled metrics.

## 4. Segmentation

K-means uses standardized log interaction count, average watch ratio, long-view rate, normalized tag entropy and affinity RMS. Candidate cluster counts 2–6 are compared by silhouette score, size constraints, and seed stability (adjusted Rand index). The selected two-segment solution is trained on historical data only. Future observations are used for descriptive validation. Catalog coverage includes 46 tags; eligible historical profiles contain 45 observed tags, so an absent catalog tag is not treated as historical evidence.

The two labels (Broad Browsers and Deep Viewers) describe relative viewing patterns, not psychological traits or permanent categories. Historical watch and long view are correlated and cluster separation is modest.

## 5. Ranking experiment

To reduce the standard/random training mismatch, the final experiment trains directly on randomized exposure logs. It keeps the first observed randomized encounter for novel user-video pairs after excluding historical pairs, yielding 881,838 unique novel randomized pairs. Time windows are April 22–28 (train), April 29–May 1 (validation), and May 2–8 (test), with at least ten distinct logged candidates required for a validation/test user. The test cohort has 12,571 users and 504,216 candidates.

Candidate policies compare a pooled histogram GBDT, segment-specific logistic regression, and segment-specific histogram GBDT. The final ranking score adds a nonnegative novelty bonus to predicted long-view probability. Unknown or missing tags are not credited as novelty. The novelty threshold for qualified discovery is 50% unseen tag weight, and a qualified discovery must also be an observed long view.

For Broad Browsers, select the validation policy that maximizes Long-view Precision@5. For Deep Viewers, maximize qualified discovery subject to a one-percentage-point absolute engagement guardrail relative to the best pure-relevance validation policy. All choices are made in validation. Test performance compares four policies: uniform expected selection, pooled relevance, dedicated relevance and final adaptive ranking.

Top-five rates summarize recorded outcomes among selected logged candidates, not prospective live exposure probabilities. Confidence intervals use paired-user bootstrap, conditional on the selected policies. Guardrail point estimates alone do not establish statistical noninferiority. A prospective A/B test with pooled novelty-aware and adaptive arms is necessary to isolate segmentation's contribution and evaluate causal effects.

## 6. Reproduction

Run from the repository root with the environment and dataset described in [README](../README.md) and [Data setup](../data/README.md). The commands below regenerate results in fresh local directories. They never overwrite the published aggregate snapshots. For subsequent runs, choose a different output prefix.

```bash
# Audit raw data (read-only)
python scripts/01_data_audit.py --root data/raw
python scripts/02_semantic_audit.py --root data/raw/KuaiRand-Pure/data
python scripts/03_targeted_validation.py --root data/raw/KuaiRand-Pure/data

# Prepare fresh analytical dataset
python scripts/04_prepare_data.py \
  --root data/raw/KuaiRand-Pure/data \
  --output data/processed/reproduced/v1

# Exploratory analysis
python scripts/05_exploratory_analysis.py \
  --db data/processed/reproduced/v1/taste.duckdb \
  --output reports/reproduced/eda

# Historical preference features
python scripts/06_preference_features.py \
  --db data/processed/reproduced/v1/taste.duckdb \
  --output data/processed/reproduced/preference

# Predictive modeling
python scripts/07_predictive_modeling.py \
  --db data/processed/reproduced/v1/taste.duckdb \
  --features data/processed/reproduced/preference/scored_interactions.parquet \
  --output reports/reproduced/modeling

# Segmentation
python scripts/08_user_segmentation.py \
  --db data/processed/reproduced/v1/taste.duckdb \
  --profiles data/processed/reproduced/preference/user_tag_profiles.parquet \
  --features data/processed/reproduced/preference/scored_interactions.parquet \
  --output reports/reproduced/segmentation

# Segment-adaptive ranking
python scripts/09_segment_recommendation.py \
  --db data/processed/reproduced/v1/taste.duckdb \
  --profiles data/processed/reproduced/preference/user_tag_profiles.parquet \
  --features data/processed/reproduced/preference/scored_interactions.parquet \
  --output reports/reproduced/recommendation
```

The ranking script (`09_segment_recommendation.py`) loads functions from `07_predictive_modeling.py` and `08_user_segmentation.py` by file path; keep those filenames unchanged or pass `--modeling-script` and `--segmentation-script`. Full-pipeline recreation requires the exact Pure release and its six CSV tables. The pinned dependency list records direct dependencies observed in the author's existing Python 3.12 environment; a clean cross-platform install and full rerun have not yet been independently verified.

## 7. Output provenance

The published dashboard (`dashboard/index.html`) is a static page whose displayed values are fixed results from this project. Model, segmentation and policy-evaluation values match the aggregate files in `reports/modeling`, `reports/segmentation` and `reports/recommendation`. Earlier data-audit, exploratory and preference-validation values are frozen aggregates from the original local run, recorded in `reports/eda/frozen_results.json`; their source CSV files are not part of the public repository. The source attribution and data-derived output licensing are documented in [Data setup](../data/README.md).
