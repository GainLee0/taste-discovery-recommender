# The Hidden Patterns of Taste
### Beyond engagement. Toward discovery.

**A product analytics and recommendation-system project using KuaiRand-Pure.**

How can a short-video platform help users discover new interests while preserving the relevance of their recommendations?

This project combines behavioral analysis, historical preference features, predictive modeling, user segmentation, and discovery-aware ranking. Instead of optimizing one engagement objective for everyone, it evaluates whether different ranking objectives can better support different behavioral segments.

## Key results

| Metric | Pooled relevance ranker | Segment-adaptive policy | Offline change |
|---|---:|---:|---:|
| Qualified discovery@5 | 2.45% | 4.06% | **+66.0% relative (+1.61 pp)** |
| Mean watch ratio@5 | 20.61% | 21.17% | **+2.75% relative (+0.57 pp)** |
| Long-view Precision@5 | 13.65% | 13.25% | −0.40 pp |

**Evaluation:** 12,571 users, 504,216 held-out logged candidates, and 62,855 selected slots per policy. The paired-user bootstrap 95% interval for the qualified-discovery difference was +1.51 to +1.72 percentage points.

![Offline comparison of uniform, pooled, dedicated and adaptive policies](docs/figures/05_policy_comparison_all.png)

Qualified discovery is an observed long view on a tagged video with at least half of its tag weight unseen in the user's historical profile. It is a discovery proxy, not directly measured satisfaction. These comparisons are offline and do not establish causal changes in live engagement, retention, or revenue.

**[Open the interactive dashboard](https://gainlee0.github.io/shortform-video-behavior-analysis/dashboard/)** · [Methodology](docs/Methodology.md) · [Data dictionary](docs/Raw_Data_Dictionary.md) · [Data setup](data/README.md)

The dashboard walks through the full evidence trail, from data quality checks to the final offline evaluation, and lets you explore the novelty-weight ranking demo and the per-segment policy comparison.

## 1. Dataset and data engineering

KuaiRand-Pure contains ordinary recommendation logs and logs of videos exposed through randomized intervention on Kuaishou. The Pure version is restricted to a candidate video pool, not the entire platform catalog.

| Project data scope | Count |
|---|---:|
| Raw interaction rows | 2,622,668 |
| Cleaned interaction rows | 2,597,699 |
| Strict Tab 1 analytical rows | 2,236,264 |
| Users in source dimensions | 27,285 |
| Videos in source dimensions | 7,583 |
| Catalog tag IDs | 46 |
| Eligible historical user profiles | 17,846 |

Three interaction logs and three feature tables were audited for schema, missing values, key uniqueness, referential integrity, temporal consistency, and contradictory candidate-key duplicates. Cleaned tables were stored in Parquet and accessed through DuckDB. Historical and future exposures were separated; video aggregate statistics with unverified timing were excluded from model features.

See the [raw data dictionary](docs/Raw_Data_Dictionary.md) and [data setup](data/README.md).

## 2. Exploratory analysis and preference engineering

Standard and randomized exposures showed substantially different observed engagement. For users present in both exposure types, the user-weighted long-view rate was approximately 37.88% on standard exposures and 8.10% on randomized exposures. This is a descriptive contrast, not an estimated causal effect of the original platform policy.

A historical-affinity profile was constructed from tag-level watch-ratio residuals, relative to the user's own historical baseline, with shrinkage for sparse tag evidence. For 10,482 paired users, higher-affinity randomized exposures had an average watch ratio of 14.92%, compared with 12.31% for lower-affinity exposures (+2.61 pp; 95% paired bootstrap CI +2.37 to +2.84 pp).

## 3. Predictive modeling

Logistic regression and histogram-based gradient boosting models were trained on standard exposures and evaluated on later standard and randomized exposures. A temporal split prevented future outcomes from entering model training features.

Feature ablation compared baseline features, tag/profile coverage features, and full historical-affinity features. On 532,001 held-out randomized interactions:

| GBDT variant | ROC AUC | Mean within-user ROC AUC | Log loss |
|---|---:|---:|---:|
| Base | 0.6975 | 0.5674 | 0.4997 |
| Coverage | 0.7008 | 0.5765 | 0.4941 |
| Full affinity | 0.7011 | 0.5754 | 0.4941 |

Coverage features delivered the clearer incremental log-loss improvement. Adding the signed affinity score did not show a reliable incremental improvement over coverage. Standard-trained probabilities also exhibited a substantial mismatch on randomized exposures, motivating a separate randomized-log training experiment for ranking.

![Feature ablation](docs/figures/03_model_ablation.png)

## 4. Behavioral segmentation

K-means was fitted on standardized historical behavior features. Candidate cluster counts from 2 to 6 were evaluated using silhouette score, cluster sizes, and stability across random seeds. The selected two-cluster solution had a silhouette score of 0.263 and mean seed ARI of 0.995. Separation is modest; the labels describe observed behavior rather than fixed user identities.

| Historical characteristic | Broad Browsers (S01) | Deep Viewers (S02) |
|---|---:|---:|
| Users | 9,179 (51.4%) | 8,667 (48.6%) |
| Mean historical interactions | 50.5 | 35.1 |
| Mean watch ratio | 26.3% | 51.9% |
| Mean long-view rate | 26.2% | 58.5% |
| Mean unique tags | 15.1 | 12.6 |

![Historical segment comparison](docs/figures/01_segment_profiles.png)

## 5. Adaptive recommendation

The final experiment trained on randomized logs, with separate validation and test windows. The relevance model predicts long-view probability. The discovery-aware scoring rule is:

```text
ranking_score = predicted_long_view_probability + lambda * unseen_tag_weight
```

Four policies were compared on the same logged candidate pools: uniform expected selection, pooled ranking, dedicated segment ranking, and adaptive ranking. Validation determined the final policy, not test performance.

- **Broad Browsers:** pooled GBDT relevance ranking (lambda = 0).
- **Deep Viewers:** segment-specific GBDT with a novelty bonus (lambda = 0.05), selected to maximize validation qualified discovery while allowing a maximum one-percentage-point drop from the best pure-relevance validation rate.

![Validation trade-off](docs/figures/04_discovery_tradeoff.png)

On held-out Deep Viewers, qualified discovery increased from 3.64% to 6.71% relative to the pooled ranker (+84.2%), while the mean watch ratio increased from 25.47% to 26.55% and long-view Precision@5 decreased from 19.82% to 19.06%.

![Paired impact confidence intervals for Deep Viewers](docs/figures/06_policy_impact_s02.png)

The point-estimated engagement drop was inside the one-point tolerance, but the confidence interval extended beyond it. This is not evidence establishing noninferiority. The final result reflects the combined routing and novelty reranking policy; it does not isolate the effect of segmentation alone.

## 6. Product recommendation and next experiment

Run a user-randomized online experiment stratified by historical behavioral segment. Include pooled relevance, pooled novelty-aware ranking, and the adaptive policy to separate the contribution of segment routing from novelty reranking.

- **Primary metric:** qualified discovery rate.
- **Guardrails:** long-view rate, negative feedback, and longer-term retention.
- **Additional evidence:** directly measured discovery satisfaction, repeat interest, and content diversity.

The offline experiment ranks candidates logged across several days, rather than a simultaneously displayed slate or a full catalog. The test window was also inspected in earlier project stages. The results therefore motivate prospective testing rather than a production uplift claim.

## 7. Repository structure

```text
.
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── data/
│   └── README.md
├── docs/
│   ├── Raw_Data_Dictionary.md
│   ├── Methodology.md
│   └── figures/
├── scripts/
│   ├── 01_data_audit.py
│   ├── 02_semantic_audit.py
│   ├── 03_targeted_validation.py
│   ├── 04_prepare_data.py
│   ├── 05_exploratory_analysis.py
│   ├── 06_preference_features.py
│   ├── 07_predictive_modeling.py
│   ├── 08_user_segmentation.py
│   └── 09_segment_recommendation.py
├── reports/
│   ├── eda/                 # frozen aggregate results (JSON)
│   ├── modeling/
│   ├── segmentation/
│   └── recommendation/
└── dashboard/
    └── index.html           # standalone static dashboard
```

The repository contains analysis code and selected aggregate outputs; raw/processed interaction records, database files, and individual predictions are kept local. Intermediate versions remain outside version control.

## 8. Reproduce

Python 3.12.16 was used in the original local environment. Create a new environment and install the direct dependencies:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The dashboard is a standalone static page (`dashboard/index.html`). Open it directly in a browser or serve the repository with GitHub Pages. Its model, segmentation and policy values can be checked against the aggregate files in `reports/`; earlier audit and exploratory values are recorded in `reports/eda/frozen_results.json`.

For end-to-end regeneration (raw-data audit, DuckDB preparation, feature engineering, prediction, segmentation and policy evaluation), follow the exact commands in [Methodology](docs/Methodology.md#reproduction). Original local results are preserved by using fresh output paths.

## 9. Dataset credit and licensing

Source: [KuaiRand](https://github.com/chongminggao/KuaiRand) / [official download](https://zenodo.org/records/10439422), by Chongming Gao, Shijun Li, Yuan Zhang, Jiawei Chen, Biao Li, Wenqiang Lei, Peng Jiang, and Xiangnan He (2022). [Paper DOI](https://doi.org/10.1145/3511808.3557624).

The source dataset is provided under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The project cleans, filters, aggregates, models and visualizes a subset of this material; it is not affiliated with or endorsed by the original authors. The dataset-derived published reports and visualizations are provided under CC BY-SA 4.0. The project code is released under the [MIT License](LICENSE). The dashboard page combines original presentation code (MIT) with dataset-derived figures and values (CC BY-SA 4.0). See [data documentation](data/README.md) for scope and download instructions.
