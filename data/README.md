# Data setup

This project uses **KuaiRand-Pure**, a subset of the KuaiRand short-video recommendation dataset.

## Source and attribution

- Authors: Chongming Gao, Shijun Li, Yuan Zhang, Jiawei Chen, Biao Li, Wenqiang Lei, Peng Jiang, and Xiangnan He.
- Paper: *KuaiRand: An Unbiased Sequential Recommendation Dataset with Randomly Exposed Videos*, CIKM 2022. [DOI](https://doi.org/10.1145/3511808.3557624).
- [Official project](https://github.com/chongminggao/KuaiRand)
- [Official download](https://zenodo.org/records/10439422)
- [CC BY-SA 4.0 license](https://creativecommons.org/licenses/by-sa/4.0/)

This project modifies the source material through cleaning, filtering, feature generation, statistical aggregation, modeling, and visualization. Dataset-derived published reports and figures (including the embedded dashboard figures) are provided under CC BY-SA 4.0. Original project code is separate from the dataset and these outputs, and is released under the MIT License (see `LICENSE`). No endorsement by the dataset authors is implied. Keep the original dataset license and notices with the downloaded archive.

## Download and extract

Download **KuaiRand-Pure.tar.gz** from the official download page. At the repository root, extract the archive locally (adjust the archive path to your download location):

```bash
mkdir -p data/raw
tar -xzf /path/to/KuaiRand-Pure.tar.gz -C data/raw
```

If the archive is already decompressed into a .tar file, use `tar -xf` instead.

Expected layout:

```text
data/
├── README.md
└── raw/
    └── KuaiRand-Pure/
        ├── LICENSE
        └── data/
            ├── log_standard_4_08_to_4_21_pure.csv
            ├── log_standard_4_22_to_5_08_pure.csv
            ├── log_random_4_22_to_5_08_pure.csv
            ├── user_features_pure.csv
            ├── video_features_basic_pure.csv
            └── video_features_statistic_pure.csv
```

Historical and future interaction logs, user metadata, video metadata, and video-level statistics are described in [Raw Data Dictionary](../docs/Raw_Data_Dictionary.md).

The raw archive, interaction-level records, DuckDB database, individual user profiles, ID-bearing Parquet files, and intermediate predictions must remain local. The repository's aggregate reports allow dashboard recreation without downloading the dataset. See [Methodology](../docs/Methodology.md#reproduction) for the full pipeline.
