# Raw Data Dictionary — KuaiRand-Pure
Project 01 · The Hidden Patterns of Taste

## Scope and provenance

Schema and missing-token counts are taken from the supplied 01_data_audit(1).txt, produced by 01_data_audit(2).py. Field meanings are concise working descriptions based on column names and the provider documentation (https://github.com/chongminggao/KuaiRand/blob/main/README.md). Types below are intended logical types, not inferred CSV storage types. CSV values were read as strings. Missing counts are limited to the exact tokens recognized by the audit. Unverified semantics are explicitly marked.

## File inventory

| File | Rows | Columns | Grain |
|---|---:|---:|---|
| `log_random_4_22_to_5_08_pure.csv` | 1,186,059 | 19 | Logged interaction (not guaranteed unique) |
| `log_standard_4_08_to_4_21_pure.csv` | 1,141,112 | 19 | Logged interaction (not guaranteed unique) |
| `log_standard_4_22_to_5_08_pure.csv` | 295,497 | 19 | Logged interaction (not guaranteed unique) |
| `user_features_pure.csv` | 27,285 | 31 | User |
| `video_features_basic_pure.csv` | 7,583 | 12 | Video |
| `video_features_statistic_pure.csv` | 7,583 | 52 | Video |

## Interaction logs
All three logs share the same 19 fields. The historical file has observed source dates April 9–21, 2022; both intervention files April 22–May 8, 2022. Pure covers the selected candidate videos, not full platform activity.

| Field | Logical type | Working definition | Missing tokens |
|---|---|---|---:|
| `user_id` | Integer | User identifier | 0 |
| `video_id` | Integer | Video identifier | 0 |
| `date` | Date code / date | Source calendar date (YYYYMMDD) | 0 |
| `hourmin` | Integer | Source hour bucket; exact derivation unresolved | 0 |
| `time_ms` | Epoch ms (integer) | Event timestamp (Unix milliseconds) | 0 |
| `is_click` | Indicator code | Click or valid playback, depending on interface | 0 |
| `is_like` | Indicator code | Like indicator | 0 |
| `is_follow` | Indicator code | Follow-author indicator | 0 |
| `is_comment` | Indicator code | Comment indicator | 0 |
| `is_forward` | Indicator code | Forward indicator | 0 |
| `is_hate` | Indicator code | Negative feedback indicator | 0 |
| `long_view` | Indicator code | Long-view indicator | 0 |
| `play_time_ms` | Integer | Playback time (ms) | 0 |
| `duration_ms` | Integer | Video length (ms); zero means unavailable in this dataset | 0 |
| `profile_stay_time` | Integer | Time on author profile; unit not verified | 0 |
| `comment_stay_time` | Integer | Time in comment section; unit not verified | 0 |
| `is_profile_enter` | Indicator code | Author-profile visit indicator | 0 |
| `is_rand` | Indicator code | Random intervention indicator (1=random, 0=standard) | 0 |
| `tab` | Integer | Interface/context code (0–14); exact mapping unverified | 0 |

## User features

| Field | Logical type | Working definition | Missing tokens |
|---|---|---|---:|
| `user_id` | Integer | User identifier | 0 |
| `user_active_degree` | Category / text | Activity tier | 0 |
| `is_lowactive_period` | Indicator code | Low-activity period indicator | 0 |
| `is_live_streamer` | Indicator code | Live-streamer indicator; -124 unresolved | 0 |
| `is_video_author` | Indicator code | Video uploader indicator | 0 |
| `follow_user_num` | Integer | Following count | 0 |
| `follow_user_num_range` | Category / text | Following-count band | 0 |
| `fans_user_num` | Integer | Follower count | 0 |
| `fans_user_num_range` | Category / text | Follower-count band | 0 |
| `friend_user_num` | Integer | Friend count | 0 |
| `friend_user_num_range` | Category / text | Friend-count band | 0 |
| `register_days` | Integer | Account age in days | 0 |
| `register_days_range` | Category / text | Account-age band | 0 |
| `onehot_feat0` | Categorical index | Anonymized categorical index (documented 0–1); semantics undisclosed | 0 |
| `onehot_feat1` | Categorical index | Anonymized categorical index (documented 0–6); semantics undisclosed | 0 |
| `onehot_feat2` | Categorical index | Anonymized categorical index (documented 0–49); semantics undisclosed | 0 |
| `onehot_feat3` | Categorical index | Anonymized categorical index (documented 0–1470); semantics undisclosed | 0 |
| `onehot_feat4` | Categorical index | Anonymized categorical index (documented 0–14); semantics undisclosed | 874 |
| `onehot_feat5` | Categorical index | Anonymized categorical index (documented 0–33); semantics undisclosed | 0 |
| `onehot_feat6` | Categorical index | Anonymized categorical index (documented 0–2); semantics undisclosed | 0 |
| `onehot_feat7` | Categorical index | Anonymized categorical index (documented 0–117); semantics undisclosed | 0 |
| `onehot_feat8` | Categorical index | Anonymized categorical index (documented 0–453); semantics undisclosed | 0 |
| `onehot_feat9` | Categorical index | Anonymized categorical index (documented 0–6); semantics undisclosed | 0 |
| `onehot_feat10` | Categorical index | Anonymized categorical index (documented 0–4); semantics undisclosed | 0 |
| `onehot_feat11` | Categorical index | Anonymized categorical index (documented 0–4); semantics undisclosed | 0 |
| `onehot_feat12` | Categorical index | Anonymized categorical index (documented 0–1); semantics undisclosed | 714 |
| `onehot_feat13` | Categorical index | Anonymized categorical index (documented 0–1); semantics undisclosed | 714 |
| `onehot_feat14` | Categorical index | Anonymized categorical index (documented 0–1); semantics undisclosed | 714 |
| `onehot_feat15` | Categorical index | Anonymized categorical index (documented 0–1); semantics undisclosed | 714 |
| `onehot_feat16` | Categorical index | Anonymized categorical index (documented 0–1); semantics undisclosed | 714 |
| `onehot_feat17` | Categorical index | Anonymized categorical index (documented 0–1); semantics undisclosed | 714 |

## Video basic features

| Field | Logical type | Working definition | Missing tokens |
|---|---|---|---:|
| `video_id` | Integer | Video identifier | 0 |
| `author_id` | Integer | Creator identifier (not necessarily a user-table key) | 0 |
| `video_type` | Category / text | Content type (NORMAL/AD) | 0 |
| `upload_dt` | Date code / date | Upload date | 0 |
| `upload_type` | Category / text | Upload method/type | 0 |
| `visible_status` | Integer | Visibility code; snapshot timing unverified | 0 |
| `video_duration` | Integer | Video length (ms) | 239 |
| `server_width` | Integer | Stored video width | 0 |
| `server_height` | Integer | Stored video height | 0 |
| `music_id` | Integer | Background music identifier | 0 |
| `music_type` | Integer | Background music category code | 203 |
| `tag` | Category / text | Comma-separated category identifiers; labels not mapped in base files | 96 |

## Video statistical features

Provider statistics average daily/context aggregates over a month; counts may be fractional. Exact as-of date is not verified; do not use as historical predictors.

| Field | Logical type | Working definition | Missing tokens |
|---|---|---|---:|
| `video_id` | Integer | Video identifier | 0 |
| `counts` | Integer | Number of contributing statistic records | 0 |
| `show_cnt` | Numeric average | Exposure event-count average | 0 |
| `show_user_num` | Numeric average | Exposure user-count average | 0 |
| `play_cnt` | Numeric average | Playback event-count average | 0 |
| `play_user_num` | Numeric average | Playback user-count average | 0 |
| `play_duration` | Numeric average | Playback duration aggregate (ms) | 0 |
| `complete_play_cnt` | Numeric average | Complete playback event-count average | 0 |
| `complete_play_user_num` | Numeric average | Complete playback user-count average | 0 |
| `valid_play_cnt` | Numeric average | Valid playback event-count average | 0 |
| `valid_play_user_num` | Numeric average | Valid playback user-count average | 0 |
| `long_time_play_cnt` | Numeric average | Long playback event-count average | 0 |
| `long_time_play_user_num` | Numeric average | Long playback user-count average | 0 |
| `short_time_play_cnt` | Numeric average | Short playback event-count average | 0 |
| `short_time_play_user_num` | Numeric average | Short playback user-count average | 0 |
| `play_progress` | Numeric average | Provider-defined playback ratio aggregate | 0 |
| `comment_stay_duration` | Numeric average | Comment-section duration aggregate; unit unverified | 0 |
| `like_cnt` | Numeric average | Like event-count average | 0 |
| `like_user_num` | Numeric average | Like user-count average | 0 |
| `click_like_cnt` | Numeric average | Click-like metric; provider definition ambiguous | 0 |
| `double_click_cnt` | Numeric average | Double-click metric; precise counting unit unverified | 0 |
| `cancel_like_cnt` | Numeric average | Like cancellation event-count average | 0 |
| `cancel_like_user_num` | Numeric average | Like cancellation user-count average | 0 |
| `comment_cnt` | Numeric average | Comment event-count average | 0 |
| `comment_user_num` | Numeric average | Comment user-count average | 0 |
| `direct_comment_cnt` | Numeric average | Top-level comment event-count average | 0 |
| `reply_comment_cnt` | Numeric average | Comment reply event-count average | 0 |
| `delete_comment_cnt` | Numeric average | Comment deletion event-count average | 0 |
| `delete_comment_user_num` | Numeric average | Comment deletion user-count average | 0 |
| `comment_like_cnt` | Numeric average | Comment like event-count average | 0 |
| `comment_like_user_num` | Numeric average | Comment like user-count average | 0 |
| `follow_cnt` | Numeric average | Author follow event-count average | 0 |
| `follow_user_num` | Numeric average | Author follow user-count average | 0 |
| `cancel_follow_cnt` | Numeric average | Author unfollow event-count average | 0 |
| `cancel_follow_user_num` | Numeric average | Author unfollow user-count average | 0 |
| `share_cnt` | Numeric average | Successful share event-count average | 0 |
| `share_user_num` | Numeric average | Successful share user-count average | 0 |
| `download_cnt` | Numeric average | Download event-count average | 0 |
| `download_user_num` | Numeric average | Download user-count average | 0 |
| `report_cnt` | Numeric average | Report event-count average | 0 |
| `report_user_num` | Numeric average | Report user-count average | 0 |
| `reduce_similar_cnt` | Numeric average | Reduce-similar feedback event-count average | 0 |
| `reduce_similar_user_num` | Numeric average | Reduce-similar feedback user-count average | 0 |
| `collect_cnt` | Numeric average | Save/favorite event-count average | 0 |
| `collect_user_num` | Numeric average | Save/favorite user-count average | 0 |
| `cancel_collect_cnt` | Numeric average | Save cancellation event-count average | 0 |
| `cancel_collect_user_num` | Numeric average | Save cancellation user-count average | 0 |
| `direct_comment_user_num` | Numeric average | Top-level comment user-count average | 0 |
| `reply_comment_user_num` | Numeric average | Comment reply user-count average | 0 |
| `share_all_cnt` | Numeric average | Share attempt (including unsuccessful) event-count average | 0 |
| `share_all_user_num` | Numeric average | Share attempt (including unsuccessful) user-count average | 0 |
| `outsite_share_all_cnt` | Numeric average | External share event-count average | 0 |

## Known limitations

- No exact event identifier is supplied; repeated user-video pairs are not necessarily duplicates.
- ID coverage is checked against user and basic video tables only; no foreign-key constraints are established by Audit 01.
- The provider defines long-view using an 18-second threshold for longer videos and completion for shorter videos; click is interface-dependent (valid-play threshold 7 seconds in single-column UI).
- `tag` is multi-label. Keep unlabeled videos and use a bridge for category analysis.
- `is_live_streamer` contains 21,127 occurrences of -124; its meaning is not verified.
- Source date and hour bucket do not always agree with timestamp. Preserve both.
- No raw CSV was inspected directly in preparing this dictionary. Official documentation may differ from observed data; actual domain and physical types require further validation.
- Supplementary metadata is not included in this six-file inventory.
