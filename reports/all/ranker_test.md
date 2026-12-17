# Ranker: test

## Comparison

| Model | Slice | Users | NDCG@10 | 95% CI | Recall@10 | 95% CI |
| --- | --- | ---: | ---: | --- | ---: | --- |
| retrieval_order | overall | 90208 | 0.029502 | [0.028723, 0.030338] | 0.051712 | [0.050475, 0.053216] |
| two_tower | overall | 90208 | 0.029866 | [0.029064, 0.030707] | 0.052182 | [0.050854, 0.053567] |
| ranker | overall | 90208 | 0.035418 | [0.034593, 0.036303] | 0.061878 | [0.060559, 0.063429] |

| Model | Slice | Users | NDCG@10 | 95% CI | Recall@10 | 95% CI |
| --- | --- | ---: | ---: | --- | ---: | --- |
| retrieval_order | cold | 46163 | 0.036701 | [0.035469, 0.038046] | 0.066768 | [0.064573, 0.068858] |
| retrieval_order | light | 22251 | 0.019229 | [0.018027, 0.020529] | 0.034863 | [0.032626, 0.037081] |
| retrieval_order | warm | 21794 | 0.024741 | [0.023332, 0.026123] | 0.037024 | [0.034966, 0.039204] |
| two_tower | cold | 46163 | 0.036701 | [0.035469, 0.038046] | 0.066768 | [0.064573, 0.068858] |
| two_tower | light | 22251 | 0.018422 | [0.017171, 0.019674] | 0.033194 | [0.031034, 0.035531] |
| two_tower | warm | 21794 | 0.027071 | [0.025643, 0.028460] | 0.040671 | [0.038583, 0.042763] |
| ranker | cold | 46163 | 0.038089 | [0.036827, 0.039321] | 0.068981 | [0.066821, 0.071117] |
| ranker | light | 22251 | 0.028356 | [0.026747, 0.029975] | 0.050911 | [0.048262, 0.053667] |
| ranker | warm | 21794 | 0.036969 | [0.035372, 0.038572] | 0.058031 | [0.055395, 0.060687] |

95% intervals bootstrap users with 1000 resamples (seed 0).

## Ablation

Cumulative groups: retrieval, +business, +user, +cross (ranker).

| Model | Slice | Users | NDCG@10 | 95% CI | Recall@10 | 95% CI |
| --- | --- | ---: | ---: | --- | ---: | --- |

| Model | Slice | Users | NDCG@10 | 95% CI | Recall@10 | 95% CI |
| --- | --- | ---: | ---: | --- | ---: | --- |

## Grid

| Parameters | NDCG@10 | Recall@10 |
| --- | ---: | ---: |

## Feature importance

| Feature | Gain |
| --- | ---: |
| list_position | 338.755615 |
| rank_recent_popular | 201.201782 |
| b_pos_180d | 171.645584 |
| b_pos_90d | 152.023148 |
| x_dist_km | 81.899300 |
| rank_two_tower | 81.605240 |
| b_pos_prev_180d | 77.289009 |
| b_age_days | 56.312225 |
| x_tt_max_sim | 51.842182 |
| u_age_days | 51.415653 |
| n_sources | 50.188988 |
| score_two_tower | 46.775871 |
| b_attr_RestaurantsReservations | 45.408611 |
| b_attr_RestaurantsGoodForGroups | 44.725601 |
| b_reviews_all | 44.099556 |
| b_attr_OutdoorSeating | 37.680920 |
| score_als | 34.514549 |
| u_reviews | 34.207497 |
| b_checkins_180d | 32.927109 |
| b_pos_all | 32.850319 |

## Stage sizes

| Stage | Users | Rows | Positives | Seconds |
| --- | ---: | ---: | ---: | ---: |
| val | 86008 | 8679393 | 78593 | 1218.704 |
| test | 90208 | 54662778 | 83550 | 1405.229 |
