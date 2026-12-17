# Ranker: test

## Comparison

| Model | Slice | Users | NDCG@10 | 95% CI | Recall@10 | 95% CI |
| --- | --- | ---: | ---: | --- | ---: | --- |
| retrieval_order | overall | 19642 | 0.018797 | [0.017376, 0.020198] | 0.029971 | [0.027794, 0.032138] |
| two_tower | overall | 19642 | 0.019424 | [0.018113, 0.020734] | 0.031159 | [0.029038, 0.033185] |
| ranker | overall | 19642 | 0.025465 | [0.024010, 0.027136] | 0.042380 | [0.040003, 0.044964] |

| Model | Slice | Users | NDCG@10 | 95% CI | Recall@10 | 95% CI |
| --- | --- | ---: | ---: | --- | ---: | --- |
| retrieval_order | cold | 9464 | 0.016684 | [0.014766, 0.018697] | 0.027371 | [0.024257, 0.030449] |
| retrieval_order | light | 4750 | 0.018307 | [0.015576, 0.021131] | 0.030639 | [0.026262, 0.034985] |
| retrieval_order | warm | 5428 | 0.022910 | [0.020261, 0.025768] | 0.033920 | [0.029844, 0.038266] |
| two_tower | cold | 9464 | 0.016684 | [0.014766, 0.018697] | 0.027371 | [0.024257, 0.030449] |
| two_tower | light | 4750 | 0.017426 | [0.014649, 0.020106] | 0.029044 | [0.024507, 0.033616] |
| two_tower | warm | 5428 | 0.025950 | [0.023210, 0.028798] | 0.039614 | [0.035229, 0.043702] |
| ranker | cold | 9464 | 0.017394 | [0.015542, 0.019440] | 0.028579 | [0.025899, 0.031786] |
| ranker | light | 4750 | 0.032330 | [0.028529, 0.035858] | 0.056048 | [0.049680, 0.061842] |
| ranker | warm | 5428 | 0.033530 | [0.030525, 0.036512] | 0.054480 | [0.049448, 0.059603] |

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
| list_position | 21.893644 |
| n_sources | 18.113867 |
| b_pos_180d | 14.883697 |
| x_dist_km | 12.051959 |
| x_tt_max_sim | 9.457602 |
| b_pos_prev_180d | 9.362144 |
| b_reviews_all | 9.205798 |
| rank_two_tower | 8.944977 |
| b_pos_90d | 8.826612 |
| b_attr_RestaurantsGoodForGroups | 8.169145 |
| b_pos_all | 8.008356 |
| b_age_days | 7.976860 |
| b_checkins_180d | 7.436887 |
| rank_recent_popular | 7.287956 |
| score_als | 7.043057 |
| b_attr_RestaurantsReservations | 7.000732 |
| b_attr_RestaurantsTakeOut | 6.978245 |
| x_cat_share | 6.881830 |
| u_reviews | 6.836880 |
| b_price | 6.834606 |

## Stage sizes

| Stage | Users | Rows | Positives | Seconds |
| --- | ---: | ---: | ---: | ---: |
| val | 17500 | 1761401 | 11401 | 251.845 |
| test | 19642 | 12230055 | 13846 | 288.901 |
