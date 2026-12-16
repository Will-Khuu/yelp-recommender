# Evaluation: val

| Model | users | recall_at_10 | recall_at_50 | ndcg_at_10 | hit_rate_at_10 | Coverage@10 | Recall@10 95% CI | NDCG@10 95% CI | Fallback users | Fit seconds | Recommend seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| popular | 17500 | 0.017274 | 0.050327 | 0.010125 | 0.028857 | 0.001581 | [0.015586, 0.019062] | [0.009100, 0.011186] | 0 | 0.016 | 0.027 |
| recent_popular | 17500 | 0.019529 | 0.064945 | 0.011435 | 0.032514 | 0.001285 | [0.017645, 0.021258] | [0.010347, 0.012552] | 0 | 0.024 | 0.034 |
| als | 17500 | 0.027895 | 0.078806 | 0.016164 | 0.046114 | 0.058748 | [0.025721, 0.030079] | [0.014936, 0.017417] | 8539 | 26.518 | 1.694 |

| Model | Slice | users | recall_at_10 | recall_at_50 | ndcg_at_10 | hit_rate_at_10 |
| --- | --- | --- | --- | --- | --- | --- |
| popular | cold | 7725 | 0.023554 | 0.068022 | 0.013191 | 0.034434 |
| popular | light | 4656 | 0.012733 | 0.037224 | 0.007796 | 0.020189 |
| popular | warm | 5119 | 0.011928 | 0.035540 | 0.007617 | 0.028326 |
| recent_popular | cold | 7725 | 0.026488 | 0.082122 | 0.015202 | 0.036505 |
| recent_popular | light | 4656 | 0.016208 | 0.054306 | 0.009575 | 0.025129 |
| recent_popular | warm | 5119 | 0.012049 | 0.048701 | 0.007442 | 0.033210 |
| als | cold | 7725 | 0.023554 | 0.068022 | 0.013191 | 0.034434 |
| als | light | 4656 | 0.030623 | 0.082524 | 0.017403 | 0.044029 |
| als | warm | 5119 | 0.031964 | 0.091697 | 0.019524 | 0.065638 |

| Model | Truth businesses (user-business pairs) | Outside catalog | Outside share | Users with truth outside catalog |
| --- | ---: | ---: | ---: | ---: |
| popular | 29872 | 1799 | 0.060224 | 1652 |
| recent_popular | 29872 | 1799 | 0.060224 | 1652 |
| als | 29872 | 1799 | 0.060224 | 1652 |

95% intervals bootstrap users with 1000 resamples (seed 0). Judge model differences against these intervals.
