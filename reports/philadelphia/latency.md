# Recommendation latency

URL: http://127.0.0.1:8000
Bundle split: test
Requests: 1000
Seed: 0
Platform: macOS-26.5.2-arm64-arm-64bit
Machine: arm64

| Stage | p50 ms | p95 ms | p99 ms | max ms |
| --- | ---: | ---: | ---: | ---: |
| client total | 8.315 | 12.363 | 15.270 | 31.987 |
| server total | 7.175 | 11.224 | 14.290 | 30.969 |
| retrieval | 0.326 | 2.561 | 4.917 | 5.553 |
| features | 4.041 | 5.764 | 9.734 | 26.203 |
| ranking | 2.336 | 2.642 | 2.980 | 3.591 |

| Slice | Count | p50 ms | p95 ms | p99 ms |
| --- | ---: | ---: | ---: | ---: |
| cold | 473 | 6.981 | 7.778 | 8.971 |
| light | 270 | 9.610 | 12.181 | 12.825 |
| warm | 257 | 10.055 | 14.620 | 18.162 |
