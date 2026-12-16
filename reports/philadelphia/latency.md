# Recommendation latency

URL: http://127.0.0.1:8000
Requests: 1000
Seed: 0
Platform: macOS-26.5.2-arm64-arm-64bit
Machine: arm64

| Stage | p50 ms | p95 ms | p99 ms | max ms |
| --- | ---: | ---: | ---: | ---: |
| client total | 10.260 | 21.139 | 30.256 | 43.268 |
| server total | 9.113 | 18.569 | 27.279 | 40.547 |
| retrieval | 2.300 | 4.677 | 6.696 | 17.734 |
| features | 4.563 | 10.585 | 17.530 | 29.205 |
| ranking | 1.993 | 3.756 | 5.433 | 7.029 |

| Slice | Count | p50 ms | p95 ms | p99 ms |
| --- | ---: | ---: | ---: | ---: |
| cold | 446 | 7.326 | 16.347 | 22.962 |
| light | 246 | 11.025 | 21.734 | 32.884 |
| warm | 308 | 11.854 | 25.531 | 32.332 |
