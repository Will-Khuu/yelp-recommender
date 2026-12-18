# Yelp restaurant recommender

For DSCI 553 at USC, I built a model that predicts a user's star rating for a business. It got 0.976 RMSE on the class data. Rating prediction isn't what a recommender actually does; it has to pick a short list out of thousands of businesses. So I rebuilt it as a two-stage system that retrieves candidates and then ranks them, evaluated it on a time-based split, and served it from a FastAPI app in Docker.

On the held-out test split across all 11 metros and 90,208 users, the ranker gets NDCG@10 0.0354 versus 0.0299 for the two-tower model alone, a 19% gain. Served from Docker, the Philadelphia model answers in under 30 ms at p99.

## How it works

```mermaid
flowchart LR
    A[Yelp JSON] --> B[DuckDB ingest to Parquet]
    B --> C[Time split: train / val / test]
    C --> D[Two-tower + FAISS 300]
    C --> E[ALS 300]
    C --> F[Recently popular 100]
    D --> G[Merge, about 600 candidates]
    E --> G
    F --> G
    G --> H[XGBoost ranker: rank:ndcg]
    H --> I[Top 10]
    I --> J[FastAPI /recommend]
```

I use the January 2022 dump of the Yelp Open Dataset. I keep restaurants and food businesses and assign each one to the nearest of 11 metro centers, if it's within 150 km. I treat a 4 or 5 star review as a positive. Splits are by date: train is everything before 2021-01-01, val is Jan to Jun 2021, and test is Jul 2021 to Jan 2022. Each user is scored only against businesses in their metro, and businesses they already reviewed are excluded.

The two-tower model is in PyTorch. Its business side uses id, categories, and metro embeddings; its user side is built from past positives. I train it with in-batch negatives and use a FAISS index for lookup. ALS from the `implicit` library and a recently popular list are merged in. Recently popular also backfills users with no history.

The ranker is XGBoost with `rank:ndcg` over 39 features in four groups:

- Retrieval signals: each source's rank and score, and how many sources found the business.
- Business: positive reviews in the last 90 and 180 days, smoothed stars, check-ins, tips, price, noise, and yes/no attributes.
- User: review count, mean stars, share of positives, account age, and elite years.
- Cross: distance from the user's usual area, category overlap, and similarity to the user's past positives in two-tower space.

The ranker is trained on reviews from Jul to Dec 2020 using only data from before that window, and tuned on val.

`make bundle` saves the fitted retrieval models, feature tables, and ranker into one folder. The FastAPI app loads it at startup and serves `/recommend?user_id=...&k=10`. Unknown users get recently popular businesses for their metro.

## Results

I made every model choice on val and ran test once at the end.

| Model | Philadelphia NDCG@10 | Philadelphia Recall@10 | All metros NDCG@10 | All metros Recall@10 |
|---|---:|---:|---:|---:|
| Most popular | 0.0134 | 0.0215 | 0.0227 | 0.0386 |
| Recently popular | 0.0137 | 0.0219 | 0.0267 | 0.0477 |
| ALS | 0.0182 | 0.0295 | 0.0257 | 0.0431 |
| Two-tower | 0.0194 | 0.0312 | 0.0299 | 0.0522 |
| Two-stage (ranker) | 0.0255 | 0.0424 | 0.0354 | 0.0619 |

Philadelphia has 19,642 test users, and all metros has 90,208. The 95% bootstrap intervals for ranker versus two-tower don't overlap in either group. For all metros, ranker is [0.0346, 0.0363] and two-tower is [0.0291, 0.0307]. Full tables with intervals are in `reports/`.

These numbers look small because I rank each user's handful of test positives against every business in their metro, not a sampled list. On all metros, recently popular beats ALS. ALS has nothing to go on for 55% of test users, so it falls back to all-time popularity for them, and all-time popularity is the weakest baseline.

Here is NDCG@10 by user history on the all-metros test split. Cold means no reviews before the cutoff, light means 1 to 4, and warm means 5 or more.

| Users | Count | Two-tower | Ranker |
|---|---:|---:|---:|
| Cold | 46,163 | 0.0367 | 0.0381 |
| Light | 22,251 | 0.0184 | 0.0284 |
| Warm | 21,794 | 0.0271 | 0.0370 |

Almost all the gain is on users with some history. Cold users barely move because their user features are empty.

This ablation adds feature groups cumulatively on all metros, val, measured with NDCG@10.

| Features | NDCG@10 |
|---|---:|
| Retrieval signals only | 0.0302 |
| + business | 0.0320 |
| + user | 0.0338 |
| + cross | 0.0359 |

Each group helps. Retrieval is the ceiling, though. The roughly 600 candidates contain 54% of a user's test positives on all metros (38% on Philadelphia), and the ranker can't recover anything that isn't in the list.

## Things I had to get right

### Future data in the snapshot fields

My class model used `stars` and `review_count` from business.json and `average_stars` and `review_count` from user.json. Those are 2022 snapshots, so they already include the reviews I'm trying to predict. Here every feature is rebuilt from reviews, tips, and check-ins before the cutoff, and elite years are counted only for years before it.

### Splitting by time

Random splits let the model train on the future. Ingest tags each review train, val, or test by date, and a test checks that nothing after the cutoff ends up in training. The ranker never sees test data; its settings come from val.

### Two copies of OpenMP

On my Mac, torch, faiss, and xgboost each shipped their own `libomp`, and loading them together crashed Python with a segfault. `make install` runs `scripts/unify_libomp.py` so they all share one, and `make check-omp` checks that only one gets loaded.

### The API has to match offline

It's easy for serving code to drift from the evaluation code. Both paths share one feature function, and I check that the API returns the same top 10 and the same scores as the offline pipeline for every one of the 19,642 Philadelphia test users.

## If I were shipping this

I'd run an A/B test where control is the merged retrieval list in retrieval order with no ranker, and treatment is the same candidates reordered by the ranker. That keeps the ranker as the only difference. I'd randomize by user, 50/50.

The primary metric would be the share of users who visit or review a recommended business within 14 days. Guardrails would be p99 latency under 100 ms, catalog coverage, and the cold-user slice not getting worse. I'd run it at least two full weeks to cover weekday and weekend behavior, size it from the offline gain plus a power calculation before starting, and roll back if a guardrail breaks.

I'd monitor feature drift by comparing recent feature distributions to the training window, the share of users hitting the cold fallback, candidate recall on a daily holdout, and latency. Businesses open and close, and recent popularity is one of the strongest features, so I'd refit retrieval and the ranker weekly and rebuild the bundle. I'd keep the previous bundle to roll back to.

Next I'd try a bigger candidate list, since retrieval is the ceiling. I'd also try better cold start with onboarding questions or location-only signals, and features from review text.

## Running it

1. Download the Yelp Open Dataset from https://www.yelp.com/dataset. The data isn't in this repo; Yelp's license doesn't allow redistributing it. Unzip it and set `YELP_RAW_DIR`:

   ```sh
   export YELP_RAW_DIR=/path/to/yelp_dataset
   ```

2. Create a Python 3.12 venv, then install the package with dev extras. This also fixes the libomp issue on macOS. Run the tests:

   ```sh
   make install PY=/path/to/venv/bin/python
   make test
   ```

3. Run the pipeline for one config. Philadelphia is the default `CONFIG`; set `CONFIG=configs/all.toml` for every metro.

   ```sh
   make data
   make eval
   make retrieve
   make rank
   make rank SPLIT=test
   ```

4. Build and serve a bundle, then request recommendations and benchmark it:

   ```sh
   make bundle SPLIT=test
   make docker-build
   make docker-run SPLIT=test
   curl "http://127.0.0.1:8000/recommend?user_id=<some user id>&k=10"
   make bench
   ```

On my M-series MacBook, Philadelphia takes under an hour end to end. All metros takes a few hours, and the all-metros ranker run peaked at about 18 GB of memory. I used Colima for Docker.

## Limitations

- Business attributes, categories, and names come from the 2022 snapshot and are treated as fixed over time.
- A few reviews are dated before the user's `yelping_since` date, which shouldn't be possible, so that field isn't fully trustworthy. The model also has a separate account-age feature based on the user's first review date.
- Everything is offline. There's no click data, so the A/B test above is a plan, not a result.
- Not deployed to the cloud yet.

## Repo layout

```text
src/recsys/
  data/       Ingest, metro assignment, and data stats
  eval/       Evaluation tasks and metrics
  models/     Popularity, ALS, and two-tower models
  ranking/    Feature building and ranker pipeline
  serving/    FastAPI app and bundle loading
  retrieval.py Candidate retrieval and merging
configs/      Philadelphia and all-metros settings
scripts/      libomp helpers and benchmark script
reports/      Validation and test results
tests/        Pipeline and behavior tests
```
