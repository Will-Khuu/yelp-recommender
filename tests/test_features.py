from dataclasses import replace
from datetime import datetime

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from recsys.models.als import ALS
from recsys.models.base import History
from recsys.models.popular import RecentPopular
from recsys.models.two_tower import TwoTower
from recsys.ranking.features import FEATURE_GROUPS, FeatureInputs, FeatureStore
from recsys.retrieval import CandidateGenerator


@pytest.fixture
def feature_case():
    cutoff = datetime(2021, 1, 1)
    businesses = pl.DataFrame(
        {
            "business_id": ["a", "b", "c"],
            "metro": ["city"] * 3,
            "categories": [["Food"], ["Food"], ["Other"]],
            "latitude": [0.0] * 3,
            "longitude": [0.0, 1.0, 2.0],
            "attributes": [
                '{"BikeParking":"True","HasTV":"False","NoiseLevel":"u\'loud\'"}',
                "{}",
                "{}",
            ],
        }
    )
    reviews = pl.DataFrame(
        [
            ("u", "a", 5, datetime(2020, 12, 1)),
            ("u", "c", 1, datetime(2020, 12, 2)),
            ("seed", "b", 4, datetime(2020, 1, 1)),
        ],
        schema=["user_id", "business_id", "stars", "ts"],
        orient="row",
    )
    history = History(reviews, businesses, cutoff, 4)
    inputs = FeatureInputs(
        businesses,
        pl.DataFrame(
            {
                "user_id": ["u"],
                "yelping_since": [None],
                "elite_years": [[2019]],
            },
            schema_overrides={"yelping_since": pl.Datetime},
        ),
        pl.DataFrame({"business_id": ["a"], "ts": [datetime(2020, 12, 1)]}),
        pl.DataFrame({"business_id": ["a"], "ts": [datetime(2020, 12, 1)]}),
    )
    generator = CandidateGenerator(
        {"two_tower": TwoTower(dim=4, epochs=0), "als": ALS(), "recent_popular": RecentPopular()},
        {"two_tower": 3, "als": 3, "recent_popular": 3},
        "recent_popular",
    )
    generator.fit(history)
    pairs = pl.DataFrame(
        {
            "user_id": ["u", "cold", "u"],
            "business_id": ["a", "b", "b"],
            "list_position": [0, 0, 1],
            "rank_two_tower": [0, None, 1],
            "rank_als": [None, None, 0],
            "rank_recent_popular": [1, 0, None],
        }
    )
    return pairs, history, inputs, generator


def test_hand_features_and_cold(feature_case):
    result = FeatureStore.build(feature_case[1], feature_case[2]).features(
        feature_case[0], feature_case[3]
    )
    row = result.row(0, named=True)
    assert row["b_pos_90d"] == 1
    assert row["b_stars_smoothed"] == pytest.approx((5 + 10 * 10 / 3) / 11)
    assert row["u_pos_share"] == 0.5
    assert row["x_dist_km"] == pytest.approx(111.19493, rel=1e-5)
    assert row["x_cat_share"] == 1
    assert row["n_sources"] == 2
    assert row["b_attr_BikeParking"] == 1
    assert row["b_attr_HasTV"] == 0
    assert row["b_attr_Caters"] is None
    assert row["b_noise"] == 3
    cold = result.row(1, named=True)
    assert all(cold[name] is None for group in ("user", "cross") for name in FEATURE_GROUPS[group])
    assert cold["b_reviews_all"] == 1
    assert cold["score_two_tower"] is None
    assert cold["score_als"] is None
    assert all(
        result.schema[name] == pl.Float32 for names in FEATURE_GROUPS.values() for name in names
    )


def test_future_invariance(feature_case):
    pairs, history, inputs, generator = feature_case
    expected = FeatureStore.build(feature_case[1], feature_case[2]).features(
        feature_case[0], feature_case[3]
    )
    future = pl.DataFrame(
        {"business_id": ["a", "a"], "ts": [history.split_start, datetime(2022, 1, 1)]}
    )
    changed = replace(
        inputs,
        tips=pl.concat([inputs.tips, future]),
        checkins=pl.concat([inputs.checkins, future]),
        users=inputs.users.with_columns(
            pl.lit([2019, 2021]).alias("elite_years"),
            pl.lit(datetime(2022, 1, 1)).alias("yelping_since"),
        ),
    )
    assert_frame_equal(expected, FeatureStore.build(history, changed).features(pairs, generator))


def test_empty_pairs(feature_case):
    pairs, history, inputs, generator = feature_case
    result = FeatureStore.build(history, inputs).features(pairs.head(0), generator)
    assert result.height == 0
    assert "x_tt_max_sim" in result.columns


def test_vector_scores(feature_case):
    pairs, history, inputs, generator = feature_case
    row = (
        FeatureStore.build(feature_case[1], feature_case[2])
        .features(feature_case[0], feature_case[3])
        .row(0, named=True)
    )
    tower = generator.sources["two_tower"]
    assert row["score_two_tower"] == pytest.approx(
        float(tower.user_vectors(["u"])[0] @ tower.vectors[0])
    )
    assert row["x_tt_max_sim"] == pytest.approx(float(np.dot(tower.vectors[0], tower.vectors[0])))


def test_similarity_uses_latest_positive(feature_case, monkeypatch):
    monkeypatch.setattr("recsys.ranking.features.TT_SIM_HISTORY", 1)
    pairs, history, inputs, generator = feature_case
    reviews = history.interactions.with_columns(
        pl.when(pl.col("business_id") == "c").then(5).otherwise(pl.col("stars")).alias("stars")
    ).reverse()
    history = replace(history, interactions=reviews)
    generator.fit(history)
    row = FeatureStore.build(history, inputs).features(pairs, generator).row(0, named=True)
    tower = generator.sources["two_tower"]
    earlier_positive = (
        (pl.col("user_id") == "u")
        & (pl.col("stars") >= history.positive_min_stars)
        & (pl.col("ts") < history.split_start)
    )
    latest = reviews.filter(earlier_positive).sort("ts").get_column("business_id")[-1]
    candidate_vector = tower.vectors[tower.items.index(row["business_id"])]
    latest_vector = tower.vectors[tower.items.index(latest)]
    assert row["x_tt_max_sim"] == pytest.approx(float(candidate_vector @ latest_vector))
