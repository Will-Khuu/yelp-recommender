from dataclasses import replace
from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest
import torch

from recsys.models.base import History, Request
from recsys.models.popular import RecentPopular
from recsys.models.two_tower import ItemTower, TwoTower, UserTower


@pytest.fixture
def history():
    rows = []
    for group in ("a", "b"):
        for user in range(24):
            for position in range(6):
                item = (position + user) % 6
                rows.append(
                    (
                        f"{group}{user}",
                        f"{group}{item}",
                        5,
                        datetime(2020, 1, 1) + timedelta(days=position),
                    )
                )
        rows.append((f"{group}_target", f"{group}0", 5, datetime(2020, 1, 1)))
    rows.append(("low", "a1", 1, datetime(2020, 1, 1)))
    items = [f"{group}{item}" for group in ("a", "b") for item in range(6)]
    return History(
        pl.DataFrame(rows, schema=["user_id", "business_id", "stars", "ts"], orient="row"),
        pl.DataFrame(
            {
                "business_id": items + ["z"],
                "metro": ["city"] * 12 + ["elsewhere"],
                "categories": [[item[0]] for item in items] + [[]],
            }
        ),
        datetime(2021, 1, 1),
        4,
    )


def test_taste_contract_and_reproducibility(history):
    requests = [
        Request(f"{group}_target", "city", frozenset({f"{group}0"})) for group in ("a", "b")
    ]
    requests.extend(
        [
            Request("cold", "city", frozenset({"a0"})),
            Request("low", "city", frozenset({"a1"})),
            Request("a_target", "missing", frozenset()),
            Request("a_target", "elsewhere", frozenset()),
        ]
    )
    model = TwoTower(dim=16, epochs=2, batch_size=64, lr=0.03, min_category_count=1)
    model.fit(history)
    assert model.covers("a_target")
    assert not model.covers("cold")
    assert not model.covers("low")
    ranked = model.recommend(requests, 20)
    for group, items in zip(("a", "b"), ranked[:2], strict=True):
        assert items[0].startswith(group)
        assert len(items) == len(set(items)) == 11
        assert f"{group}0" not in items
        assert "z" not in items
    fallback = RecentPopular()
    fallback.fit(history)
    assert ranked[2:4] == fallback.recommend(requests[2:4], 20)
    assert model.last_fallback_count == 2
    assert ranked[4:] == [[], ["z"]]
    assert all(len(items) <= 2 for items in model.recommend(requests, 2))
    assert model.recommend(requests, 0) == [[] for _ in requests]
    assert model.recommend([], 10) == []
    vectors = model.item_vectors()
    assert vectors.shape == (13, 16)
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-6)
    assert model.user_vectors(["cold"]).tolist() == [[0.0] * 16]
    model.fit(history)
    assert model.recommend(requests, 20) == ranked
    np.testing.assert_array_equal(model.item_vectors(), vectors)


def test_leave_future_out_and_latest_dedup(history, monkeypatch):
    rows = [
        ("u", "a0", 5, datetime(2020, 1, 1)),
        ("u", "a1", 5, datetime(2020, 1, 2)),
        ("u", "a0", 5, datetime(2020, 1, 3)),
        ("u", "a2", 5, datetime(2020, 1, 4)),
    ]
    history = replace(
        history, interactions=pl.DataFrame(rows, schema=history.interactions.schema, orient="row")
    )
    captured = []
    user_forward = UserTower.forward
    item_forward = ItemTower.forward

    def capture_user(self, inputs, mask):
        captured.append((inputs.clone(), mask.clone()))
        return user_forward(self, inputs, mask)

    def capture_item(self, targets):
        if torch.is_grad_enabled():
            inputs, mask = captured[-1]
            for prior, valid, target in zip(inputs, mask, targets, strict=True):
                prefix = prior[valid].tolist()
                assert target.item() not in prefix
                expected = {0: [1], 2: [1, 0]}[target.item()]
                assert prefix == expected[-1:]
        return item_forward(self, targets)

    monkeypatch.setattr(UserTower, "forward", capture_user)
    monkeypatch.setattr(ItemTower, "forward", capture_item)
    TwoTower(dim=8, epochs=1, max_history=1).fit(history)
    assert len(captured) == 1


def test_no_positive_and_empty_catalog(history):
    model = TwoTower(dim=8, epochs=1)
    history = replace(
        history, interactions=history.interactions.with_columns(pl.lit(1).alias("stars"))
    )
    model.fit(history)
    request = Request("a0", "city", frozenset())
    fallback = RecentPopular()
    fallback.fit(history)
    assert model.recommend([request], 3) == fallback.recommend([request], 3)
    model.fit(
        replace(
            history,
            interactions=history.interactions.head(0),
            businesses=history.businesses.head(0),
        )
    )
    assert model.recommend([request], 3) == [[]]
    assert model.item_vectors().shape == (0, 8)
