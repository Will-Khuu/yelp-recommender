from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Protocol, Self

import polars as pl


@dataclass(frozen=True)
class Request:
    user_id: str
    metro: str
    exclude: frozenset[str]


@dataclass(frozen=True)
class History:
    interactions: pl.DataFrame
    businesses: pl.DataFrame
    split_start: datetime
    positive_min_stars: int

    def __post_init__(self) -> None:
        maximum = self.interactions["ts"].max()
        crosses_split = maximum is not None and maximum >= self.split_start
        if crosses_split:
            raise ValueError("History contains interactions at or after split_start")


class Recommender(Protocol):
    name: str

    def fit(self, history: History) -> None: ...

    def recommend(self, requests: Sequence[Request], k: int) -> list[list[str]]: ...

    def save(self, path: Path) -> None: ...

    @classmethod
    def load(cls, path: Path) -> Self: ...
