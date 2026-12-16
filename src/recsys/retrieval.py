import json
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import zip_longest
from pathlib import Path

from recsys.eval.task import EvalTask
from recsys.models import REGISTRY
from recsys.models.base import History, Recommender, Request


@dataclass(frozen=True)
class Candidate:
    business_id: str
    source_ranks: dict[str, int]


class CandidateGenerator:
    def __init__(self, sources: dict[str, Recommender], per_source: dict[str, int], backfill: str):
        if backfill not in sources:
            raise ValueError("Backfill must be a source name")
        if sources.keys() != per_source.keys():
            raise ValueError("Sources and per_source must have the same names")
        if any(size <= 0 for size in per_source.values()):
            raise ValueError("Source sizes must be positive")
        self.backfill = backfill
        self.sources = sources
        self.per_source = per_source

    def fit(self, history: History) -> None:
        for source in self.sources.values():
            source.fit(history)

    def generate(self, requests: Sequence[Request]) -> list[list[Candidate]]:
        if not requests:
            return []
        results = {name: [[] for _ in requests] for name in self.sources}
        budgets = [self.per_source[self.backfill] for _ in requests]
        for name, source in self.sources.items():
            if name == self.backfill:
                continue
            covers = getattr(source, "covers", None)
            positions = []
            for position, request in enumerate(requests):
                if covers is None or covers(request.user_id):
                    positions.append(position)
                else:
                    budgets[position] += self.per_source[name]
            if not positions:
                continue
            ranked = source.recommend([requests[i] for i in positions], self.per_source[name])
            if len(ranked) != len(positions):
                raise ValueError(f"{name}: result count mismatch")
            for position, items in zip(positions, ranked, strict=True):
                results[name][position] = items
        ranked = self.sources[self.backfill].recommend(requests, max(budgets))
        if len(ranked) != len(requests):
            raise ValueError(f"{self.backfill}: result count mismatch")
        results[self.backfill] = [
            items[:budget] for items, budget in zip(ranked, budgets, strict=True)
        ]
        merged = []
        for position in range(len(requests)):
            ranks = {}
            for name, ranked in results.items():
                for rank, business in enumerate(ranked[position]):
                    ranks.setdefault(business, {}).setdefault(name, rank)
            ordered = {}
            lists = [ranked[position] for ranked in results.values()]
            for round_items in zip_longest(*lists):
                for business in round_items:
                    if business is not None:
                        ordered.setdefault(business, Candidate(business, ranks[business]))
            merged.append(list(ordered.values()))
        return merged

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        (path / "generator.json").write_text(
            json.dumps(
                {
                    "sources": list(self.sources),
                    "per_source": self.per_source,
                    "backfill": self.backfill,
                }
            )
            + "\n"
        )
        for name, source in self.sources.items():
            source.save(path / name)

    @classmethod
    def load(cls, path: Path) -> "CandidateGenerator":
        meta = json.loads((path / "generator.json").read_text())
        sources = {name: REGISTRY[name].load(path / name) for name in meta["sources"]}
        return cls(sources, meta["per_source"], meta["backfill"])


@dataclass(frozen=True)
class CandidateReport:
    overall: dict[str, float | int | dict[str, float]]
    slices: dict[str, dict[str, float | int | dict[str, float]]]


def candidate_recall(
    candidates: list[list[Candidate]], task: EvalTask, sources: dict[str, Recommender]
) -> CandidateReport:
    if len(candidates) != len(task.requests):
        raise ValueError("Candidate count must match task requests")
    values = []
    for request, ranked in zip(task.requests, candidates, strict=True):
        truth = task.truth[request.user_id]
        denominator = len(truth)
        found = {item.business_id for item in ranked} & truth
        per_source = {
            name: {item.business_id for item in ranked if name in item.source_ranks} & truth
            for name in sources
        }
        only = {
            name: sum(
                item.source_ranks.keys() == {name} for item in ranked if item.business_id in truth
            )
            for name in sources
        }
        values.append(
            {
                "covered_share": {
                    name: float(source.covers(request.user_id))
                    if hasattr(source, "covers")
                    else 1.0
                    for name, source in sources.items()
                },
                "candidate_recall": len(found) / denominator if denominator else 0.0,
                "mean_list_length": len(ranked),
                "source_recall": {
                    name: len(items) / denominator if denominator else 0.0
                    for name, items in per_source.items()
                },
                "only_by_source": {
                    name: count / denominator if denominator else 0.0
                    for name, count in only.items()
                },
            }
        )

    def summarize(indices):
        size = len(indices)
        summary = {"users": size}
        for metric in ("candidate_recall", "mean_list_length"):
            summary[metric] = sum(values[i][metric] for i in indices) / size if size else 0.0
        for metric in ("source_recall", "only_by_source", "covered_share"):
            summary[metric] = {
                name: sum(values[i][metric][name] for i in indices) / size if size else 0.0
                for name in sources
            }
        for name, source in sources.items():
            if not hasattr(source, "covers"):
                summary["covered_share"][name] = 1.0
        return summary

    return CandidateReport(
        summarize(list(range(len(task.requests)))),
        {
            name: summarize(
                [
                    i
                    for i, request in enumerate(task.requests)
                    if task.slices[request.user_id] == name
                ]
            )
            for name in ("cold", "light", "warm")
        },
    )


DEFAULT_SIZES = {"two_tower": 300, "als": 300, "recent_popular": 100}


def default_generator() -> CandidateGenerator:
    return CandidateGenerator(
        {name: REGISTRY[name]() for name in DEFAULT_SIZES},
        DEFAULT_SIZES,
        backfill="recent_popular",
    )
