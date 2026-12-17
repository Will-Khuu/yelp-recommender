import argparse
import json
from dataclasses import asdict
from pathlib import Path

import polars as pl

from recsys.config import load_config
from recsys.data.ingest import ingest
from recsys.data.stats import write_stats
from recsys.eval.run import evaluate, write_reports
from recsys.eval.task import build_task
from recsys.models import REGISTRY
from recsys.retrieval import DEFAULT_SIZES, candidate_recall, default_generator


def main() -> None:
    parser = argparse.ArgumentParser(prog="recsys")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("ingest", "stats"):
        command = commands.add_parser(name)
        command.add_argument("--config", type=Path, required=True)
    command = commands.add_parser("evaluate")
    command.add_argument("--config", type=Path, required=True)
    command.add_argument("--split", choices=("val", "test"), default="val")
    command.add_argument("--models", default="popular,recent_popular,als")
    command = commands.add_parser("retrieve")
    command.add_argument("--config", type=Path, required=True)
    command.add_argument("--split", choices=("val", "test"), default="val")
    command = commands.add_parser("rank")
    command.add_argument("--config", type=Path, required=True)
    command.add_argument("--split", choices=("val", "test"), default="val")
    command = commands.add_parser("bundle")
    command.add_argument("--config", type=Path, required=True)
    command.add_argument("--out", type=Path, required=True)
    command.add_argument("--split", choices=("val", "test"), default="val")
    args = parser.parse_args()
    if args.command == "evaluate":
        names = args.models.split(",")
        unknown = set(names) - REGISTRY.keys()
        if unknown:
            parser.error(f"Unknown models: {sorted(unknown)}; choices: {sorted(REGISTRY)}")
    cfg = load_config(args.config)
    if args.command == "ingest":
        ingest(cfg)
        print(write_stats(cfg))
    elif args.command == "stats":
        print(write_stats(cfg))
    elif args.command == "evaluate":
        task = build_task(cfg, args.split)
        reports = [evaluate(task, REGISTRY[name]()) for name in names]
        write_reports(cfg, args.split, reports)
    elif args.command == "bundle":
        from recsys.serving.bundle import build_bundle

        build_bundle(cfg, args.out, args.split)
        print(args.out)
    elif args.command == "rank":
        from recsys.ranking.pipeline import run_test, run_val, write_ranker_report

        report = run_val(cfg) if args.split == "val" else run_test(cfg)
        write_ranker_report(cfg, args.split, report)
    elif args.command == "retrieve":
        task = build_task(cfg, args.split)
        sizes = DEFAULT_SIZES
        generator = default_generator()
        generator.fit(task.history)
        candidates = generator.generate(task.requests)
        report = candidate_recall(candidates, task, generator.sources)
        cfg.reports_dir.mkdir(parents=True, exist_ok=True)
        prefix = cfg.reports_dir / f"retrieval_{args.split}"
        prefix.with_suffix(".json").write_text(json.dumps(asdict(report), indent=2) + "\n")
        lines = [f"# Candidate retrieval: {args.split}", ""]
        for label, summary in [("overall", report.overall), *report.slices.items()]:
            lines.extend(
                [
                    f"## {label}",
                    "",
                    f"Users: {summary['users']}",
                    "",
                    f"Candidate recall: {summary['candidate_recall']:.6f}",
                    "",
                    f"Mean list length: {summary['mean_list_length']:.3f}",
                    "",
                    "| Source | Recall | Only-by-source share | Covered users |",
                    "| --- | ---: | ---: | ---: |",
                ]
            )
            for name in sizes:
                recall = summary["source_recall"].get(name, 0.0)
                only = summary["only_by_source"].get(name, 0.0)
                covered = summary["covered_share"][name]
                lines.append(f"| {name} | {recall:.6f} | {only:.6f} | {covered:.6f} |")
            lines.append("")
        markdown = "\n".join(lines) + "\n"
        prefix.with_suffix(".md").write_text(markdown)
        schema = {"user_id": pl.String, "business_id": pl.String, "list_position": pl.Int64}
        schema.update({f"rank_{name}": pl.Int64 for name in sizes})
        rows = [
            (
                request.user_id,
                item.business_id,
                position,
                *(item.source_ranks.get(name) for name in sizes),
            )
            for request, ranked in zip(task.requests, candidates, strict=True)
            for position, item in enumerate(ranked)
        ]
        cfg.data_dir.mkdir(parents=True, exist_ok=True)
        pl.DataFrame(rows, schema=schema, orient="row").write_parquet(
            cfg.data_dir / f"candidates_{args.split}.parquet"
        )
        print(markdown, end="")


if __name__ == "__main__":
    main()
