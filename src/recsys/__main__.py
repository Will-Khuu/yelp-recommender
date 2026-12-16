import argparse
from pathlib import Path

from recsys.config import load_config
from recsys.data.ingest import ingest
from recsys.data.stats import write_stats
from recsys.eval.run import evaluate, write_reports
from recsys.eval.task import build_task
from recsys.models import REGISTRY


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
    args = parser.parse_args()
    if args.command == "evaluate":
        names = args.models.split(",")
        unknown = set(names) - REGISTRY.keys()
        if unknown:
            parser.error(f"Unknown models: {sorted(unknown)}; choices: {sorted(REGISTRY)}")
    cfg = load_config(args.config)
    if args.command == "ingest":
        ingest(cfg)
    if args.command == "evaluate":
        task = build_task(cfg, args.split)
        reports = [evaluate(task, REGISTRY[name]()) for name in names]
        write_reports(cfg, args.split, reports)
    else:
        print(write_stats(cfg))


if __name__ == "__main__":
    main()
