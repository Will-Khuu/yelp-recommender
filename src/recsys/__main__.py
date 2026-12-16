import argparse
from pathlib import Path

from recsys.config import load_config
from recsys.data.ingest import ingest
from recsys.data.stats import write_stats


def main() -> None:
    parser = argparse.ArgumentParser(prog="recsys")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("ingest", "stats"):
        command = commands.add_parser(name)
        command.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.command == "ingest":
        ingest(cfg)
    print(write_stats(cfg))


if __name__ == "__main__":
    main()
