"""The `gb` command."""

import argparse
import json
from pathlib import Path

from gatebench.config import load_config
from gatebench.data import prepare


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="gb")
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="clone the cookbook, build data, pools and manifest")
    prep.add_argument("--profile", choices=("smoke", "pilot", "full"), required=True)
    prep.add_argument("--configs", type=Path, default=Path("configs"))
    prep.add_argument("--third-party", type=Path, default=Path("third_party"))
    prep.add_argument("--data", type=Path, default=Path("data"))
    prep.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args(argv)

    config = load_config(args.configs / f"{args.profile}.yaml")
    counts = prepare(config, args.third_party, args.data, args.results)
    print(json.dumps(counts, indent=2))
