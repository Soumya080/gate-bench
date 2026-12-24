"""The `gb` command."""

import argparse
import asyncio
import json
import sys
from dataclasses import asdict
from pathlib import Path

from gatebench.cache import consolidate, model_slug
from gatebench.client import (
    RequestRejected,
    TransportError,
    ask,
    detect_gpu,
    make_http,
    probe_server,
    request_seed,
)
from gatebench.config import Config, load_config
from gatebench.data import (
    build_pools,
    check_manifest,
    ensure_cookbook,
    load_data,
    prepare,
    read_manifest,
    record_server,
)
from gatebench.matrix import STAGES, Study, dry_run_cases, parse_shard, run_stages
from gatebench.prompts import list_prompts, load_labels, load_prompt
from gatebench.propose import dry_run, proposer_from_env
from gatebench.scenarios import load_arena_config, run_arena


def _study(args: argparse.Namespace) -> tuple:
    """Config, labels, data and seed prompt, shared by the commands that call the model."""
    config = load_config(args.configs / f"{args.profile}.yaml")
    labels = load_labels(ensure_cookbook(args.third_party))
    splits, data_sha256 = load_data(args.data)
    seeds = [pid for pid, role, _ in list_prompts(args.results) if role == "seed"]
    if len(seeds) != 1:
        raise RuntimeError(f"expected one seed prompt in {args.results}: run `gb prepare`")
    return config, labels, splits, data_sha256, seeds[0]


async def _serve_check(args: argparse.Namespace) -> None:
    config, labels, splits, data_sha256, seed_id = _study(args)
    case = splits["validation"][0]
    async with make_http() as http:
        server = await probe_server(http, config.backend)
        answer = await ask(
            http,
            config.backend,
            config.sampling,
            labels,
            load_prompt(args.results, seed_id),
            case["input"]["text"],
            request_seed(seed_id, case["id"], 0),
        )
    record_server(args.results, config, data_sha256, server)
    print(json.dumps({**server, "case": case["id"], "expected": case["expected"]["intent"],
                      "answer": asdict(answer)}, indent=2))  # fmt: skip


def _load_study(args: argparse.Namespace) -> tuple[Study, dict[str, str]]:
    config, labels, splits, data_sha256, seed_id = _study(args)
    _check_pools(args.data, config, splits)
    study = Study(
        config=config,
        labels=labels,
        rows={row["id"]: row for rows in splits.values() for row in rows},
        pools=build_pools(splits, config),
        seed_id=seed_id,
        results_dir=args.results,
    )
    return study, data_sha256


async def _dry_run(args: argparse.Namespace) -> None:
    study, _ = _load_study(args)
    source, case_lists = dry_run_cases(study)
    async with make_http() as http:
        counted = await dry_run(
            http,
            study.config,
            proposer_from_env(study.config.backend),
            study.results_dir,
            study.seed_id,
            case_lists,
        )
    print(json.dumps({"failures": source, **counted}, indent=2))


async def _matrix(args: argparse.Namespace, stages: tuple[str, ...]) -> None:
    study, data_sha256 = _load_study(args)
    config = study.config
    failed = 0

    def report(stage: str, stats: dict) -> None:
        nonlocal failed
        failed += stats.get("transport_failures", 0)
        print(json.dumps({"stage": stage, **stats}), flush=True)

    async with make_http() as http:
        check_manifest(args.results, config, data_sha256, await probe_server(http, config.backend))
        finished = await run_stages(
            study,
            stages,
            http=http,
            proposer=proposer_from_env(config.backend),
            shard=parse_shard(args.shard),
            max_requests=args.max_requests,
            gpu=detect_gpu(),
            report=report,
        )
    if failed:
        raise RuntimeError("some calls failed and were not recorded; run again to retry them")
    if not finished:
        print("stopped early; run again to continue")


def _check_pools(data_dir: Path, config: Config, splits: dict) -> None:
    path = data_dir / "pools.json"
    if json.loads(path.read_text(encoding="utf-8")) != build_pools(splits, config):
        raise RuntimeError(f"{path} is for another profile: run `gb prepare` again")


def _parser() -> argparse.ArgumentParser:
    paths = argparse.ArgumentParser(add_help=False)
    paths.add_argument("--configs", type=Path, default=Path("configs"))
    paths.add_argument("--third-party", type=Path, default=Path("third_party"))
    paths.add_argument("--data", type=Path, default=Path("data"))
    paths.add_argument("--results", type=Path, default=Path("results"))
    profile = argparse.ArgumentParser(add_help=False)
    profile.add_argument("--profile", choices=("smoke", "pilot", "full"), required=True)

    parser = argparse.ArgumentParser(prog="gb")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "prepare", parents=[paths, profile], help="clone the cookbook, build data and manifest"
    )
    commands.add_parser(
        "serve-check", parents=[paths], help="send one case and record the server"
    ).add_argument("--profile", choices=("smoke", "pilot", "full"))
    matrix = commands.add_parser("matrix", parents=[paths, profile], help="run model calls")
    matrix.add_argument("--stage", choices=STAGES, help="default: every stage, in order")
    matrix.add_argument("--shard", default="0/1", metavar="i/N")
    matrix.add_argument("--max-requests", type=int)
    propose = commands.add_parser(
        "propose", parents=[paths, profile], help="generate the candidates (not sharded)"
    )
    propose.add_argument("--max-requests", type=int)
    propose.add_argument(
        "--dry-run", action="store_true", help="only count the proposer prompt's tokens"
    )
    propose.set_defaults(shard="0/1", stage="propose")
    commands.add_parser("consolidate", parents=[paths], help="write one Parquet file per split")
    arena = commands.add_parser("arena", help="play gates on synthetic scenarios (CPU)")
    arena.add_argument("--config", type=Path, required=True)
    arena.add_argument("--out", type=Path, default=Path("results/arena"))
    prompts = commands.add_parser("prompts", help="the prompt store")
    prompts.add_subparsers(dest="action", required=True).add_parser("list", parents=[paths])
    return parser


def _run(args: argparse.Namespace) -> None:
    if args.command == "prepare":
        config = load_config(args.configs / f"{args.profile}.yaml")
        print(json.dumps(prepare(config, args.third_party, args.data, args.results), indent=2))
    elif args.command == "serve-check":
        # Without --profile, use the one the results directory was prepared for.
        args.profile = args.profile or read_manifest(args.results)["profile"]
        asyncio.run(_serve_check(args))
    elif args.command == "propose" and args.dry_run:
        asyncio.run(_dry_run(args))
    elif args.command in ("matrix", "propose"):
        if args.max_requests is not None and args.max_requests < 0:
            raise ValueError("--max-requests cannot be negative")
        asyncio.run(_matrix(args, (args.stage,) if args.stage else STAGES))
    elif args.command == "arena":
        table = run_arena(load_arena_config(args.config))
        args.out.mkdir(parents=True, exist_ok=True)
        path = args.out / f"{args.config.stem}.csv"
        table.to_csv(path, index=False)
        columns = [c for c in table.columns if not c.endswith("_se")]
        print(table[columns].T.to_string(header=False))
        print(f"written: {path}")
    elif args.command == "consolidate":
        model = read_manifest(args.results)["model"]
        if model is None:
            raise RuntimeError("nothing to consolidate: no server recorded yet")
        print(json.dumps(consolidate(args.results / "outcomes" / model_slug(model)), indent=2))
    else:
        for pid, role, chars in list_prompts(args.results):
            print(f"{pid}  {role:<9}  {chars} chars")


def main(argv: list[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    try:
        _run(args)
    except KeyboardInterrupt:
        sys.exit("interrupted; finished calls are saved, run again to resume")
    except (RuntimeError, ValueError, RequestRejected, TransportError) as exc:
        sys.exit(f"error: {exc}")
