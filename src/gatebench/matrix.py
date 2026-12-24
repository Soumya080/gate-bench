"""Which (prompt, split, case, sample) items to run, sharding, and the stages (SPEC 9)."""

import asyncio
import hashlib
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import httpx

from gatebench.cache import ShardWriter, load_keys, model_slug, read_records
from gatebench.client import TransportError, ask, request_seed
from gatebench.config import Config, Sampling
from gatebench.prompts import load_prompt
from gatebench.propose import (
    Candidate,
    Proposer,
    accepted,
    draw_seen_cases,
    is_complete,
    load_candidates,
    propose,
    read_state,
)

# Stop when the server looks down, instead of retrying every remaining item.
MAX_CONSECUTIVE_FAILURES = 20

STAGES = (
    "noise_floor",
    "failures",
    "propose",
    "gate_pool",
    "seen",
    "validation_candidates",
    "heldout",
)


@dataclass(frozen=True)
class Item:
    prompt_id: str
    split: str
    case_id: str
    sample_idx: int


@dataclass
class Stats:
    items: int = 0
    in_shard: int = 0
    already_done: int = 0
    new_records: int = 0
    invalid: int = 0
    transport_failures: int = 0
    remaining: int = 0  # left for later by --max-requests


def noise_floor_items(seed_id: str, validation_ids: list[str], runs: int) -> list[Item]:
    """The seed on validation; the run index is the sample index."""
    return [
        Item(seed_id, "validation", case_id, run)
        for run in range(runs)
        for case_id in validation_ids
    ]


def seen_sample_indices(samples: int) -> range:
    """Seen cases are scored on fresh samples 1..S.

    Sample 0 of a seen case is the run it was selected on for failing, so it is never scored.
    """
    return range(1, samples + 1)


def stage_items(
    stage: str,
    config: Config,
    pools: dict[str, list[str]],
    seed_id: str,
    candidates: list[Candidate],
) -> list[Item]:
    """Ordered by prompt, so the server's prefix cache is reused."""

    def grid(prompts: list[str], split: str, cases: list[str], samples: range) -> list[Item]:
        return [Item(p, split, case, k) for p in prompts for case in cases for k in samples]

    everyone = [seed_id] + [c.prompt_id for c in candidates]
    if stage == "noise_floor":
        return noise_floor_items(seed_id, pools["validation"], config.seed_validation_runs)
    if stage == "failures":
        return grid([seed_id], "train", pools["failure_pool"], range(1))
    if stage == "gate_pool":
        return grid(everyone, "train", pools["gate_pool"], range(config.samples))
    if stage == "seen":
        samples = seen_sample_indices(config.samples)
        union = sorted({case for c in candidates for case in c.seen_case_ids})
        items = grid([seed_id], "train", union, samples)
        for c in candidates:
            items += grid([c.prompt_id], "train", c.seen_case_ids, samples)
        return items
    if stage == "validation_candidates":
        return grid(everyone[1:], "validation", pools["validation"], range(1))
    if stage == "heldout":
        return grid(everyone, "heldout", pools["heldout"], range(config.samples))
    raise ValueError(f"{stage!r} has no work items")


def parse_shard(text: str) -> tuple[int, int]:
    index, _, count = text.partition("/")
    if not (index.isdigit() and count.isdigit() and int(index) < int(count)):
        raise ValueError(f"--shard must be i/N with 0 <= i < N, got {text!r}")
    return int(index), int(count)


def shard_of(item: Item, count: int) -> int:
    return int(hashlib.sha256(f"{item.prompt_id}:{item.case_id}".encode()).hexdigest(), 16) % count


async def run_items(
    items: Iterable[Item],
    *,
    http: httpx.AsyncClient,
    config: Config,
    labels: tuple[str, ...],
    prompts: dict[str, str],
    rows: dict[str, dict],
    model_dir: Path,
    shard: tuple[int, int] = (0, 1),
    max_requests: int | None = None,
    backoff: float = 1.0,
    gpu: str = "unknown",
) -> Stats:
    """Run the items of this shard that are not cached yet. `rows` maps case id to data row."""
    items = list(items)
    index, count = shard
    mine = [item for item in items if shard_of(item, count) == index]
    done = load_keys(model_dir)
    pending = [i for i in mine if (i.prompt_id, i.split, i.case_id, i.sample_idx) not in done]
    stats = Stats(items=len(items), in_shard=len(mine), already_done=len(mine) - len(pending))
    selected = pending[:max_requests]
    stats.remaining = len(pending) - len(selected)

    backend, sampling = config.backend, config.sampling
    writer = ShardWriter(model_dir, index)
    slots = asyncio.Semaphore(backend.concurrency)
    consecutive_failures = 0

    async def one(item: Item, sampling: Sampling) -> None:
        nonlocal consecutive_failures
        try:
            row = rows[item.case_id]
            seed = request_seed(item.prompt_id, item.case_id, item.sample_idx)
            system, text = prompts[item.prompt_id], row["input"]["text"]
            try:
                answer = await ask(
                    http, backend, sampling, labels, system, text, seed, backoff=backoff
                )
            except TransportError as exc:
                stats.transport_failures += 1
                consecutive_failures += 1
                if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                    raise RuntimeError(f"{consecutive_failures} failures in a row: {exc}") from exc
                return
            consecutive_failures = 0
            expected = row["expected"]["intent"]
            writer.add(
                {
                    "model": backend.model,
                    "backend": backend.name,
                    "gpu": gpu,
                    "prompt_id": item.prompt_id,
                    "split": item.split,
                    "case_id": item.case_id,
                    "sample_idx": item.sample_idx,
                    "request_seed": seed,
                    "temperature": sampling.temperature,
                    "expected": expected,
                    "predicted": answer.predicted,
                    "correct": answer.predicted == expected,
                    "invalid_reason": answer.invalid_reason,
                    "latency_ms": answer.latency_ms,
                    "input_tokens": answer.input_tokens,
                    "output_tokens": answer.output_tokens,
                    "ts": datetime.now(UTC).isoformat(),
                }
            )
            stats.new_records += 1
            stats.invalid += answer.invalid_reason is not None
        finally:
            slots.release()

    try:
        async with asyncio.TaskGroup() as group:
            for item in selected:
                await slots.acquire()
                group.create_task(one(item, sampling))
    except* Exception as errors:
        raise errors.exceptions[0] from None
    finally:
        # Also runs on Ctrl+C.
        writer.flush()
    return stats


@dataclass
class Study:
    """Everything the stages need."""

    config: Config
    labels: tuple[str, ...]
    rows: dict[str, dict]  # case id -> data row, all splits
    pools: dict[str, list[str]]
    seed_id: str
    results_dir: Path

    @property
    def model_dir(self) -> Path:
        return self.results_dir / "outcomes" / model_slug(self.config.backend.model)


def seed_failures(study: Study) -> list[tuple[str, str, str, str | None]]:
    """(case id, text, expected, predicted) where the seed failed on sample 0, in pool order."""
    first: dict[str, dict] = {}
    for path in sorted((study.model_dir / "train" / study.seed_id).glob("part-*.jsonl")):
        for record in read_records(path):
            if record["sample_idx"] == 0:
                first.setdefault(record["case_id"], record)
    pool = study.pools["failure_pool"]
    if missing := sum(case not in first for case in pool):
        raise RuntimeError(f"{missing} failure-pool cases not run yet: finish stage `failures`")
    return [
        (case, study.rows[case]["input"]["text"], first[case]["expected"], first[case]["predicted"])
        for case in pool
        if not first[case]["correct"]
    ]


def dry_run_cases(study: Study) -> tuple[str, list[list[tuple[str, str, str | None]]]]:
    """The failure lists to size the proposer prompt with, and where they came from.

    Real seen cases if stage `failures` is done. Before that, a stand-in that errs on the long
    side: the longest failure-pool texts, each with the longest intent id as the wrong answer.
    """
    size = study.config.seen_per_candidate
    try:
        failures = seed_failures(study)
    except RuntimeError:
        longest_label = max(study.labels, key=len)
        rows = [study.rows[case] for case in study.pools["failure_pool"]]
        rows.sort(key=lambda row: len(row["input"]["text"]), reverse=True)
        cases = [
            (row["input"]["text"], row["expected"]["intent"], longest_label) for row in rows[:size]
        ]
        return "stand-in: longest failure-pool cases", [cases]
    by_id = {case: (text, expected, predicted) for case, text, expected, predicted in failures}
    lists = [
        [by_id[case] for case in draw_seen_cases(list(by_id), size, j)]
        for j in range(study.config.candidates)
    ]
    return "seed failures", lists


async def run_stages(
    study: Study,
    stages: tuple[str, ...],
    *,
    http: httpx.AsyncClient,
    proposer: Proposer,
    shard: tuple[int, int] = (0, 1),
    max_requests: int | None = None,
    gpu: str = "unknown",
    backoff: float = 1.0,
    report: Callable[[str, dict], None] = lambda stage, stats: None,
) -> bool:
    """Run stages in order. False if it stopped early, so later stages were not attempted."""
    budget = max_requests
    wanted = study.config.candidates
    for stage in stages:
        attempts = read_state(study.results_dir)
        if stage == "propose":
            if not is_complete(attempts, wanted):
                if shard[1] > 1:
                    raise RuntimeError("`propose` is not sharded: run `gb propose` once first")
                attempts, calls = await propose(
                    http,
                    study.config,
                    proposer,
                    study.labels,
                    study.results_dir,
                    study.seed_id,
                    seed_failures(study),
                    max_requests=budget,
                    backoff=backoff,
                )
                budget = None if budget is None else budget - calls
            report(
                stage,
                {
                    "candidates": len(accepted(attempts)),
                    "wanted": wanted,
                    "attempts": dict(Counter(a["outcome"] for a in attempts)),
                },
            )
            if not is_complete(attempts, wanted):
                return False
            continue

        candidates = []
        if stage not in ("noise_floor", "failures"):
            if not is_complete(attempts, wanted):
                raise RuntimeError(f"stage {stage} needs the candidates: run `gb propose` first")
            candidates = load_candidates(study.results_dir)
            if not candidates:
                raise RuntimeError("the proposer produced no valid candidate")
        items = stage_items(stage, study.config, study.pools, study.seed_id, candidates)
        prompts = {p: load_prompt(study.results_dir, p) for p in {i.prompt_id for i in items}}
        stats = await run_items(
            items,
            http=http,
            config=study.config,
            labels=study.labels,
            prompts=prompts,
            rows=study.rows,
            model_dir=study.model_dir,
            shard=shard,
            max_requests=budget,
            backoff=backoff,
            gpu=gpu,
        )
        report(stage, asdict(stats))
        if stats.remaining or stats.transport_failures:
            return False
        budget = None if budget is None else budget - stats.new_records
    return True
