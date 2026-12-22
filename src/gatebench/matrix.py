"""Which (prompt, split, case, sample) items to run, sharding, and the run loop."""

import asyncio
import hashlib
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import httpx

from gatebench.cache import ShardWriter, load_keys
from gatebench.client import TransportError, ask, request_seed
from gatebench.config import Config, Sampling

# Stop when the server looks down, instead of retrying every remaining item.
MAX_CONSECUTIVE_FAILURES = 20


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


def noise_floor_items(seed_id: str, validation_ids: list[str], runs: int) -> list[Item]:
    """The seed on validation; the run index is the sample index."""
    return [
        Item(seed_id, "validation", case_id, run)
        for run in range(runs)
        for case_id in validation_ids
    ]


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
) -> Stats:
    """Run the items of this shard that are not cached yet. `rows` maps case id to data row."""
    items = list(items)
    index, count = shard
    mine = [item for item in items if shard_of(item, count) == index]
    done = load_keys(model_dir)
    pending = [i for i in mine if (i.prompt_id, i.split, i.case_id, i.sample_idx) not in done]
    stats = Stats(items=len(items), in_shard=len(mine), already_done=len(mine) - len(pending))
    pending = pending[:max_requests]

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
            for item in pending:
                await slots.acquire()
                group.create_task(one(item, sampling))
    except* Exception as errors:
        raise errors.exceptions[0] from None
    finally:
        # Also runs on Ctrl+C.
        writer.flush()
    return stats
