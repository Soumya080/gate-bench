"""Append-only JSONL shards, resume, and consolidation to Parquet (SPEC section 7)."""

import json
import os
import re
import time
from pathlib import Path
from typing import Any

import pandas as pd

FLUSH_EVERY = 200
# Also flush on a timer, so a killed slow run loses seconds of work and not 200 calls.
FLUSH_SECONDS = 5.0
KEY_FIELDS = ("prompt_id", "split", "case_id", "sample_idx")
# Two records with one key must agree on these. Latency, tokens and time may differ.
SAME_FIELDS = (
    "model",
    "backend",
    "request_seed",
    "temperature",
    "expected",
    "predicted",
    "correct",
    "invalid_reason",
)

Record = dict[str, Any]
Key = tuple[str, str, str, int]


def model_slug(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model)


def key_of(record: Record) -> Key:
    return tuple(record[field] for field in KEY_FIELDS)


def read_records(path: Path) -> list[Record]:
    """Complete lines only: a killed writer can leave half a line at the end."""
    complete = path.read_bytes().split(b"\n")[:-1]
    return [json.loads(line) for line in complete if line.strip()]


def load_keys(model_dir: Path) -> set[Key]:
    return {key_of(r) for path in model_dir.glob("*/*/part-*.jsonl") for r in read_records(path)}


def _drop_partial_line(path: Path) -> None:
    content = path.read_bytes()
    if content and not content.endswith(b"\n"):
        os.truncate(path, content.rfind(b"\n") + 1)


class ShardWriter:
    """Buffers records and appends them to <split>/<prompt_id>/part-<shard>.jsonl."""

    def __init__(self, model_dir: Path, shard: int) -> None:
        self.model_dir = model_dir
        self.shard = shard
        self.pending: list[Record] = []
        self.opened: set[Path] = set()
        self.last_flush = time.monotonic()

    def add(self, record: Record) -> None:
        self.pending.append(record)
        due = time.monotonic() - self.last_flush >= FLUSH_SECONDS
        if len(self.pending) >= FLUSH_EVERY or due:
            self.flush()

    def flush(self) -> None:
        by_path: dict[Path, list[str]] = {}
        for record in self.pending:
            folder = self.model_dir / record["split"] / record["prompt_id"]
            path = folder / f"part-{self.shard}.jsonl"
            by_path.setdefault(path, []).append(json.dumps(record, ensure_ascii=False) + "\n")
        for path, lines in by_path.items():
            if path not in self.opened:
                path.parent.mkdir(parents=True, exist_ok=True)
                if path.exists():
                    _drop_partial_line(path)
                self.opened.add(path)
            with path.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write("".join(lines))
        self.pending.clear()
        self.last_flush = time.monotonic()


def consolidate(model_dir: Path) -> dict[str, int]:
    """Write <split>.parquet, keeping the earliest record per key. Conflicts raise."""
    tables: dict[str, list[Record]] = {}
    for split_dir in sorted(p for p in model_dir.glob("*") if p.is_dir()):
        records = [
            r for path in sorted(split_dir.glob("*/part-*.jsonl")) for r in read_records(path)
        ]
        kept: dict[Key, Record] = {}
        for record in sorted(records, key=lambda r: r["ts"]):
            first = kept.setdefault(key_of(record), record)
            differs = [f for f in SAME_FIELDS if first[f] != record[f]]
            if differs:
                raise ValueError(f"conflicting records for {key_of(record)}: {', '.join(differs)}")
        tables[split_dir.name] = [kept[key] for key in sorted(kept)]
    # Written only after every split is clean.
    for split, rows in tables.items():
        temporary = model_dir / f"{split}.parquet.tmp"
        pd.DataFrame(rows).to_parquet(temporary, index=False)
        temporary.replace(model_dir / f"{split}.parquet")
    return {split: len(rows) for split, rows in tables.items()}
