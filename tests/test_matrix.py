import asyncio
import json
from pathlib import Path

import httpx
import pandas as pd
import pytest
from conftest import ROOT

from gatebench import matrix
from gatebench.cache import ShardWriter, consolidate, load_keys, read_records
from gatebench.config import load_config
from gatebench.matrix import Item, noise_floor_items, parse_shard, run_items, shard_of

CONFIG = load_config(ROOT / "configs" / "smoke.yaml")
IDS = [f"case-{i}" for i in range(30)]
ROWS = {i: {"input": {"text": i}, "expected": {"intent": "oos"}} for i in IDS}
ITEMS = noise_floor_items("seed", IDS, 2)
ALL_KEYS = {(i.prompt_id, i.split, i.case_id, i.sample_idx) for i in ITEMS}
OK = {"choices": [{"finish_reason": "stop", "message": {"content": '{"intent": "oos"}'}}]}


def run(model_dir: Path, handler=None, **kwargs):
    async def go():
        transport = httpx.MockTransport(handler or (lambda r: httpx.Response(200, json=OK)))
        async with httpx.AsyncClient(transport=transport) as http:
            return await run_items(
                ITEMS,
                http=http,
                config=CONFIG,
                labels=("oos",),
                prompts={"seed": "sys"},
                rows=ROWS,
                model_dir=model_dir,
                backoff=0,
                **kwargs,
            )

    return asyncio.run(go())


def records(model_dir: Path) -> list[dict]:
    return [r for p in model_dir.glob("*/*/part-*.jsonl") for r in read_records(p)]


def test_budget_stop_then_resume_has_no_duplicates_and_no_gaps(tmp_path: Path) -> None:
    assert run(tmp_path, max_requests=17).new_records == 17
    stats = run(tmp_path)
    assert (stats.already_done, stats.new_records) == (17, 43)
    assert len(records(tmp_path)) == 60
    assert load_keys(tmp_path) == ALL_KEYS


def test_crash_midway_keeps_finished_calls(tmp_path: Path) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=OK) if calls <= 25 else httpx.Response(400)

    with pytest.raises(Exception, match="HTTP 400"):
        run(tmp_path, handler)
    saved = len(records(tmp_path))
    assert 0 < saved <= 25
    run(tmp_path)
    assert len(records(tmp_path)) == 60
    assert load_keys(tmp_path) == ALL_KEYS


def test_half_written_last_line_is_rerun(tmp_path: Path) -> None:
    run(tmp_path)
    path = tmp_path / "validation" / "seed" / "part-0.jsonl"
    path.write_bytes(path.read_bytes()[:-40])
    assert len(load_keys(tmp_path)) == 59
    assert run(tmp_path).new_records == 1
    assert len(records(tmp_path)) == 60


def test_transport_failures_are_not_recorded(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        text = json.loads(request.content)["messages"][1]["content"]
        return httpx.Response(500) if text == "case-3" else httpx.Response(200, json=OK)

    stats = run(tmp_path, handler)
    assert (stats.transport_failures, stats.new_records) == (2, 58)


def test_stops_when_the_server_is_down(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(matrix, "MAX_CONSECUTIVE_FAILURES", 3)
    with pytest.raises(RuntimeError, match="failures in a row"):
        run(tmp_path, lambda r: httpx.Response(500))


@pytest.mark.parametrize("count", [1, 2, 4, 7])
def test_shards_cover_every_item_exactly_once(count: int) -> None:
    covered = [i for n in range(count) for i in ITEMS if shard_of(i, count) == n]
    assert sorted(covered, key=repr) == sorted(ITEMS, key=repr)


def test_shard_runs_write_their_own_part_files(tmp_path: Path) -> None:
    for index in (0, 1):
        run(tmp_path, shard=(index, 2))
    assert sorted(p.name for p in tmp_path.glob("*/*/*.jsonl")) == ["part-0.jsonl", "part-1.jsonl"]
    assert len(records(tmp_path)) == 60


def test_samples_of_one_case_share_a_shard() -> None:
    assert shard_of(Item("p", "validation", "c", 0), 5) == shard_of(Item("p", "train", "c", 4), 5)


@pytest.mark.parametrize("text", ["2/2", "-1/2", "1", "a/b"])
def test_bad_shard_text(text: str) -> None:
    with pytest.raises(ValueError):
        parse_shard(text)


def test_consolidate_dedupes_and_detects_conflicts(tmp_path: Path) -> None:
    run(tmp_path)
    first = records(tmp_path)[0]
    repeat = {**first, "ts": "9999", "latency_ms": 1.0}
    writer = ShardWriter(tmp_path, shard=1)
    writer.add(repeat)
    writer.flush()
    assert consolidate(tmp_path) == {"validation": 60}
    table = pd.read_parquet(tmp_path / "validation.parquet")
    assert len(table) == 60
    assert not (table["ts"] == "9999").any()

    writer.add({**repeat, "predicted": "other"})
    writer.flush()
    with pytest.raises(ValueError, match="conflicting records"):
        consolidate(tmp_path)
