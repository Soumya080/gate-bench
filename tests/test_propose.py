"""Proposer validation, seen-case sampling, and the whole smoke profile on a fake backend."""

import asyncio
import json
from pathlib import Path

import httpx
import numpy as np
import pytest
from conftest import ROOT

from gatebench.cache import consolidate, read_records
from gatebench.config import load_config
from gatebench.data import build_pools
from gatebench.matrix import STAGES, Study, dry_run_cases, run_stages, stage_items
from gatebench.prompts import save_prompt
from gatebench.propose import (
    Candidate,
    apply_edit,
    draw_seen_cases,
    dry_run,
    failures_table,
    load_candidates,
    proposer_from_env,
    read_state,
)

SMOKE = load_config(ROOT / "configs" / "smoke.yaml")
LABELS = tuple(f"intent_{i}" for i in range(9)) + ("oos",)
INTENTS = {label: label.replace("_", " ") for label in LABELS}


def reply(edit_type="instructions", instructions="Be careful.", descriptions=None, **extra) -> str:
    body = {
        "edit_type": edit_type,
        "instructions": instructions,
        "intent_descriptions": descriptions,
        "rationale": "why",
        **extra,
    }
    return json.dumps(body)


def apply(content: str):
    return apply_edit(content, "Classify.", INTENTS, LABELS)


def test_accepts_both_edit_types() -> None:
    _, instructions, intents = apply(reply())
    assert (instructions, intents) == ("Be careful.", INTENTS)
    changes = {"intent_3": "the third thing"}
    _, instructions, intents = apply(reply("intent_descriptions", None, changes))
    assert instructions == "Classify."
    assert intents["intent_3"] == "the third thing"
    assert list(intents) == list(INTENTS)


@pytest.mark.parametrize(
    ("content", "reason"),
    [
        ("not json", "not JSON"),
        (reply(extra=1), "schema"),
        ('{"edit_type": "instructions"}', "schema"),
        (reply(edit_type="other"), "schema"),
        (reply(descriptions={"intent_1": "x"}), "exactly one"),
        (reply(instructions=None), "exactly one"),
        (reply("intent_descriptions"), "that field is null"),
        (reply(instructions="x" * 2501), "exceed 2500"),
        (reply(instructions="   "), "empty"),
        (reply(instructions="Classify."), "identical"),
        (reply("intent_descriptions", None, {}), "between 1 and 8"),
        (reply("intent_descriptions", None, {label: "x" for label in LABELS[:9]}), "between"),
        (reply("intent_descriptions", None, {"nope": "x"}), "unknown intent"),
        (reply("intent_descriptions", None, {"intent_1": "x" * 301}), "over 300"),
        (reply("intent_descriptions", None, {"intent_1": " "}), "non-empty"),
        (reply()[:-1] + ', "rationale": "again"}', "duplicate"),
    ],
)
def test_rejects_bad_edits(content: str, reason: str) -> None:
    with pytest.raises(ValueError, match=reason):
        apply(content)


def test_seen_cases_are_seeded_by_candidate_number() -> None:
    ids = [f"c{i}" for i in range(30)]
    assert draw_seen_cases(ids, 10, 4) == draw_seen_cases(ids, 10, 4)
    assert draw_seen_cases(ids, 10, 4) != draw_seen_cases(ids, 10, 5)
    assert len(set(draw_seen_cases(ids, 10, 0))) == 10
    with pytest.raises(RuntimeError, match="only 30"):
        draw_seen_cases(ids, 31, 0)


def test_failures_table_escapes_cells() -> None:
    row = failures_table([("a|b\nc", "x", None)]).splitlines()[2]
    assert row == "| a\\|b c | x | (invalid answer) |"


def test_proposer_backend_from_env() -> None:
    same = proposer_from_env(SMOKE.backend, {})
    assert (same.model, same.external) == ("qwen2.5:1.5b", False)
    other = proposer_from_env(SMOKE.backend, {"PROPOSER_BASE_URL": "u", "PROPOSER_MODEL": "m"})
    assert (other.model, other.external) == ("m", True)
    with pytest.raises(RuntimeError, match="both"):
        proposer_from_env(SMOKE.backend, {"PROPOSER_MODEL": "m"})


def test_seen_stage_scores_only_fresh_samples() -> None:
    config = SMOKE.model_copy(update={"samples": 3})
    pools = {"failure_pool": [f"f{i}" for i in range(20)]}
    candidates = [Candidate("c1", ["f1", "f2"]), Candidate("c2", ["f2", "f3"])]
    items = stage_items("seen", config, pools, "seed", candidates)
    assert {i.sample_idx for i in items} == {1, 2, 3}
    assert {i.case_id for i in items if i.prompt_id == "seed"} == {"f1", "f2", "f3"}
    assert len(items) == (3 + 2 + 2) * 3
    selection = stage_items("failures", config, pools, "seed", [])
    assert {i.sample_idx for i in selection} == {0}
    assert not set(items) & set(selection)  # the selection run is never a scoring run


class FakeBackend:
    """Random labels seeded by the request seed; a different valid edit for each proposer call."""

    def __init__(self) -> None:
        self.router_calls = 0
        self.proposer_calls = 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        sent = json.loads(request.content)
        if sent["messages"][0]["role"] == "user":
            self.proposer_calls += 1
            # The first reply is invalid, so the retry path runs too.
            content = reply(instructions=f"Version {self.proposer_calls}.")
            if self.proposer_calls == 1:
                content = "oops"
        else:
            self.router_calls += 1
            label = LABELS[int(np.random.default_rng(sent["seed"]).integers(len(LABELS)))]
            content = json.dumps({"intent": label})
        choice = {"finish_reason": "stop", "message": {"content": content}}
        return httpx.Response(200, json={"choices": [choice]})


def fake_study(results: Path) -> Study:
    rng = np.random.default_rng(0)
    splits = {
        name: [
            {
                "id": f"{name}-{i}",
                "input": {"text": f"{name} {i}"},
                "expected": {"intent": LABELS[int(rng.integers(len(LABELS)))]},
            }
            for i in range(120)
        ]
        for name in ("train", "validation", "heldout")
    }
    return Study(
        config=SMOKE,
        labels=LABELS,
        rows={row["id"]: row for rows in splits.values() for row in rows},
        pools=build_pools(splits, SMOKE),
        seed_id=save_prompt(results, "Classify.", INTENTS, role="seed"),
        results_dir=results,
    )


def run(study: Study, fake: FakeBackend, stages=STAGES, **kwargs) -> tuple[bool, dict]:
    reports: dict[str, dict] = {}

    async def go() -> bool:
        async with httpx.AsyncClient(transport=httpx.MockTransport(fake)) as http:
            return await run_stages(
                study,
                stages,
                http=http,
                proposer=proposer_from_env(study.config.backend, {}),
                gpu="fake gpu",
                report=reports.__setitem__,
                backoff=0,
                **kwargs,
            )

    return asyncio.run(go()), reports


def all_records(study: Study) -> list[dict]:
    return [r for p in study.model_dir.glob("*/*/part-*.jsonl") for r in read_records(p)]


def test_smoke_profile_end_to_end_and_rerun(tmp_path: Path) -> None:
    study, fake = fake_study(tmp_path), FakeBackend()
    finished, reports = run(study, fake)
    assert finished
    assert list(reports) == list(STAGES)
    assert reports["propose"]["candidates"] == 2
    candidates = load_candidates(tmp_path)
    union = {case for c in candidates for case in c.seen_case_ids}

    counts = {s: reports[s]["new_records"] for s in STAGES if s != "propose"}
    assert counts == {
        "noise_floor": 100,
        "failures": 50,
        "gate_pool": 300,
        "seen": (2 * 10 + len(union)) * 2,
        "validation_candidates": 100,
        "heldout": 300,
    }
    records = all_records(study)
    assert len(records) == sum(counts.values()) == fake.router_calls
    assert {r["gpu"] for r in records} == {"fake gpu"}

    seen_records = [r for r in records if r["split"] == "train" and r["case_id"] in union]
    assert all(r["prompt_id"] == study.seed_id for r in seen_records if r["sample_idx"] == 0)
    for candidate in candidates:
        own = [r for r in seen_records if r["prompt_id"] == candidate.prompt_id]
        assert sorted({r["sample_idx"] for r in own}) == [1, 2]

    train_rows = sum(counts[s] for s in ("failures", "gate_pool", "seen"))
    assert consolidate(study.model_dir) == {"heldout": 300, "train": train_rows, "validation": 200}

    calls = (fake.router_calls, fake.proposer_calls)
    finished, _ = run(study, fake)
    assert finished
    assert (fake.router_calls, fake.proposer_calls) == calls


def test_budget_stops_between_stages_and_resumes(tmp_path: Path) -> None:
    study, fake = fake_study(tmp_path), FakeBackend()
    finished, reports = run(study, fake, max_requests=152)  # 100 + 50 + 2 proposer calls
    assert not finished
    assert (fake.router_calls, fake.proposer_calls) == (150, 2)
    assert list(reports) == ["noise_floor", "failures", "propose"]
    assert [a["outcome"] for a in read_state(tmp_path)] == ["accepted"]
    finished, _ = run(study, fake)
    assert finished
    assert len(all_records(study)) == fake.router_calls


def test_candidate_stages_need_a_finished_proposal(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="gb propose"):
        run(fake_study(tmp_path), FakeBackend(), stages=("heldout",))


def test_dry_run_only_tokenizes(tmp_path: Path) -> None:
    study = fake_study(tmp_path)
    paths = []

    def handler(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        return httpx.Response(200, json={"count": 100 + len(paths)})

    async def count(case_lists: list) -> dict:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            proposer = proposer_from_env(SMOKE.backend, {})
            return await dry_run(http, SMOKE, proposer, tmp_path, study.seed_id, case_lists)

    source, case_lists = dry_run_cases(study)  # nothing has run yet
    assert source.startswith("stand-in")
    assert [len(cases) for cases in case_lists] == [SMOKE.seen_per_candidate]
    run(study, FakeBackend(), stages=("failures",))
    source, case_lists = dry_run_cases(study)
    assert (source, len(case_lists)) == ("seed failures", SMOKE.candidates)
    result = asyncio.run(count(case_lists))
    assert result["prompt_tokens"] == 102  # the largest
    assert result["total"] == 102 + result["reply_max_tokens"]
    assert set(paths) == {"/tokenize"}
