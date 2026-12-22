import json
from pathlib import Path

import pytest
from conftest import ROOT

from gatebench.config import load_config
from gatebench.data import build_pools, file_sha256, load_split, write_manifest

SMOKE = load_config(ROOT / "configs" / "smoke.yaml")


def rows(prefix: str, count: int) -> list[dict]:
    return [{"id": f"{prefix}-{i}"} for i in range(count)]


def write_rows(path: Path, items: list[dict]) -> Path:
    path.write_text("".join(json.dumps(item) + "\n" for item in items), encoding="utf-8")
    return path


def test_pools_are_prefixes_and_disjoint() -> None:
    splits = {name: rows(name, 200) for name in ("train", "validation", "heldout")}
    pools = build_pools(splits, SMOKE)
    assert pools["gate_pool"] == [f"train-{i}" for i in range(50)]
    assert pools["failure_pool"] == [f"train-{i}" for i in range(50, 100)]
    assert pools["heldout"] == [f"heldout-{i}" for i in range(50)]
    assert pools["validation"] == [f"validation-{i}" for i in range(50)]


def test_load_split_checks_count_and_ids(tmp_path: Path) -> None:
    path = write_rows(tmp_path / "a.jsonl", rows("x", 3))
    assert len(load_split(path, 3)) == 3
    with pytest.raises(ValueError, match="expected 4"):
        load_split(path, 4)
    with pytest.raises(ValueError, match="unique"):
        load_split(write_rows(tmp_path / "b.jsonl", rows("x", 2) * 2), 4)


def test_load_split_keeps_line_separator_inside_text(tmp_path: Path) -> None:
    path = tmp_path / "a.jsonl"
    path.write_text('{"id": "1", "text": "a\u2028b"}\n', encoding="utf-8")
    assert load_split(path, 1)[0]["text"] == "a\u2028b"


def test_file_hash_ignores_line_ending_style(tmp_path: Path) -> None:
    (tmp_path / "lf").write_bytes(b"a\nb\n")
    (tmp_path / "crlf").write_bytes(b"a\r\nb\r\n")
    assert file_sha256(tmp_path / "lf") == file_sha256(tmp_path / "crlf")


def test_manifest_keeps_serve_check_fields_and_refuses_a_different_study(tmp_path: Path) -> None:
    write_manifest(tmp_path, SMOKE, {"train": "a"})
    path = tmp_path / "manifest.json"
    filled = {**json.loads(path.read_text(encoding="utf-8")), "vllm_version": "1.2.3"}
    path.write_text(json.dumps(filled), encoding="utf-8")

    write_manifest(tmp_path, SMOKE, {"train": "a"})
    assert json.loads(path.read_text(encoding="utf-8"))["vllm_version"] == "1.2.3"
    with pytest.raises(RuntimeError, match="data_sha256"):
        write_manifest(tmp_path, SMOKE, {"train": "b"})
    with pytest.raises(RuntimeError, match="profile"):
        write_manifest(tmp_path, load_config(ROOT / "configs" / "pilot.yaml"), {"train": "a"})
