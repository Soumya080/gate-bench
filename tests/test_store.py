"""Prompt store and the manifest guard."""

from pathlib import Path

import pytest
from conftest import ROOT

from gatebench.config import load_config
from gatebench.data import check_manifest, record_server, write_manifest
from gatebench.prompts import list_prompts, load_prompt, load_prompt_files, save_prompt

SMOKE = load_config(ROOT / "configs" / "smoke.yaml")
DATA = {"train": "a"}
SERVER = {
    "model": "m",
    "backend": "vllm",
    "vllm_version": "1.0",
    "structured_output": "json_schema",
}


def test_store_round_trip(tmp_path: Path, recipe_dir: Path) -> None:
    files = load_prompt_files(recipe_dir / "prompts")
    seed = save_prompt(tmp_path, *files, role="seed")
    assert save_prompt(tmp_path, *files, role="candidate") == seed
    other = save_prompt(tmp_path, "Other.", files[1], role="candidate", parent=seed)
    listed = list_prompts(tmp_path)
    assert listed[0] == (seed, "seed", 4624)
    assert listed[1][:2] == (other, "candidate")
    assert load_prompt(tmp_path, seed).startswith("Classify")
    (tmp_path / "prompts" / seed / "instructions.md").write_text("edited", encoding="utf-8")
    with pytest.raises(ValueError, match="different id"):
        load_prompt(tmp_path, seed)


def test_matrix_needs_a_serve_check(tmp_path: Path) -> None:
    write_manifest(tmp_path, SMOKE, DATA)
    with pytest.raises(RuntimeError, match="serve-check"):
        check_manifest(tmp_path, SMOKE, DATA, SERVER)


@pytest.mark.parametrize("field", list(SERVER))
def test_guard_refuses_a_different_server(tmp_path: Path, field: str) -> None:
    write_manifest(tmp_path, SMOKE, DATA)
    record_server(tmp_path, SMOKE, DATA, SERVER)
    check_manifest(tmp_path, SMOKE, DATA, SERVER)
    changed = {**SERVER, field: "something-else"}
    with pytest.raises(RuntimeError, match=field):
        check_manifest(tmp_path, SMOKE, DATA, changed)
    with pytest.raises(RuntimeError, match=field):
        record_server(tmp_path, SMOKE, DATA, changed)


def test_guard_refuses_different_sampling(tmp_path: Path) -> None:
    write_manifest(tmp_path, SMOKE, DATA)
    record_server(tmp_path, SMOKE, DATA, SERVER)
    sampling = SMOKE.sampling.model_copy(update={"temperature": 0.2})
    with pytest.raises(RuntimeError, match="sampling"):
        check_manifest(tmp_path, SMOKE.model_copy(update={"sampling": sampling}), DATA, SERVER)
