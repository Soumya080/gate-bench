import json
import shutil
from pathlib import Path

import pytest

from gatebench.prompts import (
    load_labels,
    load_prompt_files,
    prompt_id,
    render_prompt,
    validate_prompt,
)


@pytest.fixture
def seed_dir(recipe_dir: Path, tmp_path: Path) -> Path:
    """The seed prompt files, copied from the pinned clone at test time."""
    return Path(shutil.copytree(recipe_dir / "prompts", tmp_path / "prompts"))


def test_seed_render_is_byte_identical_to_spec_formula(seed_dir: Path) -> None:
    instructions = (seed_dir / "instructions.md").read_bytes().decode("utf-8")
    intents = json.loads((seed_dir / "intents.json").read_bytes())
    expected = (
        instructions.strip()
        + "\n\nIntents:\n"
        + "\n".join(f"- {intent}: {desc.strip()}" for intent, desc in intents.items())
    )
    rendered = render_prompt(*load_prompt_files(seed_dir))
    assert rendered.encode("utf-8") == expected.encode("utf-8")
    assert len(rendered) == 4624
    assert "\r" not in rendered


def test_seed_passes_validation(seed_dir: Path, recipe_dir: Path) -> None:
    labels = load_labels(recipe_dir)
    assert len(labels) == 151
    assert "oos" in labels
    assert max(map(len, labels)) == 25
    validate_prompt(*load_prompt_files(seed_dir), labels)


def test_render_keeps_file_order_and_strips() -> None:
    rendered = render_prompt("  Route.\n\n", {"b": " second ", "a": "first\n"})
    assert rendered == "Route.\n\nIntents:\n- b: second\n- a: first"


@pytest.mark.parametrize(
    ("instructions", "intents"),
    [
        ("   ", {"a": "x", "b": "y"}),
        ("ok", {"a": "x"}),
        ("ok", {"a": "x", "b": "y", "c": "z"}),
        ("ok", {"a": "x", "b": "  "}),
        ("ok", {"a": "x", "b": 3}),
    ],
)
def test_validation_rejects(instructions: str, intents: dict) -> None:
    with pytest.raises(ValueError):
        validate_prompt(instructions, intents, ("a", "b"))


def test_prompt_id_is_sha256_prefix() -> None:
    assert prompt_id("abc") == "ba7816bf8f01"
