"""Render, validate and identify router system prompts (SPEC sections 1 and 6)."""

import hashlib
import json
from pathlib import Path


def load_labels(recipe_dir: Path) -> tuple[str, ...]:
    path = recipe_dir / "src" / "clinc150_router" / "labels.json"
    return tuple(json.loads(path.read_text(encoding="utf-8")))


def load_prompt_files(prompts_dir: Path) -> tuple[str, dict[str, str]]:
    """Read instructions.md and intents.json. The intents keep their file order."""
    instructions = (prompts_dir / "instructions.md").read_text(encoding="utf-8")
    intents = json.loads((prompts_dir / "intents.json").read_text(encoding="utf-8"))
    return instructions, intents


def validate_prompt(instructions: str, intents: dict[str, str], labels: tuple[str, ...]) -> None:
    if not instructions.strip():
        raise ValueError("instructions are empty")
    if not isinstance(intents, dict) or set(intents) != set(labels):
        raise ValueError("intent ids must be exactly the label set")
    if not all(isinstance(value, str) and value.strip() for value in intents.values()):
        raise ValueError("every intent description must be a non-empty string")


def render_prompt(instructions: str, intents: dict[str, str]) -> str:
    listing = "\n".join(f"- {intent}: {desc.strip()}" for intent, desc in intents.items())
    return instructions.strip() + "\n\nIntents:\n" + listing


def prompt_id(system_prompt: str) -> str:
    return hashlib.sha256(system_prompt.encode("utf-8")).hexdigest()[:12]
