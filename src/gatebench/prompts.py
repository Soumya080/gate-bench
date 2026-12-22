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


def save_prompt(
    results_dir: Path,
    instructions: str,
    intents: dict[str, str],
    role: str,
    parent: str | None = None,
    edit: dict | None = None,
    proposer_info: dict | None = None,
) -> str:
    """Store a prompt under results/prompts/<prompt_id>/. An existing entry is kept."""
    pid = prompt_id(render_prompt(instructions, intents))
    folder = results_dir / "prompts" / pid
    if (folder / "meta.json").exists():
        return pid
    folder.mkdir(parents=True, exist_ok=True)
    meta = {"role": role, "parent": parent, "edit": edit, "proposer_info": proposer_info}
    files = {
        "instructions.md": instructions,
        "intents.json": json.dumps(intents, indent=2, ensure_ascii=False) + "\n",
        # Written last: its presence marks the entry as complete.
        "meta.json": json.dumps(meta, indent=2, ensure_ascii=False) + "\n",
    }
    for name, text in files.items():
        (folder / name).write_text(text, encoding="utf-8", newline="\n")
    return pid


def load_prompt(results_dir: Path, pid: str) -> str:
    """The rendered system prompt of a stored entry, checked against its id."""
    system = render_prompt(*load_prompt_files(results_dir / "prompts" / pid))
    if prompt_id(system) != pid:
        raise ValueError(f"stored prompt {pid} renders to a different id")
    return system


def list_prompts(results_dir: Path) -> list[tuple[str, str, int]]:
    """(prompt_id, role, rendered character count), seed first."""
    entries = []
    for meta_path in (results_dir / "prompts").glob("*/meta.json"):
        pid = meta_path.parent.name
        role = json.loads(meta_path.read_text(encoding="utf-8"))["role"]
        entries.append((pid, role, len(load_prompt(results_dir, pid))))
    return sorted(entries, key=lambda entry: (entry[1] != "seed", entry[0]))
