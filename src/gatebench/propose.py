"""Ask a model for one edit at a time, validate it, and store the candidates (SPEC section 8)."""

import hashlib
import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import httpx
import numpy as np
from pydantic import BaseModel, ConfigDict, ValidationError

from gatebench.client import post_chat
from gatebench.config import Backend, Config
from gatebench.prompts import load_prompt_files, render_prompt, save_prompt, validate_prompt

TEMPLATE = Path(__file__).with_name("proposer_prompt.md")
MAX_INSTRUCTIONS_CHARS = 2500
MAX_CHANGED_INTENTS = 8
MAX_DESCRIPTION_CHARS = 300
RETRIES = 3
ATTEMPTS_PER_CANDIDATE = 3  # at most 3C attempts
TEMPERATURE = 1.0
# Fits a full instructions rewrite. Prompt plus reply must stay under --max-model-len.
MAX_TOKENS = 1200
TIMEOUT_SECONDS = 180.0


@dataclass(frozen=True)
class Proposer:
    base_url: str
    model: str
    api_key: str | None  # None: use the study server's key
    external: bool
    structured_output: str


def proposer_from_env(backend: Backend, env: Mapping[str, str] | None = None) -> Proposer:
    env = os.environ if env is None else env
    url, model = env.get("PROPOSER_BASE_URL"), env.get("PROPOSER_MODEL")
    if not url and not model:
        return Proposer(backend.base_url, backend.model, None, False, backend.structured_output)
    if not (url and model):
        raise RuntimeError("set both PROPOSER_BASE_URL and PROPOSER_MODEL, or neither")
    return Proposer(url, model, env.get("PROPOSER_API_KEY"), True, backend.structured_output)


class Edit(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    edit_type: Literal["instructions", "intent_descriptions"]
    instructions: str | None
    intent_descriptions: dict[str, str] | None
    rationale: str


def edit_schema() -> dict[str, Any]:
    """Two variants, so the server can only generate exactly one non-null field."""

    def variant(kind: str, instructions: dict, descriptions: dict) -> dict[str, Any]:
        properties = {
            "edit_type": {"type": "string", "enum": [kind]},
            "instructions": instructions,
            "intent_descriptions": descriptions,
            "rationale": {"type": "string"},
        }
        return {
            "type": "object",
            "properties": properties,
            "required": list(properties),
            "additionalProperties": False,
        }

    null = {"type": "null"}
    mapping = {"type": "object", "additionalProperties": {"type": "string"}}
    return {
        "anyOf": [
            variant("instructions", {"type": "string"}, null),
            variant("intent_descriptions", null, mapping),
        ]
    }


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON keys")
    return result


def apply_edit(
    content: str, instructions: str, intents: dict[str, str], labels: tuple[str, ...]
) -> tuple[Edit, str, dict[str, str]]:
    """Parse a proposer reply and apply it to the seed. Raises ValueError with the reason."""
    try:
        edit = Edit.model_validate(json.loads(content, object_pairs_hook=_no_duplicates))
    except json.JSONDecodeError as exc:
        raise ValueError(f"reply is not JSON: {exc}") from exc
    except ValidationError as exc:
        first = exc.errors()[0]
        field = ".".join(map(str, first["loc"]))
        raise ValueError(f"reply does not match the schema: {field}: {first['msg']}") from exc

    if (edit.instructions is None) == (edit.intent_descriptions is None):
        raise ValueError("exactly one of instructions and intent_descriptions must be non-null")
    if getattr(edit, edit.edit_type) is None:
        raise ValueError(f"edit_type is {edit.edit_type!r} but that field is null")

    new_instructions, new_intents = instructions, dict(intents)
    if edit.instructions is not None:
        if len(edit.instructions) > MAX_INSTRUCTIONS_CHARS:
            raise ValueError(f"instructions exceed {MAX_INSTRUCTIONS_CHARS} characters")
        new_instructions = edit.instructions
    else:
        changes = edit.intent_descriptions
        if not 1 <= len(changes) <= MAX_CHANGED_INTENTS:
            raise ValueError(f"change between 1 and {MAX_CHANGED_INTENTS} intents")
        if unknown := sorted(set(changes) - set(labels)):
            raise ValueError(f"unknown intent ids: {', '.join(unknown[:5])}")
        if long := [k for k, v in changes.items() if len(v) > MAX_DESCRIPTION_CHARS]:
            raise ValueError(f"descriptions over {MAX_DESCRIPTION_CHARS} characters: {long}")
        new_intents.update(changes)

    validate_prompt(new_instructions, new_intents, labels)
    if render_prompt(new_instructions, new_intents) == render_prompt(instructions, intents):
        raise ValueError("the edited prompt is identical to the current one")
    return edit, new_instructions, new_intents


def failures_table(cases: list[tuple[str, str, str | None]]) -> str:
    def cell(text: str) -> str:
        return " ".join(text.split()).replace("|", "\\|")

    lines = ["| text | correct intent | predicted intent |", "|---|---|---|"]
    lines += [f"| {cell(t)} | {e} | {p or '(invalid answer)'} |" for t, e, p in cases]
    return "\n".join(lines)


def build_prompt(instructions: str, intents: dict[str, str], table: str) -> str:
    return (
        TEMPLATE.read_text(encoding="utf-8")
        .replace("{instructions}", instructions.strip())
        .replace("{intents_json}", json.dumps(intents, indent=0, ensure_ascii=False))
        .replace("{failures_table}", table)
    )


def draw_seen_cases(failing_ids: list[str], size: int, j: int) -> list[str]:
    if len(failing_ids) < size:
        raise RuntimeError(
            f"the seed failed only {len(failing_ids)} failure-pool cases; {size} are needed"
        )
    chosen = np.random.default_rng(j).choice(len(failing_ids), size=size, replace=False)
    return [failing_ids[i] for i in chosen]


async def count_tokens(http: httpx.AsyncClient, proposer: Proposer, prompt: str) -> int:
    """Tokens of the prompt as a chat message, by the served model's tokenizer (vLLM /tokenize)."""
    root = proposer.base_url.rstrip("/").removesuffix("/v1")
    payload = {"model": proposer.model, "messages": [{"role": "user", "content": prompt}]}
    headers = {"Authorization": f"Bearer {proposer.api_key}"} if proposer.api_key else None
    try:
        response = await http.post(f"{root}/tokenize", json=payload, headers=headers)
        response.raise_for_status()
        return response.json()["count"]
    except httpx.HTTPError as exc:
        raise RuntimeError(
            f"no token count from {root}/tokenize (vLLM has it, Ollama does not): {exc}"
        ) from exc


async def dry_run(
    http: httpx.AsyncClient,
    config: Config,
    proposer: Proposer,
    results_dir: Path,
    seed_id: str,
    case_lists: list[list[tuple[str, str, str | None]]],
) -> dict[str, Any]:
    """Token count of the largest of the prompts built from these failure lists."""
    instructions, intents = load_prompt_files(results_dir / "prompts" / seed_id)
    tokens = 0
    for cases in case_lists:
        prompt = build_prompt(instructions, intents, failures_table(cases))
        tokens = max(tokens, await count_tokens(http, proposer, prompt))
    result = {
        "model": proposer.model,
        "prompts_counted": len(case_lists),
        "prompt_tokens": tokens,
        "reply_max_tokens": MAX_TOKENS,
        "total": tokens + MAX_TOKENS,
    }
    if not proposer.external:
        result["max_model_len"] = config.backend.max_model_len
    return result


# --- State: one entry per attempt, so a killed run resumes where it stopped ---


def read_state(results_dir: Path) -> list[dict]:
    path = results_dir / "propose.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def _write_state(results_dir: Path, attempts: list[dict]) -> None:
    path = results_dir / "propose.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(attempts, indent=2) + "\n", encoding="utf-8", newline="\n")
    temporary.replace(path)


def accepted(attempts: list[dict]) -> list[dict]:
    return [a for a in attempts if a["outcome"] == "accepted"]


def is_complete(attempts: list[dict], candidates: int) -> bool:
    out_of_attempts = len(attempts) >= ATTEMPTS_PER_CANDIDATE * candidates
    return len(accepted(attempts)) >= candidates or out_of_attempts


async def _ask_once(
    http: httpx.AsyncClient, proposer: Proposer, prompt: str, seed: int, backoff: float
) -> str:
    payload: dict[str, Any] = {
        "model": proposer.model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": TEMPERATURE,
        "top_p": 1.0,
        "max_tokens": MAX_TOKENS,
        "seed": seed,
    }
    if proposer.structured_output == "json_schema":
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "edit", "strict": True, "schema": edit_schema()},
        }
    elif proposer.structured_output == "json_object":
        payload["response_format"] = {"type": "json_object"}
    headers = {"Authorization": f"Bearer {proposer.api_key}"} if proposer.api_key else None
    body, _ = await post_chat(
        http,
        f"{proposer.base_url.rstrip('/')}/chat/completions",
        payload,
        backoff,
        headers=headers,
        timeout=TIMEOUT_SECONDS,
    )
    choices = body.get("choices") or []
    if len(choices) != 1 or choices[0].get("finish_reason") != "stop":
        raise ValueError("the reply was cut off or missing; make it shorter")
    return choices[0]["message"].get("content") or ""


async def propose(
    http: httpx.AsyncClient,
    config: Config,
    proposer: Proposer,
    labels: tuple[str, ...],
    results_dir: Path,
    seed_id: str,
    failures: list[tuple[str, str, str, str | None]],  # (case_id, text, expected, predicted)
    max_requests: int | None = None,
    backoff: float = 1.0,
) -> tuple[list[dict], int]:
    """Attempts until C unique candidates or 3C attempts. Returns (attempts, model calls made)."""
    instructions, intents = load_prompt_files(results_dir / "prompts" / seed_id)
    by_id = {
        case_id: (text, expected, predicted) for case_id, text, expected, predicted in failures
    }
    attempts = read_state(results_dir)
    calls = 0

    while not is_complete(attempts, config.candidates):
        if max_requests is not None and calls >= max_requests:
            break
        j = len(attempts)
        seen = draw_seen_cases(list(by_id), config.seen_per_candidate, j)
        base_prompt = build_prompt(
            instructions, intents, failures_table([by_id[case_id] for case_id in seen])
        )
        errors: list[str] = []
        entry: dict[str, Any] = {"j": j, "outcome": "invalid", "prompt_id": None, "errors": errors}
        for retry in range(RETRIES + 1):
            if max_requests is not None and calls >= max_requests:
                return attempts, calls  # the attempt is redone on the next run
            prompt = base_prompt
            if errors:
                prompt += f"\n\nYour previous reply was rejected: {errors[-1]}"
            seed = int(hashlib.sha256(f"propose:{j}:{retry}".encode()).hexdigest()[:8], 16)
            calls += 1
            try:
                reply = await _ask_once(http, proposer, prompt, seed, backoff)
                edit, new_instructions, new_intents = apply_edit(
                    reply, instructions, intents, labels
                )
            except ValueError as exc:
                errors.append(str(exc))
                continue
            info = {
                "j": j,
                "seen_case_ids": seen,
                "base_url": proposer.base_url,
                "model": proposer.model,
                "external": proposer.external,
                "temperature": TEMPERATURE,
                "request_seed": seed,
                "retries": retry,
                "template_sha256": hashlib.sha256(TEMPLATE.read_bytes()).hexdigest(),
            }
            pid = save_prompt(
                results_dir,
                new_instructions,
                new_intents,
                role="candidate",
                parent=seed_id,
                edit=edit.model_dump(),
                proposer_info=info,
            )
            duplicate = any(a["prompt_id"] == pid for a in accepted(attempts))
            entry.update(outcome="duplicate" if duplicate else "accepted", prompt_id=pid)
            break
        attempts.append(entry)
        _write_state(results_dir, attempts)
    return attempts, calls


@dataclass(frozen=True)
class Candidate:
    prompt_id: str
    seen_case_ids: list[str]


def load_candidates(results_dir: Path) -> list[Candidate]:
    """The accepted candidates in proposal order."""
    candidates = []
    for attempt in accepted(read_state(results_dir)):
        meta_path = results_dir / "prompts" / attempt["prompt_id"] / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        candidates.append(Candidate(attempt["prompt_id"], meta["proposer_info"]["seen_case_ids"]))
    return candidates
