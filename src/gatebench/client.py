"""One chat call per item: seeds, retries and parsing (SPEC sections 1, 4 and 7)."""

import asyncio
import hashlib
import json
import os
import subprocess
import time
from collections import Counter
from dataclasses import dataclass
from typing import Any

import httpx

from gatebench.config import Backend, Sampling

TIMEOUT_SECONDS = 60.0
RETRIES = 3


class TransportError(Exception):
    """Timeout, connection error or 5xx after all retries. Never scored."""


class RequestRejected(Exception):
    """The server refused the request (4xx). Retrying cannot help, so the run stops."""


@dataclass(frozen=True)
class Answer:
    predicted: str | None
    invalid_reason: str | None
    latency_ms: float
    input_tokens: int | None
    output_tokens: int | None


def make_http() -> httpx.AsyncClient:
    key = os.environ.get("OPENAI_API_KEY", "local")
    return httpx.AsyncClient(timeout=TIMEOUT_SECONDS, headers={"Authorization": f"Bearer {key}"})


def request_seed(prompt_id: str, case_id: str, sample_idx: int) -> int:
    digest = hashlib.sha256(f"{prompt_id}:{case_id}:{sample_idx}".encode()).hexdigest()
    return int(digest[:8], 16)


def response_format(structured_output: str, labels: tuple[str, ...]) -> dict[str, Any] | None:
    if structured_output == "none":
        return None
    if structured_output == "json_object":
        return {"type": "json_object"}
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "route",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {"intent": {"type": "string", "enum": list(labels)}},
                "required": ["intent"],
                "additionalProperties": False,
            },
        },
    }


class _DuplicateKeys(ValueError):
    pass


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise _DuplicateKeys
    return result


def parse_response(body: dict, labels: tuple[str, ...]) -> tuple[str | None, str | None]:
    """(predicted, invalid_reason). Exactly one of the two is None."""
    choices = body.get("choices") or []
    if len(choices) != 1:
        return None, "not_one_choice"
    message = choices[0].get("message") or {}
    if message.get("refusal"):
        return None, "refusal"
    if choices[0].get("finish_reason") != "stop":
        return None, "finish_reason"
    try:
        answer = json.loads(message.get("content") or "", object_pairs_hook=_unique_object)
    except _DuplicateKeys:
        return None, "duplicate_keys"
    except json.JSONDecodeError:
        return None, "bad_json"
    if not isinstance(answer, dict) or answer.keys() != {"intent"}:
        return None, "wrong_keys"
    intent = answer["intent"]
    if not isinstance(intent, str) or intent not in labels:
        return None, "unknown_label"
    return intent, None


async def ask(
    http: httpx.AsyncClient,
    backend: Backend,
    sampling: Sampling,
    labels: tuple[str, ...],
    system: str,
    text: str,
    seed: int,
    backoff: float = 1.0,
) -> Answer:
    payload: dict[str, Any] = {
        "model": backend.model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": text}],
        "temperature": sampling.temperature,
        "top_p": sampling.top_p,
        "max_tokens": sampling.max_tokens,
        "seed": seed,
    }
    if (fmt := response_format(backend.structured_output, labels)) is not None:
        payload["response_format"] = fmt
    url = f"{backend.base_url.rstrip('/')}/chat/completions"
    body, latency_ms = await post_chat(http, url, payload, backoff)
    predicted, invalid_reason = parse_response(body, labels)
    usage = body.get("usage") or {}
    return Answer(
        predicted,
        invalid_reason,
        latency_ms,
        usage.get("prompt_tokens"),
        usage.get("completion_tokens"),
    )


async def post_chat(
    http: httpx.AsyncClient,
    url: str,
    payload: dict[str, Any],
    backoff: float = 1.0,
    headers: dict[str, str] | None = None,
    timeout: float = TIMEOUT_SECONDS,
) -> tuple[dict, float]:
    """(body, latency_ms). Retries transport errors and 5xx; a 4xx raises RequestRejected."""
    for attempt in range(RETRIES + 1):
        started = time.perf_counter()
        try:
            response = await http.post(url, json=payload, headers=headers, timeout=timeout)
            if response.status_code >= 500:
                failure = f"HTTP {response.status_code}"
            elif response.status_code >= 400:
                raise RequestRejected(f"HTTP {response.status_code}: {response.text[:500]}")
            else:
                body = response.json()
                return body, round(1000 * (time.perf_counter() - started), 1)
        except (httpx.TransportError, json.JSONDecodeError) as exc:
            failure = type(exc).__name__
        if attempt < RETRIES:
            await asyncio.sleep(backoff * 2**attempt)
    raise TransportError(failure)


def detect_gpu() -> str:
    """The GPU of this machine, which must be the one serving. GB_GPU overrides."""
    if name := os.environ.get("GB_GPU"):
        return name
    try:
        done = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            check=True,
            capture_output=True,
            encoding="utf-8",
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    names = Counter(line.strip() for line in done.stdout.splitlines() if line.strip())
    return ", ".join(f"{count}x {name}" for name, count in names.items()) or "unknown"


async def probe_server(http: httpx.AsyncClient, backend: Backend) -> dict[str, Any]:
    """What is actually being served, in the manifest's field names."""
    base = backend.base_url.rstrip("/")
    try:
        models = await http.get(f"{base}/models")
        models.raise_for_status()
        cards = {model["id"]: model for model in models.json()["data"]}
        version = None
        if backend.name == "vllm":
            reply = await http.get(f"{base.removesuffix('/v1')}/version")
            reply.raise_for_status()
            version = reply.json()["version"]
    except httpx.HTTPError as exc:
        raise RuntimeError(f"cannot reach the {backend.name} server at {base}: {exc}") from exc
    if backend.model not in cards:
        raise RuntimeError(f"{base} serves {list(cards)}, not {backend.model}")
    # vLLM reports the length it was launched with.
    served_len = cards[backend.model].get("max_model_len")
    if backend.name == "vllm" and served_len not in (None, backend.max_model_len):
        raise RuntimeError(
            f"vLLM runs with --max-model-len {served_len}, the config says {backend.max_model_len}"
        )
    return {
        "model": backend.model,
        "backend": backend.name,
        "vllm_version": version,
        "structured_output": backend.structured_output,
        "dtype": backend.dtype,
        "max_model_len": backend.max_model_len,
    }
