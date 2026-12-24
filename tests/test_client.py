import asyncio
import hashlib
import json

import httpx
import pytest

from gatebench.client import (
    RequestRejected,
    TransportError,
    ask,
    parse_response,
    probe_server,
    request_seed,
    response_format,
)
from gatebench.config import Backend, Sampling

LABELS = ("balance", "oos")
BACKEND = Backend(
    name="vllm",
    base_url="http://x/v1",
    model="m",
    concurrency=2,
    structured_output="json_schema",
    dtype="float16",
    max_model_len=8192,
)
SAMPLING = Sampling(temperature=0.8, top_p=1.0, max_tokens=48)


def body(content: str | None = '{"intent": "oos"}', finish: str = "stop", **message) -> dict:
    return {"choices": [{"finish_reason": finish, "message": {"content": content, **message}}]}


def test_valid_answer() -> None:
    assert parse_response(body(), LABELS) == ("oos", None)


@pytest.mark.parametrize(
    ("reply", "reason"),
    [
        (body(finish="length"), "finish_reason"),
        ({"choices": []}, "not_one_choice"),
        ({"choices": body()["choices"] * 2}, "not_one_choice"),
        (body(refusal="no"), "refusal"),
        (body("oos"), "bad_json"),
        (body(None), "bad_json"),
        (body('{"intent": "oos", "intent": "oos"}'), "duplicate_keys"),
        (body('{"intent": "oos", "why": "x"}'), "wrong_keys"),
        (body('["oos"]'), "wrong_keys"),
        (body('{"intent": "nope"}'), "unknown_label"),
        (body('{"intent": 1}'), "unknown_label"),
    ],
)
def test_invalid_answers(reply: dict, reason: str) -> None:
    assert parse_response(reply, LABELS) == (None, reason)


def test_request_seed_formula() -> None:
    expected = int(hashlib.sha256(b"p:c:2").hexdigest()[:8], 16)
    assert request_seed("p", "c", 2) == expected


def test_response_format_matches_spec() -> None:
    assert response_format("json_schema", LABELS) == {
        "type": "json_schema",
        "json_schema": {
            "name": "route",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {"intent": {"type": "string", "enum": ["balance", "oos"]}},
                "required": ["intent"],
                "additionalProperties": False,
            },
        },
    }


def call(handler) -> tuple:
    requests: list[httpx.Request] = []

    def record(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return handler(len(requests))

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(record)) as http:
            return await ask(http, BACKEND, SAMPLING, LABELS, "sys", "hi", 7, backoff=0)

    try:
        return asyncio.run(go()), requests
    except Exception as exc:
        return exc, requests


def test_request_carries_sampling_and_seed() -> None:
    answer, requests = call(lambda n: httpx.Response(200, json=body()))
    sent = json.loads(requests[0].content)
    assert answer.predicted == "oos"
    assert {k: sent[k] for k in ("temperature", "top_p", "max_tokens", "seed")} == {
        "temperature": 0.8,
        "top_p": 1.0,
        "max_tokens": 48,
        "seed": 7,
    }
    assert sent["response_format"]["type"] == "json_schema"


def test_retries_server_errors_then_succeeds() -> None:
    answer, requests = call(
        lambda n: httpx.Response(503) if n < 3 else httpx.Response(200, json=body())
    )
    assert answer.predicted == "oos"
    assert len(requests) == 3


def test_gives_up_after_three_retries_on_timeouts() -> None:
    def handler(n: int) -> httpx.Response:
        raise httpx.ReadTimeout("slow")

    error, requests = call(handler)
    assert isinstance(error, TransportError)
    assert len(requests) == 4


def test_client_errors_are_not_retried() -> None:
    error, requests = call(lambda n: httpx.Response(400, text="bad schema"))
    assert isinstance(error, RequestRejected)
    assert len(requests) == 1


def test_probe_reads_model_and_vllm_version() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/version":
            return httpx.Response(200, json={"version": "9.9"})
        return httpx.Response(200, json={"data": [{"id": "m"}]})

    async def go(backend: Backend) -> dict:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            return await probe_server(http, backend)

    assert asyncio.run(go(BACKEND))["vllm_version"] == "9.9"
    with pytest.raises(RuntimeError, match="not other"):
        asyncio.run(go(BACKEND.model_copy(update={"model": "other"})))


def test_probe_refuses_a_different_max_model_len() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/version":
            return httpx.Response(200, json={"version": "9.9"})
        return httpx.Response(200, json={"data": [{"id": "m", "max_model_len": 4096}]})

    async def go() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            await probe_server(http, BACKEND)

    with pytest.raises(RuntimeError, match="max-model-len 4096"):
        asyncio.run(go())
