import pytest
from conftest import ROOT
from pydantic import ValidationError

from gatebench.config import Config, config_hash, load_config


def profile(name: str) -> Config:
    return load_config(ROOT / "configs" / f"{name}.yaml")


def requests_by_stage(c: Config) -> list[int]:
    prompts = c.candidates + 1
    seen_cases = c.candidates * c.seen_per_candidate
    return [
        c.validation * c.seed_validation_runs,  # seed noise floor
        c.failure_pool,  # seed on the failure pool
        prompts * c.gate_pool * c.samples,
        prompts * c.heldout * c.samples,
        2 * seen_cases * c.samples,  # upper bound: seen cases never overlap
        c.candidates * c.validation,
    ]


@pytest.mark.parametrize(
    ("name", "total"), [("smoke", 930), ("pilot", 116_200), ("full", 1_766_200)]
)
def test_profiles_match_spec_request_totals(name: str, total: int) -> None:
    assert sum(requests_by_stage(profile(name))) == total


def test_full_stage_counts() -> None:
    assert requests_by_stage(profile("full")) == [15_500, 2_000, 549_000, 1_006_500, 7_200, 186_000]


def test_hash_ignores_backend_but_not_study_settings() -> None:
    config = profile("pilot")
    other_backend = config.backend.model_copy(update={"concurrency": 1})
    assert config_hash(config.model_copy(update={"backend": other_backend})) == config_hash(config)
    assert config_hash(config.model_copy(update={"samples": 4})) != config_hash(config)


@pytest.mark.parametrize(
    "change",
    [
        {"gate_pool": 10},
        {"candidates": 1},
        {"samples": 1},
        {"failure_pool": 15_100},
        {"seen_per_candidate": 30},
    ],
)
def test_rejects_settings_that_do_not_fit(change: dict) -> None:
    with pytest.raises(ValidationError):
        Config.model_validate({**profile("smoke").model_dump(), **change})


def test_rejects_unknown_keys() -> None:
    with pytest.raises(ValidationError):
        Config.model_validate({**profile("smoke").model_dump(), "typo": 1})


def test_setting_min_gain_later_keeps_the_hash() -> None:
    config = profile("pilot")
    replay = config.replay.model_copy(update={"min_gain": 0.01})
    assert config_hash(config.model_copy(update={"replay": replay})) == config_hash(config)


def test_vllm_must_be_float16() -> None:
    backend = profile("pilot").backend.model_dump()
    with pytest.raises(ValidationError, match="float16"):
        type(profile("pilot").backend).model_validate({**backend, "dtype": None})
