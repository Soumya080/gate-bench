"""Load and validate a profile YAML, and hash it."""

import hashlib
import json
from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt, model_validator

TRAIN_ROWS = 15_100
VALIDATION_ROWS = 3_100
HELDOUT_ROWS = 5_500

Rule = Literal["noise_floor", "paired", "paired_holm", "val_checkpoint"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Sampling(_Strict):
    temperature: float = Field(ge=0)
    top_p: float = Field(gt=0, le=1)
    max_tokens: PositiveInt


class Grids(_Strict):
    n: list[PositiveInt] = Field(min_length=1)
    K: list[PositiveInt] = Field(min_length=1)
    r: list[PositiveInt] = Field(min_length=1)
    seen: list[bool] = Field(min_length=1)
    rules: list[Rule] = Field(min_length=1)


class Replay(_Strict):
    draws: PositiveInt
    alpha: float = Field(gt=0, lt=1)
    k_sd: PositiveFloat
    margin_se: PositiveFloat
    min_gain: float = Field(default=0.0, ge=0)  # section 10; does not affect model calls
    replay_seed: int
    grids: Grids


class Backend(_Strict):
    name: Literal["ollama", "vllm"]
    base_url: str
    model: str
    concurrency: PositiveInt
    structured_output: Literal["json_schema", "json_object", "none"]
    dtype: Literal["float16"] | None = None  # vLLM launch dtype
    max_model_len: PositiveInt | None = None  # vLLM launch --max-model-len

    @model_validator(mode="after")
    def vllm_is_float16(self) -> Self:
        if self.name == "vllm" and self.dtype != "float16":
            raise ValueError("vllm backends must set dtype: float16")
        if self.name == "vllm" and self.max_model_len is None:
            raise ValueError("vllm backends must set max_model_len")
        return self


class Config(_Strict):
    profile: Literal["smoke", "pilot", "full"]
    candidates: PositiveInt
    gate_pool: PositiveInt
    failure_pool: PositiveInt
    heldout: PositiveInt = Field(le=HELDOUT_ROWS)
    validation: PositiveInt = Field(le=VALIDATION_ROWS)
    seen_per_candidate: PositiveInt
    samples: PositiveInt
    seed_validation_runs: PositiveInt
    sampling: Sampling
    replay: Replay
    backend: Backend

    @model_validator(mode="after")
    def fits_pools(self) -> Self:
        if self.gate_pool + self.failure_pool > TRAIN_ROWS:
            raise ValueError(f"gate_pool + failure_pool exceeds the {TRAIN_ROWS} train rows")
        grids = self.replay.grids
        if max(grids.n) > self.gate_pool:
            raise ValueError("grid n exceeds gate_pool")
        if max(grids.K) > self.candidates:
            raise ValueError("grid K exceeds candidates")
        if max(grids.r) > self.samples:
            raise ValueError("grid r exceeds samples")
        if True in grids.seen and min(grids.n) <= self.seen_per_candidate:
            raise ValueError("seen=true needs every grid n above seen_per_candidate")
        return self


def load_config(path: Path) -> Config:
    return Config.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def config_hash(config: Config) -> str:
    """Hash of the study settings. The backend is recorded separately in the manifest.

    min_gain only classifies results afterwards, so setting it late does not orphan them.
    """
    excluded = {"backend": True, "replay": {"min_gain": True}}
    payload = config.model_dump(mode="json", exclude=excluded)
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
