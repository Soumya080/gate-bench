"""Load an arena YAML, play every gate on every scenario, and write one CSV."""

from pathlib import Path
from typing import Self

import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt, model_validator

from gatebench.arena import play, summarize
from gatebench.config import Rule
from gatebench.gates import FixedGate
from gatebench.synthetic import Scenario, SyntheticSource


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class GateSpec(_Strict):
    rule: Rule
    n: PositiveInt
    r: PositiveInt
    alpha: float = Field(default=0.05, gt=0, lt=1)
    k_sd: PositiveFloat = 2.0


class ArenaConfig(_Strict):
    seed: int
    runs: PositiveInt
    rounds: PositiveInt
    min_gain: float = Field(default=0.0, ge=0)
    gates: list[GateSpec] = Field(min_length=1)
    scenarios: list[Scenario] = Field(min_length=1)

    @model_validator(mode="after")
    def gates_fit_scenarios(self) -> Self:
        if len({s.name for s in self.scenarios}) != len(self.scenarios):
            raise ValueError("scenario names must be unique")
        for s in self.scenarios:
            seen = s.seen_per_candidate if s.seen else 0
            for g in self.gates:
                where = f"{g.rule} n={g.n} r={g.r} on {s.name}"
                if g.r > s.samples:
                    raise ValueError(f"{where}: r exceeds samples")
                if g.n > s.gate_pool + seen:
                    raise ValueError(f"{where}: n exceeds the available cases")
                if s.seen and g.n <= seen:
                    raise ValueError(f"{where}: n must exceed seen_per_candidate")
                if g.rule in ("noise_floor", "val_checkpoint") and s.samples < 2:
                    raise ValueError(f"{where}: needs at least 2 samples")
        return self


def load_arena_config(path: Path) -> ArenaConfig:
    return ArenaConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def run_arena(config: ArenaConfig) -> pd.DataFrame:
    table = []
    for scenario in config.scenarios:
        source = SyntheticSource(scenario, config.seed)
        for spec in config.gates:
            gate = FixedGate(
                spec.rule,
                spec.n,
                spec.r,
                samples=scenario.samples,
                validation=scenario.validation,
                alpha=spec.alpha,
                k_sd=spec.k_sd,
                seed=config.seed,
            )
            totals = play(
                gate,
                source,
                config.runs,
                config.rounds,
                config.min_gain,
                config.seed,
            )
            table.append(
                {
                    "scenario": scenario.name,
                    **spec.model_dump(),
                    "runs": config.runs,
                    "rounds": config.rounds,
                    "min_gain": config.min_gain,
                    **summarize(totals),
                }
            )
    return pd.DataFrame(table)
