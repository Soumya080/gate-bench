"""Synthetic source with known true effects (SPEC section 17).

Each case has a probability p of being answered correctly by the baseline. p ~ Beta with mean
base_accuracy and std difficulty_spread. An edit with true effect d moves every case by the same
affine map, so the mean moves by exactly d and p stays in [0, 1]:
  d > 0: p + d (1 - p) / (1 - mean)      d < 0: p (1 + d / mean)
With heterogeneity h > 0, a candidate first redraws p for a fraction h of cases (a fresh draw from
the baseline's own distribution), so it helps some cases and hurts others. The redraw adds nothing
to the mean, so the true effect is still d. h = 0 moves every case in the direction of d.
Each run of a case is a fresh draw with probability run_noise, else the case's fixed draw, which
all prompts share. Either way the chance of being correct is p.
"""

from dataclasses import dataclass

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, PositiveInt, model_validator

from gatebench.arena import Split


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class EffectComponent(_Strict):
    weight: float = Field(gt=0)
    mean: float
    sd: float = Field(ge=0)


class Scenario(_Strict):
    name: str
    base_accuracy: float = Field(gt=0, lt=1)
    difficulty_spread: float = Field(ge=0)
    run_noise: float = Field(ge=0, le=1)
    effects: list[EffectComponent] = Field(min_length=1)  # mixture of normals
    candidates_per_round: PositiveInt
    heterogeneity: float = Field(default=0.0, ge=0, le=1)  # fraction of cases redrawn per edit
    overfit_bump: float = Field(ge=-1, le=1)
    seen: bool  # candidates are also gated on the cases their proposer saw
    seen_per_candidate: int = Field(ge=0)
    gate_pool: PositiveInt
    validation: PositiveInt
    samples: PositiveInt
    seed_validation_runs: PositiveInt

    @model_validator(mode="after")
    def spread_fits(self) -> "Scenario":
        if self.difficulty_spread**2 >= self.base_accuracy * (1 - self.base_accuracy):
            raise ValueError("difficulty_spread must be below sqrt(accuracy * (1 - accuracy))")
        return self


@dataclass
class SyntheticRound:
    scenario: Scenario
    key: tuple[int, ...]
    baseline_id: str
    candidate_ids: list[str]
    true_effects: dict[str, float]
    probabilities: dict[str, dict[str, np.ndarray]]  # split -> prompt id -> p per case
    fixed_draws: dict[str, np.ndarray]  # split -> one uniform per case
    streams: dict[str, np.ndarray]  # candidate id -> gate case indices in reveal order

    def stream(self, candidate_id: str, split: Split) -> np.ndarray:
        if split == "validation":
            return np.arange(self.scenario.validation)
        return self.streams[candidate_id]

    def table(self, prompt_id: str, split: Split) -> np.ndarray:
        # Seeded by prompt, so the values do not depend on what a gate asked for first.
        index = 0 if prompt_id == self.baseline_id else 1 + self.candidate_ids.index(prompt_id)
        rng = np.random.default_rng([*self.key, index, split == "validation"])
        p = self.probabilities[split][prompt_id][:, None]
        runs = self.scenario.samples if split == "gate" else self.scenario.seed_validation_runs
        shape = (len(p), runs)
        fresh = rng.random(shape) < self.scenario.run_noise
        draws = np.where(fresh, rng.random(shape), self.fixed_draws[split][:, None])
        return draws < p


class SyntheticRun:
    """One multi-round run. The same cases persist across rounds."""

    def __init__(self, scenario: Scenario, seed: int, run_index: int) -> None:
        self.scenario = scenario
        self.key = (seed, run_index)
        rng = np.random.default_rng([seed, run_index])
        self.start = {
            "gate": self._difficulty(rng, scenario.gate_pool),
            "validation": self._difficulty(rng, scenario.validation),
        }
        self.fixed = {split: rng.random(len(p)) for split, p in self.start.items()}
        # Current baseline p = shift + scale * starting p.
        self.shift, self.scale = 0.0, 1.0
        self.mean = scenario.base_accuracy
        self.round_index = 0
        self.baseline_id = "base"
        self.pending: dict[str, tuple[float, float, float, dict[str, np.ndarray]]] = {}

    def _beta(self) -> tuple[float, float] | None:
        m, sd = self.scenario.base_accuracy, self.scenario.difficulty_spread
        if sd == 0:
            return None
        concentration = m * (1 - m) / sd**2 - 1
        return m * concentration, (1 - m) * concentration

    def _difficulty(self, rng: np.random.Generator, size: int) -> np.ndarray:
        shape = self._beta()
        if shape is None:
            return np.full(size, self.scenario.base_accuracy)
        return rng.beta(*shape, size=size)

    def _failed_cases(self, rng: np.random.Generator, size: int) -> np.ndarray:
        """Starting p of cases drawn in proportion to the current baseline's failure chance."""
        shape = self._beta()
        if shape is None:
            return np.full(size, self.scenario.base_accuracy)
        a, b = shape
        m = self.scenario.base_accuracy
        # 1 - shift - scale*p = (1 - shift - scale) p + (1 - shift)(1 - p): a mix of two Betas.
        high = max(1 - self.shift - self.scale, 0.0) * m
        low = max(1 - self.shift, 0.0) * (1 - m)
        if high + low == 0:  # the baseline never fails
            return rng.beta(a, b, size=size)
        from_high = rng.random(size) < high / (high + low)
        return np.where(from_high, rng.beta(a + 1, b, size=size), rng.beta(a, b + 1, size=size))

    def _move(self, effect: float) -> tuple[float, float]:
        """(shift, scale) of the affine map that adds `effect` to the mean."""
        if effect >= 0:
            step = effect / (1 - self.mean) if effect > 0 else 0.0
            return step, 1 - step
        return 0.0, 1 + effect / self.mean

    def next_round(self) -> SyntheticRound:
        s = self.scenario
        self.round_index += 1
        rng = np.random.default_rng([*self.key, self.round_index])
        ids = [f"r{self.round_index}c{j}" for j in range(s.candidates_per_round)]

        weights = np.array([c.weight for c in s.effects])
        chosen = rng.choice(len(s.effects), size=len(ids), p=weights / weights.sum())
        means = np.array([c.mean for c in s.effects])[chosen]
        sds = np.array([c.sd for c in s.effects])[chosen]
        effects = np.clip(rng.normal(means, sds), -self.mean, 1 - self.mean)

        seen = s.seen_per_candidate if s.seen else 0
        start = np.concatenate([self.start["gate"], self._failed_cases(rng, seen * len(ids))])
        starts = {"gate": start, "validation": self.start["validation"]}
        base = {split: self.shift + self.scale * p for split, p in starts.items()}
        # Its own generator, so h = 0 leaves every other draw untouched.
        redraw_rng = np.random.default_rng([*self.key, self.round_index, 0, 0, 1])
        fixed_gate = np.concatenate([self.fixed["gate"], rng.random(seen * len(ids))])
        pool_order = rng.permutation(s.gate_pool)

        probabilities = {split: {self.baseline_id: p} for split, p in base.items()}
        streams, self.pending = {}, {}
        for j, (cid, effect) in enumerate(zip(ids, effects, strict=True)):
            shift, scale = self._move(float(effect))
            own = np.arange(s.gate_pool + j * seen, s.gate_pool + (j + 1) * seen)
            streams[cid] = np.concatenate([own, pool_order])
            own_starts = starts
            if s.heterogeneity > 0:
                own_starts = {
                    split: np.where(
                        redraw_rng.random(len(p)) < s.heterogeneity,
                        self._difficulty(redraw_rng, len(p)),
                        p,
                    )
                    for split, p in starts.items()
                }
            for split, p in own_starts.items():
                before_edit = self.shift + self.scale * p
                probabilities[split][cid] = np.clip(shift + scale * before_edit, 0, 1)
            # The bump exists only on this candidate's own seen cases.
            gate_p = probabilities["gate"][cid]
            gate_p[own] = np.clip(gate_p[own] + s.overfit_bump, 0, 1)
            # What persists if accepted: the gate pool and validation cases, not seen cases.
            kept = {
                "gate": own_starts["gate"][: s.gate_pool],
                "validation": own_starts["validation"],
            }
            self.pending[cid] = (shift, scale, float(effect), kept)

        return SyntheticRound(
            scenario=s,
            key=(*self.key, self.round_index),
            baseline_id=self.baseline_id,
            candidate_ids=ids,
            true_effects={cid: self.pending[cid][2] for cid in ids},
            probabilities=probabilities,
            fixed_draws={"gate": fixed_gate, "validation": self.fixed["validation"]},
            streams=streams,
        )

    def advance(self, accepted: str | None) -> None:
        if accepted is None:
            return
        shift, scale, effect, self.start = self.pending[accepted]
        self.shift, self.scale = shift + scale * self.shift, scale * self.scale
        self.mean += effect
        self.baseline_id = accepted


@dataclass(frozen=True)
class SyntheticSource:
    scenario: Scenario
    seed: int

    def start_run(self, run_index: int) -> SyntheticRun:
        return SyntheticRun(self.scenario, self.seed, run_index)
