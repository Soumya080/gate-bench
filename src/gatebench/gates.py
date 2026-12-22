"""The four acceptance rules of SPEC section 11, as pure functions and as arena gates.

Outcomes are boolean arrays of shape (cases, runs).
"""

import math

import numpy as np
from scipy import stats

from gatebench.arena import Outcomes, Request


def gain(candidate: np.ndarray, baseline: np.ndarray) -> float:
    """acc_c - acc_s. Computed from counts, so equal accuracies give exactly zero."""
    return int(candidate.sum() - baseline.sum()) / candidate.size


def case_differences(candidate: np.ndarray, baseline: np.ndarray) -> np.ndarray:
    return (candidate.sum(axis=1, dtype=int) - baseline.sum(axis=1, dtype=int)) / candidate.shape[1]


def paired_p_value(differences: np.ndarray) -> float:
    """One-sided paired t-test for mean > 0. With no variance: 0 if the mean is positive, else 1."""
    mean = float(differences.mean())
    if np.ptp(differences) == 0:
        return 0.0 if mean > 0 else 1.0
    standard_error = differences.std(ddof=1) / math.sqrt(len(differences))
    return float(stats.t.sf(mean / standard_error, len(differences) - 1))


def seed_sd(baseline_runs: np.ndarray) -> float:
    """std (ddof=1) over runs of the baseline's accuracy on the gate set."""
    correct = baseline_runs.sum(axis=0, dtype=int)
    if np.ptp(correct) == 0:
        return 0.0
    return float(np.std(correct / len(baseline_runs), ddof=1))


def passes_noise_floor(g: float, sd: float, k_sd: float) -> bool:
    return g > (k_sd * sd if sd > 0 else 0.0)


def holm(p_values: list[float], alpha: float) -> list[bool]:
    """Holm step-down at family-wise alpha. True where the hypothesis is rejected."""
    rejected = [False] * len(p_values)
    for rank, index in enumerate(np.argsort(p_values, kind="stable")):
        if p_values[index] > alpha / (len(p_values) - rank):
            break
        rejected[index] = True
    return rejected


def select(passing: list[str], gains: dict[str, float], rng: np.random.Generator) -> str | None:
    """The passing candidate with the highest gain, ties broken at random."""
    if not passing:
        return None
    best = max(gains[c] for c in passing)
    tied = [c for c in passing if gains[c] == best]
    return tied[int(rng.integers(len(tied)))]


class FixedGate:
    """One fixed-sample rule: n cases and r runs for every candidate."""

    def __init__(
        self,
        rule: str,
        n: int,
        r: int,
        samples: int,
        validation: int,
        alpha: float = 0.05,
        k_sd: float = 2.0,
        seed: int = 0,
    ) -> None:
        if rule not in ("noise_floor", "paired", "paired_holm", "val_checkpoint"):
            raise ValueError(f"unknown rule {rule!r}")
        self.rule, self.n, self.r = rule, n, r
        self.validation = validation
        self.alpha, self.k_sd = alpha, k_sd
        # noise_floor and val_checkpoint need every baseline run for sd_seed.
        self.baseline_reps = samples if rule in ("noise_floor", "val_checkpoint") else r
        self.rng = np.random.default_rng(seed)

    def start_round(self, candidate_ids: list[str], baseline_id: str) -> None:
        self.candidates = list(candidate_ids)
        self.queue = [Request(c, self.n, self.r, self.baseline_reps) for c in self.candidates]
        self.gains: dict[str, float] = {}
        self.p_values: dict[str, float] = {}
        self.above_floor: list[str] = []
        self.validation_ok: list[str] = []

    def next_request(self) -> Request | None:
        return self.queue.pop(0) if self.queue else None

    def observe(self, request: Request, outcomes: Outcomes) -> None:
        cid = request.candidate_id
        if request.split == "validation":
            if gain(outcomes.candidate, outcomes.baseline) >= 0:
                self.validation_ok.append(cid)
            return
        self.gains[cid] = gain(outcomes.candidate, outcomes.baseline)
        if self.rule in ("paired", "paired_holm"):
            differences = case_differences(outcomes.candidate, outcomes.baseline)
            self.p_values[cid] = paired_p_value(differences)
        elif passes_noise_floor(self.gains[cid], seed_sd(outcomes.baseline_runs), self.k_sd):
            self.above_floor.append(cid)
            if self.rule == "val_checkpoint":
                self.queue.append(Request(cid, self.validation, split="validation"))

    def decision(self) -> str | None:
        if self.rule == "paired":
            passing = [c for c in self.candidates if self.p_values[c] < self.alpha]
        elif self.rule == "paired_holm":
            rejected = holm([self.p_values[c] for c in self.candidates], self.alpha)
            passing = [c for c, ok in zip(self.candidates, rejected, strict=True) if ok]
        elif self.rule == "noise_floor":
            passing = self.above_floor
        else:
            passing = self.validation_ok
        return select(passing, self.gains, self.rng)
