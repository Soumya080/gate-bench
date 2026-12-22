"""The gate arena (SPEC section 17): gates ask for paired outcomes, the arena counts them.

A source supplies rounds. A gate never sees true effects.
"""

from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np

Split = Literal["gate", "validation"]


@dataclass(frozen=True)
class Request:
    """Reveal the next n_cases of this candidate's case stream, paired with the baseline."""

    candidate_id: str
    n_cases: int
    reps: int = 1
    baseline_reps: int | None = None  # None: same as reps
    split: Split = "gate"


@dataclass(frozen=True)
class Outcomes:
    """Boolean arrays of shape (cases, runs)."""

    candidate: np.ndarray  # reps runs
    baseline: np.ndarray  # reps runs on the same cases
    baseline_runs: np.ndarray  # baseline_reps runs in their original order, including those above


class Gate(Protocol):
    def start_round(self, candidate_ids: list[str], baseline_id: str) -> None: ...
    def next_request(self) -> Request | None:
        """None means STOP."""
        ...

    def observe(self, request: Request, outcomes: Outcomes) -> None: ...
    def decision(self) -> str | None:
        """The accepted candidate id, or None."""
        ...


class Round(Protocol):
    candidate_ids: list[str]
    baseline_id: str
    true_effects: dict[str, float]  # relative to this round's baseline

    def stream(self, candidate_id: str, split: Split) -> np.ndarray:
        """Case indices in the order they are revealed to this candidate."""
        ...

    def table(self, prompt_id: str, split: Split) -> np.ndarray:
        """All outcomes of one prompt, shape (cases, runs), indexed by case index."""
        ...


class Run(Protocol):
    def next_round(self) -> Round: ...
    def advance(self, accepted: str | None) -> None:
        """An accepted candidate becomes the next baseline."""
        ...


class Source(Protocol):
    def start_run(self, run_index: int) -> Run: ...


class Revealer:
    """Serves one round's requests and records which outcomes were revealed."""

    def __init__(self, data: Round, rng: np.random.Generator) -> None:
        self.data = data
        self.rng = rng
        self.tables: dict[tuple[str, Split], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self.cursor: dict[tuple[str, Split], int] = {}

    def _table(self, prompt_id: str, split: Split) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(outcomes, random run order, revealed mask) for one prompt."""
        if (prompt_id, split) not in self.tables:
            values = self.data.table(prompt_id, split)
            cases, runs = values.shape
            # Gate: r of the S runs are picked per case. Validation: one pick for all cases.
            draws = self.rng.random((cases if split == "gate" else 1, runs))
            order = np.broadcast_to(np.argsort(draws, axis=1), values.shape)
            self.tables[prompt_id, split] = (values, order, np.zeros(values.shape, dtype=bool))
        return self.tables[prompt_id, split]

    def _reveal(self, prompt_id: str, split: Split, cases: np.ndarray, runs: int) -> np.ndarray:
        values, order, revealed = self._table(prompt_id, split)
        if not 1 <= runs <= values.shape[1]:
            raise ValueError(f"{runs} runs requested, {values.shape[1]} exist")
        columns = order[cases, :runs]
        revealed[cases[:, None], columns] = True
        return columns

    def serve(self, request: Request) -> Outcomes:
        split, cid = request.split, request.candidate_id
        start = self.cursor.get((cid, split), 0)
        stream = self.data.stream(cid, split)
        cases = stream[start : start + request.n_cases]
        if request.n_cases < 1 or len(cases) != request.n_cases:
            raise ValueError(
                f"{cid}: {request.n_cases} cases requested, {len(stream) - start} left"
            )
        self.cursor[cid, split] = start + request.n_cases

        baseline_reps = request.baseline_reps or request.reps
        if baseline_reps < request.reps:
            raise ValueError("baseline_reps cannot be below reps")
        baseline_id = self.data.baseline_id
        own = self._reveal(cid, split, cases, request.reps)
        base = self._reveal(baseline_id, split, cases, baseline_reps)
        base_values = self._table(baseline_id, split)[0]
        rows = cases[:, None]
        return Outcomes(
            candidate=self._table(cid, split)[0][rows, own],
            baseline=base_values[rows, base[:, : request.reps]],
            baseline_runs=base_values[rows, np.sort(base, axis=1)],
        )

    @property
    def cost(self) -> int:
        """Distinct (prompt, split, case, run) outcomes revealed."""
        return sum(int(revealed.sum()) for _, _, revealed in self.tables.values())


def play_round(gate: Gate, data: Round, rng: np.random.Generator) -> tuple[str | None, int]:
    revealer = Revealer(data, rng)
    gate.start_round(list(data.candidate_ids), data.baseline_id)
    while (request := gate.next_request()) is not None:
        gate.observe(request, revealer.serve(request))
    accepted = gate.decision()
    if accepted is not None and accepted not in data.candidate_ids:
        raise ValueError(f"gate accepted an unknown candidate {accepted!r}")
    return accepted, revealer.cost


@dataclass(frozen=True)
class Totals:
    """Per-run counts, one entry per run."""

    rounds: np.ndarray
    accepts: np.ndarray
    false_accepts: np.ndarray
    harmful_accepts: np.ndarray
    improvable: np.ndarray  # rounds with an improving candidate
    misses: np.ndarray
    cost: np.ndarray
    gain: np.ndarray  # sum of the true effects of accepted edits


def play(gate: Gate, source: Source, runs: int, rounds: int, threshold: float, seed: int) -> Totals:
    """`runs` independent runs of `rounds` rounds. An edit improves if its effect > threshold."""
    totals = {name: np.zeros(runs) for name in Totals.__dataclass_fields__}
    for run_index in range(runs):
        run = source.start_run(run_index)
        for round_index in range(rounds):
            data = run.next_round()
            rng = np.random.default_rng([seed, run_index, round_index])
            accepted, cost = play_round(gate, data, rng)
            improvable = any(e > threshold for e in data.true_effects.values())
            totals["rounds"][run_index] += 1
            totals["cost"][run_index] += cost
            totals["improvable"][run_index] += improvable
            if accepted is None:
                totals["misses"][run_index] += improvable
            else:
                effect = data.true_effects[accepted]
                totals["accepts"][run_index] += 1
                totals["false_accepts"][run_index] += effect <= threshold
                totals["harmful_accepts"][run_index] += effect < -threshold
                totals["gain"][run_index] += effect
            run.advance(accepted)
    return Totals(**totals)


def _ratio(numerator: np.ndarray, denominator: np.ndarray) -> tuple[float, float]:
    """sum/sum and its Monte Carlo SE with runs as the independent unit."""
    total = denominator.sum()
    if total == 0:
        return float("nan"), float("nan")
    value = numerator.sum() / total
    if len(numerator) < 2:
        return float(value), float("nan")
    residual = numerator - value * denominator
    se = residual.std(ddof=1) / (denominator.mean() * np.sqrt(len(numerator)))
    return float(value), float(se)


def summarize(totals: Totals) -> dict[str, float]:
    one = np.ones_like(totals.rounds)
    metrics = {
        "false_accept_rate_per_round": (totals.false_accepts, totals.rounds),
        "false_accept_rate_per_run": (totals.false_accepts > 0, one),
        "harmful_accept_rate_per_round": (totals.harmful_accepts, totals.rounds),
        "accept_rate_per_round": (totals.accepts, totals.rounds),
        "miss_rate": (totals.misses, totals.improvable),
        "mean_cost_per_round": (totals.cost, totals.rounds),
        "mean_cost_per_run": (totals.cost, one),
        "cumulative_true_gain": (totals.gain, one),
    }
    result: dict[str, float] = {}
    for name, (numerator, denominator) in metrics.items():
        result[name], result[f"{name}_se"] = _ratio(numerator.astype(float), denominator)
    return result
