import numpy as np
import pytest
from conftest import ROOT
from scipy import stats

from gatebench.arena import Request, Revealer, play, play_round, summarize
from gatebench.gates import FixedGate, holm, paired_p_value
from gatebench.scenarios import ArenaConfig, load_arena_config, run_arena
from gatebench.synthetic import Scenario, SyntheticSource

ALPHA = 0.05


def scenario(**changes) -> Scenario:
    base = {
        "name": "null",
        "base_accuracy": 0.7,
        "difficulty_spread": 0.2,
        "run_noise": 1.0,
        "effects": [{"weight": 1, "mean": 0.0, "sd": 0.0}],  # every candidate = baseline
        "candidates_per_round": 1,
        "overfit_bump": 0.0,
        "seen": False,
        "seen_per_candidate": 0,
        "gate_pool": 300,
        "validation": 1000,
        "samples": 3,
        "seed_validation_runs": 5,
    }
    return Scenario.model_validate({**base, **changes})


def gate(rule: str, s: Scenario, n: int = 300, r: int = 3) -> FixedGate:
    return FixedGate(rule, n, r, samples=s.samples, validation=s.validation, alpha=ALPHA)


def false_accept_rate(rule: str, runs: int = 4000, **changes) -> tuple[float, float]:
    s = scenario(**changes)
    totals = play(gate(rule, s), SyntheticSource(s, 1), runs, 1, 0.0, 1)
    result = summarize(totals)
    return result["false_accept_rate_per_round"], result["false_accept_rate_per_round_se"]


def close_to(rate: float, theory: float, runs: int = 4000) -> bool:
    return abs(rate - theory) < 4 * np.sqrt(theory * (1 - theory) / runs)


# --- False-accept rates against theory when every candidate equals the baseline ---


@pytest.mark.slow
def test_paired_single_candidate_accepts_at_alpha() -> None:
    assert close_to(false_accept_rate("paired")[0], ALPHA)


@pytest.mark.slow
def test_paired_many_candidates_is_between_alpha_and_the_independent_bound() -> None:
    rate, se = false_accept_rate("paired", runs=2000, candidates_per_round=10)
    assert ALPHA + 3 * se < rate < 1 - (1 - ALPHA) ** 10 - 3 * se


@pytest.mark.slow
@pytest.mark.parametrize("k", [1, 5, 20])
def test_holm_stays_at_or_below_alpha(k: int) -> None:
    rate, _ = false_accept_rate("paired_holm", runs=2000, candidates_per_round=k)
    assert rate <= ALPHA + 3 * np.sqrt(ALPHA * (1 - ALPHA) / 2000)


def noise_floor_theory() -> float:
    """With r = S, independent runs and K=1: g / sd_seed is sqrt(2/r) times a t with S-1 df."""
    return float(stats.t.sf(2.0 * np.sqrt(3 / 2), df=2))


@pytest.mark.slow
def test_noise_floor_matches_t_theory() -> None:
    assert close_to(false_accept_rate("noise_floor")[0], noise_floor_theory())


@pytest.mark.slow
def test_val_checkpoint_matches_noise_floor_times_validation_chance() -> None:
    # Validation is separate cases, so it passes independently: P(X >= Y) = (1 + P(tie)) / 2.
    mean_pq = 0.7 * 0.3 - 0.2**2
    tie = 1 / np.sqrt(2 * np.pi * 2 * 1000 * mean_pq)
    assert close_to(false_accept_rate("val_checkpoint")[0], noise_floor_theory() * (1 + tie) / 2)


@pytest.mark.slow
def test_identical_prompts_with_no_run_noise_are_never_accepted() -> None:
    for rule in ("noise_floor", "paired", "paired_holm", "val_checkpoint"):
        assert false_accept_rate(rule, runs=50, run_noise=0.0, candidates_per_round=3)[0] == 0


# --- Rule pieces ---


def test_holm_hand_checked() -> None:
    # Sorted p: 0.01 <= 0.05/4, 0.015 <= 0.05/3, 0.03 > 0.05/2, so the step-down stops there.
    assert holm([0.04, 0.01, 0.03, 0.015], ALPHA) == [False, True, False, True]
    assert holm([0.001, 0.02, 0.01], ALPHA) == [True, True, True]
    assert holm([0.06], ALPHA) == [False]


@pytest.mark.slow
def test_holm_matches_statsmodels() -> None:
    from statsmodels.stats.multitest import multipletests  # slow to import

    rng = np.random.default_rng(0)
    for _ in range(300):
        p = list(rng.random(int(rng.integers(1, 21))) ** 3)
        assert holm(p, ALPHA) == list(multipletests(p, alpha=ALPHA, method="holm")[0])


def test_paired_p_value_without_variance() -> None:
    assert paired_p_value(np.full(10, 1 / 3)) == 0.0
    assert paired_p_value(np.zeros(10)) == 1.0
    assert paired_p_value(np.full(10, -1 / 3)) == 1.0


def test_paired_p_value_matches_scipy() -> None:
    d = np.random.default_rng(0).normal(0.1, 1, 50)
    assert paired_p_value(d) == pytest.approx(stats.ttest_1samp(d, 0, alternative="greater").pvalue)


# --- Arena cost, sequential requests, multi-round, generator ---


@pytest.mark.parametrize("seen", [False, True])
@pytest.mark.parametrize("rule", ["paired", "paired_holm", "noise_floor"])
def test_cost_matches_spec_section_11(rule: str, seen: bool) -> None:
    k, n, r, s = 4, 100, 2, 20
    sc = scenario(candidates_per_round=k, seen=seen, seen_per_candidate=s)
    data = SyntheticSource(sc, 0).start_run(0).next_round()
    _, cost = play_round(gate(rule, sc, n, r), data, np.random.default_rng(0))
    r_seed = sc.samples if rule == "noise_floor" else r
    seed_calls = (n - s) * r_seed + k * s * r_seed if seen else n * r_seed
    assert cost == k * n * r + seed_calls


def test_val_checkpoint_also_pays_for_validation_once_for_the_baseline() -> None:
    sc = scenario(candidates_per_round=3, effects=[{"weight": 1, "mean": 0.2, "sd": 0}])
    data = SyntheticSource(sc, 0).start_run(0).next_round()
    _, cost = play_round(gate("val_checkpoint", sc, 200, 2), data, np.random.default_rng(0))
    assert cost == 3 * 200 * 2 + 200 * 3 + sc.validation * (3 + 1)


class ChunkedStub:
    """Interface test only, not a method: reads each candidate in two chunks, accepts the first."""

    def start_round(self, candidate_ids: list[str], baseline_id: str) -> None:
        self.first = candidate_ids[0]
        self.queue = [Request(c, 10) for c in candidate_ids for _ in range(2)]
        self.seen: list[np.ndarray] = []

    def next_request(self) -> Request | None:
        return self.queue.pop(0) if self.queue else None

    def observe(self, request, outcomes) -> None:
        self.seen.append(outcomes.candidate)

    def decision(self) -> str | None:
        return self.first


def test_sequential_requests_advance_and_are_counted() -> None:
    sc = scenario(candidates_per_round=2)
    data = SyntheticSource(sc, 0).start_run(0).next_round()
    revealer = Revealer(data, np.random.default_rng(0))
    cid = data.candidate_ids[0]
    revealer.serve(Request(cid, 10))
    revealer.serve(Request(cid, 15))
    assert revealer.cost == 2 * 25
    with pytest.raises(ValueError, match="left"):
        revealer.serve(Request(cid, sc.gate_pool))
    stub = ChunkedStub()
    _, cost = play_round(stub, data, np.random.default_rng(0))
    assert len(stub.seen) == 4
    assert cost == 2 * 20 + 20  # candidates, then the baseline once on the shared cases


def test_accepted_edits_become_the_baseline_and_gain_accumulates() -> None:
    sc = scenario(effects=[{"weight": 1, "mean": 0.02, "sd": 0}], candidates_per_round=2)
    run = SyntheticSource(sc, 0).start_run(0)
    start = run.next_round()
    before = start.probabilities["gate"][start.baseline_id].mean()
    run.advance(start.candidate_ids[0])
    after = run.next_round()
    assert after.baseline_id == start.candidate_ids[0]
    moved = after.probabilities["gate"][after.baseline_id]
    np.testing.assert_allclose(moved, start.probabilities["gate"][start.candidate_ids[0]])
    assert moved.mean() > before

    result = summarize(play(ChunkedStub(), SyntheticSource(sc, 0), 3, 4, 0.0, 0))
    assert result["cumulative_true_gain"] == pytest.approx(4 * 0.02)
    assert result["false_accept_rate_per_run"] == 0


def test_true_effect_is_the_mean_shift_over_the_case_population() -> None:
    sc = scenario(gate_pool=200_000, effects=[{"weight": 1, "mean": -0.05, "sd": 0}])
    data = SyntheticSource(sc, 0).start_run(0).next_round()
    p = data.probabilities["gate"]
    shift = (p[data.candidate_ids[0]] - p[data.baseline_id]).mean()
    assert shift == pytest.approx(-0.05, abs=5e-4)


def test_bump_applies_only_to_a_candidates_own_seen_cases() -> None:
    sc = scenario(seen=True, seen_per_candidate=20, overfit_bump=0.5, candidates_per_round=2)
    data = SyntheticSource(sc, 0).start_run(0).next_round()
    p = data.probabilities["gate"]
    first, second = data.candidate_ids
    own, other = data.streams[first][:20], data.streams[second][:20]
    assert (p[first][own] > p[data.baseline_id][own]).all()
    np.testing.assert_allclose(p[first][other], p[data.baseline_id][other])
    np.testing.assert_allclose(p[first][:300], p[data.baseline_id][:300])
    np.testing.assert_allclose(
        data.probabilities["validation"][first], data.probabilities["validation"][data.baseline_id]
    )


def test_same_seed_gives_identical_output() -> None:
    config = load_arena_config(ROOT / "configs" / "arena_example.yaml")
    small = config.model_copy(update={"runs": 5, "rounds": 2})
    first, second = run_arena(small), run_arena(small)
    assert first.equals(second)
    assert list(first["rule"]) == ["noise_floor", "paired", "paired_holm", "val_checkpoint"]


def test_config_rejects_gates_that_do_not_fit() -> None:
    config = load_arena_config(ROOT / "configs" / "arena_example.yaml").model_dump()
    config["gates"][0]["n"] = 20  # not above seen_per_candidate
    with pytest.raises(ValueError, match="seen_per_candidate"):
        ArenaConfig.model_validate(config)


# --- heterogeneity and min_gain ---


def two_candidates(heterogeneity: float, effect: float = 0.05) -> tuple:
    sc = scenario(
        gate_pool=200_000,
        heterogeneity=heterogeneity,
        effects=[{"weight": 1, "mean": effect, "sd": 0}],
    )
    data = SyntheticSource(sc, 0).start_run(0).next_round()
    p = data.probabilities["gate"]
    return p[data.candidate_ids[0]], p[data.baseline_id]


def test_heterogeneity_zero_moves_every_case_the_same_way() -> None:
    candidate, base = two_candidates(0.0)
    np.testing.assert_allclose(candidate, base + 0.05 * (1 - base) / 0.3)


def test_heterogeneity_helps_and_hurts_at_the_same_mean_effect() -> None:
    candidate, base = two_candidates(0.4)
    assert (candidate - base).mean() == pytest.approx(0.05, abs=2e-3)
    assert 0.1 < (candidate < base).mean() < 0.3  # about half of the redrawn cases


def test_accepted_heterogeneous_edit_persists_and_keeps_the_mean() -> None:
    sc = scenario(
        gate_pool=200_000, heterogeneity=0.5, effects=[{"weight": 1, "mean": 0.02, "sd": 0}]
    )
    run = SyntheticSource(sc, 0).start_run(0)
    first = run.next_round()
    run.advance(first.candidate_ids[0])
    second = run.next_round()
    accepted = first.probabilities["gate"][first.candidate_ids[0]]
    np.testing.assert_allclose(second.probabilities["gate"][second.baseline_id], accepted)
    assert accepted.mean() == pytest.approx(0.72, abs=2e-3)


def test_effect_at_min_gain_is_a_false_accept() -> None:
    sc = scenario(effects=[{"weight": 1, "mean": 0.02, "sd": 0}])
    at = summarize(play(ChunkedStub(), SyntheticSource(sc, 0), 3, 1, 0.02, 0))
    below = summarize(play(ChunkedStub(), SyntheticSource(sc, 0), 3, 1, 0.01, 0))
    assert at["false_accept_rate_per_round"] == 1
    assert at["harmful_accept_rate_per_round"] == 0
    assert below["false_accept_rate_per_round"] == 0
