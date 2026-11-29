"""Tests of evaluation.py: the records and their legacy encoding.

evaluation.py is pure, so these tests need no simulation, no fake Orekit and
no settings file: the limits are a SimpleNamespace and all values are
synthetic.
"""
import json
import math
import pickle
import types

import numpy as np
import pytest

from fakes.eval_results import bug, failed, ok

import evaluation
import simulation
from evaluation import EvalResult, EvaluationBugError, Outcome

PENALTY = 1.0e6
# the limits of settings.constraints, with coverage gaps not permitted
LIMITS = types.SimpleNamespace(
    penalty=PENALTY, max_satellites=60, max_gdop=10.0, max_hdop=10.0,
    max_dv_per_year=1.0, max_coverage_gap=None, max_apoapsis=None)


def design(s, p, a=12000.0):
    return [a, 0.05, 55.0, 30.0, s, p, 0.5]


def hexes(array):
    return [[float(v).hex() for v in row] for row in np.asarray(array)]


# ---------------------------------------------------------------------------
# Outcome and EvalResult
# ---------------------------------------------------------------------------
def test_outcome_codes():
    assert [(o.name, int(o)) for o in Outcome] == [
        ("OK", 0), ("PARTIAL", 1), ("PROPAGATION_FAILED", 20),
        ("BUG", 40)]


def test_eval_result_is_frozen_and_pickles():
    result = ok(3.0, 2.0, 0.5, 20, dv=(0.5, math.nan), n_nan_dv=1,
                gdop=evaluation.CoveredStats(1.0, 0.1, 1.3, 1.25, 1.4))
    with pytest.raises(Exception):
        result.t = 3
    copy = pickle.loads(pickle.dumps(result))
    assert type(copy.outcome) is Outcome and copy.outcome == Outcome.OK
    assert copy.gdop == result.gdop and copy.t == 20
    assert copy.dv[0] == 0.5 and math.isnan(copy.dv[1])


# ---------------------------------------------------------------------------
# raw measurements
# ---------------------------------------------------------------------------
def test_covered_stats_use_the_finite_samples_only():
    values = np.array([[1.0, np.nan, 2.0], [4.0, np.nan, 3.0]])
    stats = evaluation.covered_stats(values)
    covered = np.array([1.0, 2.0, 4.0, 3.0])
    assert stats.mean == 2.5
    assert stats.std == float(np.std(covered))
    assert stats.mean_3std == 2.5 + 3.0 * float(np.std(covered))
    assert stats.p99 == float(np.percentile(covered, 99.0))
    assert stats.max == 4.0


@pytest.mark.parametrize("values", [np.full((3, 2), np.nan), np.zeros(0)])
def test_covered_stats_without_covered_samples_are_nan(values):
    stats = evaluation.covered_stats(values)
    assert all(math.isnan(v) for v in (stats.mean, stats.std,
                                       stats.mean_3std, stats.p99,
                                       stats.max))


def test_gap_fraction():
    values = np.array([[1.0, np.nan], [np.nan, np.nan]])
    assert evaluation.gap_fraction(values) == 0.75
    assert evaluation.gap_fraction(np.ones((4, 5))) == 0.0
    assert math.isnan(evaluation.gap_fraction(np.zeros(0)))


def test_radius_range_over_the_propagated_samples():
    pos = np.full((4, 3, 3), np.nan)
    pos[:, 0] = [[2.0, 0, 0], [0, 3.0, 0], [0, 0, 5.0], [1.5, 0, 0]]
    pos[:2, 1] = [[0, 0, 7.0], [0, 6.0, 0]]  # the rest was not propagated
    low, high = evaluation.radius_range(pos)
    assert low[:2] == (1.5, 6.0) and high[:2] == (5.0, 7.0)
    # satellite 2 has no propagated sample
    assert math.isnan(low[2]) and math.isnan(high[2])
    assert evaluation.radius_range(np.zeros((0, 0, 3))) == ((), ())


def _states(n_dates=4, n_sats=2, radius=2.0e6):
    pos = np.zeros((n_dates, n_sats, 3))
    pos[..., 0] = radius
    return simulation.PropagationResult(False, "", pos, pos.copy(),
                                        pos.copy())


def _measurements(gdop, dv, t=2):
    gdop = np.asarray(gdop, dtype=float)
    return simulation.Measurements(5.0, 4.0, 0.25, t, gdop, gdop * 0.5,
                                   np.asarray(dv, dtype=float))


@pytest.mark.parametrize("gdop, dv, outcome, reason", [
    ([[1.0, 2.0]], [0.1, 0.2], Outcome.OK, "ok"),
    ([[1.0, np.nan]], [0.1, 0.2], Outcome.PARTIAL, "coverage_gap"),
    ([[1.0, 2.0]], [np.nan, 0.2], Outcome.PARTIAL, "nan_dv"),
    ([[np.nan, 2.0]], [np.nan, 0.2], Outcome.PARTIAL, "coverage_gap+nan_dv"),
])
def test_measured_outcome_and_reason(gdop, dv, outcome, reason):
    result = evaluation.measured(_measurements(gdop, dv), _states())
    assert (result.outcome, result.reason) == (outcome, reason)


def test_measured_keeps_the_legacy_values_and_the_raw_values():
    m = _measurements([[1.0, np.nan], [3.0, 2.0]], [np.nan, 0.2], t=2)
    result = evaluation.measured(m, _states(radius=2.5e6))
    assert (result.gdop_3sigma, result.hdop_3sigma, result.mean_dv,
            result.t) == (5.0, 4.0, 0.25, 2)
    assert type(result.t) is int
    assert result.gap_fraction == 0.25
    assert result.gdop.max == 3.0 and result.hdop.max == 1.5
    assert math.isnan(result.dv[0]) and result.dv[1] == 0.2
    assert result.n_nan_dv == 1
    assert result.min_radius == (2.5e6, 2.5e6)
    assert (result.failed_sat, result.fail_index,
            result.completed_fraction) == (-1, -1, 1.0)
    assert result.message == ""


def test_propagation_failed_copies_the_failure():
    states = _states(n_dates=8)._replace(
        failed=True, reason="satellite 1 went below the lunar surface",
        code="surface_impact", message="SurfaceImpact: stopped",
        failed_sat=1, fail_index=7, completed_fraction=0.5)
    result = evaluation.propagation_failed(states, 24)
    assert result.outcome == Outcome.PROPAGATION_FAILED
    assert (result.reason, result.message, result.t) == (
        "surface_impact", "SurfaceImpact: stopped", 24)
    assert (result.failed_sat, result.fail_index,
            result.completed_fraction) == (1, 7, 0.5)
    assert len(result.min_radius) == 2
    # nothing was measured
    assert math.isnan(result.gdop_3sigma) and result.dv == ()


def test_java_failure_and_bug():
    java = evaluation.java_failure(9, "JException: x")
    assert (java.outcome, java.reason, java.message) == (
        Outcome.PROPAGATION_FAILED, "orekit_error", "JException: x")
    b = evaluation.bug(9, "Traceback ...")
    assert (b.outcome, b.reason, b.t, b.message) == (Outcome.BUG, "bug", 9,
                                                     "Traceback ...")


# ---------------------------------------------------------------------------
# legacy values and encode
# ---------------------------------------------------------------------------
def test_legacy_values_are_the_old_four_lists():
    values = evaluation.legacy_values(ok(3.0, 2.0, 0.5, 20), 7.0)
    assert values == [3.0, 2.0, 0.5, 20]
    assert [type(v) for v in values] == [float, float, float, int]
    assert evaluation.legacy_values(failed(20), 7) == [7.0] * 4
    assert all(type(v) is float
               for v in evaluation.legacy_values(failed(20), 7))
    with pytest.raises(ValueError, match="BUG"):
        evaluation.legacy_values(bug(9), 7.0)


def _old_evaluate(rows, x, c):
    """The body of iterationProblem._evaluate before EvalResult, with the
    pool results as 4-lists (a copy for this test)."""
    x = np.asarray(x, dtype=float)
    nSats = np.round(x[:, 4]) * np.round(x[:, 5])
    simulate = nSats <= c.max_satellites
    results = np.array([[float(c.penalty)] * 3 + [float(t)] for t in nSats],
                       dtype=float).reshape(-1, 4)
    if np.any(simulate):
        simulated = np.asarray(rows, dtype=float)
        results[simulate] = simulated.reshape(-1, 4)
    gdop, hdop, deltav, t = results.T
    g1 = nSats - c.max_satellites
    g2 = gdop - c.max_gdop
    g3 = hdop - c.max_hdop
    g4 = deltav - c.max_dv_per_year
    for g in (g2, g3, g4):
        g[~simulate] = 0.0
    return (np.column_stack([gdop, hdop, deltav, t]),
            np.column_stack([g1, g2, g3, g4]))


def test_encode_is_the_old_evaluate_bit_for_bit():
    # the old code did not simulate a design with more than 60
    # satellites, so the comparison has only designs with 60 or fewer
    rng = np.random.default_rng(7)
    sizes = [(4, 6), (5, 7), (3, 3), (6, 10), (5, 5), (7, 8), (2.9999, 4)]
    x = np.array([design(s, p, a=8000.0 + 1000.0 * k)
                  for k, (s, p) in enumerate(sizes)])
    nSats = np.round(x[:, 4]) * np.round(x[:, 5])
    gdop = rng.uniform(1.0, 30.0, len(x))
    results, rows = [], []
    assert (nSats <= 60).all()
    for k, t in enumerate(nSats):
        if k == 2:
            results.append(failed(t))
            rows.append([PENALTY] * 4)
        else:
            values = [float(gdop[k]), float(gdop[k] * 0.7),
                      float(rng.uniform(0.0, 2.0)), int(t)]
            # a PARTIAL design keeps its legacy values (here with a gap)
            results.append(ok(*values, outcome=Outcome.PARTIAL
                              if k == 4 else Outcome.OK))
            rows.append(values)
    F, G = evaluation.encode(results, x, LIMITS)
    oldF, oldG = _old_evaluate(rows, x, LIMITS)
    assert hexes(F) == hexes(oldF)
    assert hexes(G) == hexes(oldG)
    # failed: penalty also for t
    assert F[2].tolist() == [PENALTY] * 4


def test_encode_measures_a_design_with_more_than_60_satellites():
    # g1 is violated, and the other objectives and constraints are the
    # measured values (before, such a design was not simulated)
    x = np.array([design(7, 10)])
    F, G = evaluation.encode([ok(3.0, 2.0, 0.5, 70)], x, LIMITS)
    assert F[0].tolist() == [3.0, 2.0, 0.5, 70.0]
    assert G[0].tolist() == [10.0, 3.0 - 10.0, 2.0 - 10.0, 0.5 - 1.0]


def test_encode_refuses_a_bug():
    x = np.array([design(4, 6), design(3, 3), design(3, 4)])
    results = [ok(3.0, 2.0, 0.5, 24), bug(9, "Traceback A"),
               bug(12, "Traceback B")]
    with pytest.raises(EvaluationBugError) as caught:
        evaluation.encode(results, x, LIMITS)
    assert [r.t for r in caught.value.results] == [9, 12]
    text = str(caught.value)
    assert "Traceback A" in text and "Traceback B" in text
    assert "--resume" in text


def test_encode_of_no_designs():
    F, G = evaluation.encode([], np.zeros((0, 7)), LIMITS)
    assert F.shape == G.shape == (0, 4)


def test_extras():
    results = [ok(3.0, 2.0, 0.5, 24, gap_fraction=0.1, n_nan_dv=2),
               failed(9), ok(3.0, 2.0, 0.5, 70, outcome=Outcome.PARTIAL,
                             gap_fraction=0.5, n_nan_dv=1)]
    extras = evaluation.extras(results)
    assert sorted(extras) == ["gap_fraction", "n_nan_dv", "outcome"]
    np.testing.assert_array_equal(extras["outcome"], [0.0, 20.0, 1.0])
    np.testing.assert_array_equal(extras["gap_fraction"],
                                  [0.1, np.nan, 0.5])
    np.testing.assert_array_equal(extras["n_nan_dv"], [2.0, 0.0, 1.0])
    assert all(v.dtype == np.float64 for v in extras.values())


# ---------------------------------------------------------------------------
# JSON records
# ---------------------------------------------------------------------------
def test_record_has_every_field_and_null_for_nan():
    result = ok(3.0, 2.0, 0.5, 24, dv=(0.5, math.nan), n_nan_dv=1,
                gdop=evaluation.covered_stats([1.0, 2.0]),
                min_radius=(1.9e6, math.inf))
    data = evaluation.record(result, design(4, 6), generation=3,
                             session="s1")
    names = [f.name for f in evaluation.dataclasses.fields(EvalResult)]
    assert list(data) == ["session", "generation", "x"] + names
    assert data["generation"] == 3 and data["x"] == design(4, 6)
    assert data["session"] == "s1"
    assert evaluation.record(result, design(4, 6))["session"] is None
    assert data["outcome"] == "OK"
    assert data["dv"] == [0.5, None]
    assert data["min_radius"] == [1.9e6, None]
    assert data["gdop"]["mean"] == 1.5 and data["hdop"]["p99"] is None
    # strict JSON (no NaN)
    json.dumps(data, allow_nan=False)


def test_append_jsonl_adds_lines(tmp_path):
    path = tmp_path / "evaluations.jsonl"
    x = np.array([design(4, 6), design(3, 3)])
    evaluation.append_jsonl(str(path), [ok(3.0, 2.0, 0.5, 24), failed(9)],
                            x, 1)
    evaluation.append_jsonl(str(path), [bug(24)], x[:1])
    # the same generation evaluated again in another session
    evaluation.append_jsonl(str(path), [failed(9)], x[1:], 1, "second")
    lines = path.read_text().splitlines()
    records = [json.loads(line) for line in lines]
    assert [r["outcome"] for r in records] == ["OK", "PROPAGATION_FAILED",
                                               "BUG", "PROPAGATION_FAILED"]
    assert [r["generation"] for r in records] == [1, 1, None, 1]
    assert [r["session"] for r in records] == [None, None, None, "second"]
    assert records[1]["x"] == design(3, 3)
    assert records[1]["mean_dv"] is None


# ---------------------------------------------------------------------------
# constraints.max_coverage_gap: optional coverage gaps
# ---------------------------------------------------------------------------
def gap_settings(limit):
    """The limits of settings.constraints with this max_coverage_gap."""
    return types.SimpleNamespace(**dict(vars(LIMITS),
                                        max_coverage_gap=limit))


def _measured(gdop, hdop, dvs, t=24):
    """An EvalResult made by evaluation.measured() from synthetic DOP
    arrays (NaN = gap), as the worker makes it."""
    import dop
    gdop = np.asarray(gdop, dtype=float)
    hdop = np.asarray(hdop, dtype=float)
    dvs = np.asarray(dvs, dtype=float)
    m = simulation.Measurements(
        dop.dop_statistic(gdop, PENALTY), dop.dop_statistic(hdop, PENALTY),
        float(np.mean(np.where(np.isnan(dvs), PENALTY, dvs))), t, gdop,
        hdop, dvs)
    states = types.SimpleNamespace(inertialPos=np.ones((2, 1, 3)))
    return evaluation.measured(m, states)


def test_constraint_count():
    assert evaluation.constraint_count(LIMITS) == 4
    assert evaluation.constraint_count(gap_settings(None)) == 4
    assert evaluation.constraint_count(gap_settings(0.0)) == 5
    assert evaluation.constraint_count(gap_settings(0.2)) == 5


def test_null_coverage_gap_is_the_old_encoding_bit_for_bit():
    # max_coverage_gap None (the default) gives the legacy arrays, with 4
    # constraints, also for designs with gaps
    rng = np.random.default_rng(11)
    x = np.array([design(4, 6), design(2, 4), design(3, 3), design(8, 8)])
    gaps = rng.uniform(1.0, 5.0, (2, 40))
    gaps[1, :9] = np.nan
    results = [_measured(gaps[0], gaps[0] * 0.5, [0.1, 0.2]),
               _measured(gaps[1], gaps[1] * 0.5, [0.1, np.nan], t=8),
               failed(9), _measured(gaps[0], gaps[0], [0.3], t=64)]
    F0, G0 = evaluation.encode(results, x, LIMITS)
    F1, G1 = evaluation.encode(results, x, gap_settings(None))
    assert hexes(F0) == hexes(F1) and hexes(G0) == hexes(G1)
    assert G0.shape == (4, 4)
    # the gap samples count as the penalty in the legacy statistic
    assert F0[1, 0] == results[1].gdop_3sigma > PENALTY / 10


def test_coverage_gap_mode_uses_the_covered_samples_only():
    limit = 0.1
    gdop = np.linspace(1.0, 4.0, 40)
    gdop[:6] = np.nan  # 15 % gaps
    hdop = gdop * 0.5
    x = np.array([design(2, 4), design(3, 4)])
    results = [_measured(gdop, hdop, [0.1, np.nan], t=8), failed(12)]
    F, G = evaluation.encode(results, x, gap_settings(limit))
    assert F.shape == (2, 4) and G.shape == (2, 5)

    covered = gdop[6:]
    expected = float(np.mean(covered)) + 3.0 * float(np.std(covered))
    assert F[0, 0] == expected == results[0].gdop.mean_3std
    assert F[0, 1] == results[0].hdop.mean_3std
    # delta v and t keep their legacy values
    assert F[0, 2] == results[0].mean_dv and F[0, 3] == 8
    # g2 and g3 use the covered values; g5 is the gap fraction - limit
    assert G[0, 1] == F[0, 0] - 10.0 and G[0, 2] == F[0, 1] - 10.0
    assert G[0, 4] == results[0].gap_fraction - limit
    assert math.isclose(G[0, 4], 0.05)
    # a failed design: the penalty, and it counts as all gaps
    assert F[1].tolist() == [PENALTY] * 4
    assert G[1, 4] == 1.0 - limit


def test_coverage_gap_mode_without_gaps_gives_the_legacy_values():
    # the covered statistic is the same expression as dop.dop_statistic
    # when no sample is a gap, so a design without gaps has the same F in
    # both modes, bit for bit, and g5 = -limit
    rng = np.random.default_rng(3)
    gdop = rng.uniform(1.0, 9.0, 500)
    results = [_measured(gdop, gdop * 0.4, [0.01, 0.02])]
    x = np.array([design(4, 6)])
    F0, G0 = evaluation.encode(results, x, LIMITS)
    F1, G1 = evaluation.encode(results, x, gap_settings(0.0))
    assert hexes(F1) == hexes(F0)
    assert hexes(G1[:, :4]) == hexes(G0)
    assert G1[0, 4] == 0.0  # 0 gaps - limit 0: not violated


def test_coverage_gap_mode_with_no_covered_sample_gives_the_penalty():
    gdop = np.full(20, np.nan)
    results = [_measured(gdop, gdop, [0.1])]
    F, G = evaluation.encode(results, np.array([design(3, 3)]),
                             gap_settings(0.5))
    assert F[0, :2].tolist() == [PENALTY, PENALTY]
    assert G[0, 4] == 0.5
    # an OK record without DOP samples (gap fraction NaN) counts as all
    # gaps too
    empty = ok(2.0, 1.0, 0.1, 9, gap_fraction=float("nan"))
    F, G = evaluation.encode([empty], np.array([design(3, 3)]),
                             gap_settings(0.5))
    assert F[0, :2].tolist() == [PENALTY, PENALTY]
    assert G[0, 4] == 0.5


def test_coverage_gap_mode_still_refuses_a_bug():
    with pytest.raises(EvaluationBugError):
        evaluation.encode([bug(9)], np.array([design(3, 3)]),
                          gap_settings(0.1))


def test_coverage_gap_mode_of_no_designs():
    F, G = evaluation.encode([], np.zeros((0, 7)), gap_settings(0.1))
    assert F.shape == (0, 4) and G.shape == (0, 5)


def test_a_sample_with_only_one_dop_value_is_a_gap():
    # dop.py gives NaN for fewer than four visible satellites and for a
    # singular geometry; rounding can make only the GDoP NaN. Such a sample
    # is a gap for the gap fraction and for the statistics of both DOPs
    gdop = np.array([[1.0, np.nan], [3.0, 2.0]])
    hdop = np.array([[0.5, 7.0], [1.5, np.nan]])
    covered = evaluation.covered_mask(gdop, hdop)
    assert covered.tolist() == [[True, False], [True, False]]
    assert evaluation.gap_fraction(gdop, hdop) == 0.5
    result = _measured(gdop, hdop, [0.1, 0.2])
    assert result.gap_fraction == 0.5
    assert result.reason == "coverage_gap"
    # the HDoP 7.0 of the sample without a GDoP is not covered
    assert (result.gdop.mean, result.gdop.max) == (2.0, 3.0)
    assert (result.hdop.mean, result.hdop.max) == (1.0, 1.5)


def test_covered_stats_with_a_mask():
    values = np.array([[1.0, 5.0], [3.0, np.nan]])
    stats = evaluation.covered_stats(values, [[True, False], [True, False]])
    assert (stats.mean, stats.max) == (2.0, 3.0)


def _violation(G):
    return np.maximum(G, 0.0).sum(axis=1)


def test_coverage_gap_mode_ranks_a_gap_design_above_a_failed_design():
    # near the edge of the coverage the covered geometry is nearly
    # singular, so the covered mean + 3 std can be far above the penalty.
    # It is limited to the penalty, so a measured design with gaps never
    # violates the constraints more than a design whose propagation failed
    gdop = np.concatenate([np.full(30, 2.0), [1.0e9], np.full(9, np.nan)])
    hdop = gdop * 50.0
    gap = _measured(gdop, hdop, [0.1, np.nan], t=8)
    assert gap.gdop.mean_3std > PENALTY and gap.hdop.mean_3std > PENALTY
    x = np.array([design(2, 4), design(2, 4)])
    F, G = evaluation.encode([gap, failed(8)], x, gap_settings(0.1))
    assert F[0, :2].tolist() == [PENALTY, PENALTY]
    violation = _violation(G)
    assert violation[0] <= violation[1]
    # a covered value below the penalty is kept
    small = _measured(np.array([2.0, 3.0, np.nan]),
                      np.array([1.0, 1.5, np.nan]), [0.1], t=8)
    F, _ = evaluation.encode([small], x[:1], gap_settings(0.5))
    assert F[0, 0] == small.gdop.mean_3std < PENALTY


# ---------------------------------------------------------------------------
# constraints.max_satellites None: no satellite constraint
# ---------------------------------------------------------------------------
def no_satellite_limit(gap=None):
    return types.SimpleNamespace(**dict(vars(LIMITS), max_satellites=None,
                                        max_coverage_gap=gap))


def test_constraint_count_without_a_satellite_limit():
    assert evaluation.constraint_count(no_satellite_limit()) == 3
    assert evaluation.constraint_count(no_satellite_limit(0.1)) == 4


def test_without_a_satellite_limit_g1_is_left_out():
    # the other columns and F are the same bit for bit as with the limit;
    # only the column t - max_satellites is not there
    gdop = np.linspace(1.0, 4.0, 40)
    x = np.array([design(4, 6), design(10, 10), design(3, 3)])
    results = [_measured(gdop, gdop * 0.5, [0.1], t=24),
               _measured(gdop, gdop * 0.5, [0.2], t=100), failed(9)]
    for gap in (None, 0.1):
        F0, G0 = evaluation.encode(results, x, gap_settings(gap))
        F1, G1 = evaluation.encode(results, x, no_satellite_limit(gap))
        assert hexes(F1) == hexes(F0)
        assert hexes(G1) == hexes(G0[:, 1:])
        assert G1.shape == (3, evaluation.constraint_count(
            no_satellite_limit(gap)))


def test_a_design_with_100_satellites_can_be_feasible():
    gdop = np.linspace(1.0, 2.0, 40)
    x = np.array([design(10, 10)])
    results = [_measured(gdop, gdop * 0.5, [0.05], t=100)]
    _, G = evaluation.encode(results, x, LIMITS)
    assert G[0, 0] == 40.0  # infeasible with the limit of 60
    _, G = evaluation.encode(results, x, no_satellite_limit())
    assert (G <= 0).all()


# ---------------------------------------------------------------------------
# constraints.max_apoapsis: limit on a (1 + e)
# ---------------------------------------------------------------------------
def apoapsis_limits(limit, satellites=60, gap=None):
    return types.SimpleNamespace(**dict(vars(LIMITS), max_apoapsis=limit,
                                        max_satellites=satellites,
                                        max_coverage_gap=gap))


def test_apoapsis_radius():
    x = np.array([[20000.0, 0.5, 0, 0, 3, 3, 0], [10000.0, 0.0, 0, 0, 3, 3, 0]])
    assert evaluation.apoapsis_radius(x).tolist() == [30000.0, 10000.0]


def test_constraint_count_with_an_apoapsis_limit():
    assert evaluation.constraint_count(apoapsis_limits(30000.0)) == 5
    assert evaluation.constraint_count(apoapsis_limits(30000.0, None)) == 4
    assert evaluation.constraint_count(
        apoapsis_limits(30000.0, None, 0.1)) == 5


def test_apoapsis_column_follows_the_delta_v_column():
    # the other columns and F are the same bit for bit; the apoapsis
    # column is a fraction of the limit, also for a failed design
    gdop = np.linspace(1.0, 4.0, 40)
    x = np.array([[20000.0, 0.5, 55.0, 30.0, 4, 6, 0.5],    # on the limit
                  [40000.0, 0.25, 55.0, 30.0, 4, 6, 0.5],   # 50000 km
                  [10000.0, 0.2, 55.0, 30.0, 3, 3, 0.5]])   # 12000 km
    results = [_measured(gdop, gdop * 0.5, [0.1], t=24),
               failed(24), _measured(gdop, gdop * 0.5, [0.2], t=9)]
    for satellites, gap in ((60, None), (None, None), (60, 0.1)):
        F0, G0 = evaluation.encode(results, x,
                                   apoapsis_limits(None, satellites, gap))
        F1, G1 = evaluation.encode(results, x,
                                   apoapsis_limits(30000.0, satellites, gap))
        assert hexes(F1) == hexes(F0)
        k = 4 if satellites is not None else 3
        assert hexes(np.delete(G1, k, axis=1)) == hexes(G0)
        np.testing.assert_allclose(G1[:, k], [0.0, 50000 / 30000 - 1,
                                              12000 / 30000 - 1])
        if gap is not None:
            # the gap column stays the last one
            assert G1.shape[1] == G0.shape[1] + 1
            assert hexes(G1[:, -1:]) == hexes(G0[:, -1:])
