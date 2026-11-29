"""Tests of main.HypervolumeTermination, the stop rule of the optimiser.

The algorithm is a small stand-in with n_gen and the two archives pop and
da of CTAEA (StubPopulation). The fronts are synthetic. main.py is imported
with the fake pymoo; the hypervolume of the fake is checked against the
real pymoo (moocore) when it is installed.
"""
import json
import pickle
import sys
import types

import numpy as np
import pytest

from fakes import fake_pymoo

import config

# the box of config.yaml with a satellite limit of 60: GDoP 0..10, HDoP
# 0..4, dV 0..3 km/s per year, T 9..60
LOWER = np.array([0.0, 0.0, 0.0, 9.0])
UPPER = np.array([10.0, 4.0, 3.0, 60.0])

# the fields of a line of progress.jsonl (see main._report_progress)
PROGRESS_FIELDS = (
    "session", "generation", "hv", "gain", "n_feasible", "reason",
    "gen_seconds", "mean_gen_seconds", "n_evaluated",
    "n_feasible_evaluated", "outcomes", "escaped_satellites",
    "escapes_with_gaps", "failed_reasons", "best", "n_nondominated",
    "n_new_nondominated", "limits", "window", "hv_tol", "min_generations",
    "max_generations", "max_hours", "stop_state")


@pytest.fixture(autouse=True)
def _limits_of_config_yaml(monkeypatch):
    monkeypatch.setattr(config.settings.constraints, "max_satellites", 60)
    monkeypatch.setattr(config.settings.constraints, "max_gdop", 10.0)
    monkeypatch.setattr(config.settings.constraints, "max_hdop", 4.0)
    monkeypatch.setattr(config.settings.constraints, "max_dv_per_year", 3.0)


@pytest.fixture
def main(monkeypatch):
    fake_pymoo.install_optimiser(monkeypatch)
    sys.modules.pop("main", None)
    import main as module
    previous = module.set_progress_log(None)
    yield module
    module.set_progress_log(previous)
    sys.modules.pop("main", None)


class StubPopulation(object):
    """Stands in for a pymoo Population: get("F", "feas") and len()."""

    def __init__(self, F, feasible=None):
        self.F = np.asarray(F, dtype=float).reshape(-1, 4)
        self.feasible = (np.ones(len(self.F), dtype=bool) if feasible is None
                         else np.asarray(feasible, dtype=bool))

    def __len__(self):
        return len(self.F)

    def get(self, *names):
        values = {"F": self.F, "feas": self.feasible}
        return tuple(values[name] for name in names)


def algorithm(n_gen, F, feasible=None, da=None):
    """A stand-in for CTAEA after generation n_gen (as pymoo calls the
    termination: before n_gen is incremented)."""
    return types.SimpleNamespace(n_gen=n_gen, pop=StubPopulation(F, feasible),
                                 da=da, opt=None)


def unscale(scaled):
    """Objective values from values scaled to 0..1 in the box."""
    return LOWER + np.asarray(scaled, dtype=float) * (UPPER - LOWER)


def front_with_hv(hv):
    """One design whose hypervolume in the box is hv."""
    return unscale([[1.0 - hv ** 0.25] * 4])


def termination(main, **values):
    settings = dict(min_generations=30, window=20, hv_tol=0.005,
                    max_generations=300, max_hours=None)
    settings.update(values)
    return main.HypervolumeTermination(LOWER, UPPER, **settings)


def run_fronts(term, fronts, first=1):
    """Updates term with one front per generation; returns the generation
    of the stop, or None."""
    for n, F in enumerate(fronts, start=first):
        progress = term.update(algorithm(n, F))
        assert 0.0 <= progress <= 1.0
        if term.has_terminated():
            assert progress == 1.0
            return n
        assert progress < 1.0
    return None


# ---------------------------------------------------------------------------
# the box and the hypervolume
# ---------------------------------------------------------------------------
def test_box_from_the_limits_and_the_bounds(main, monkeypatch):
    lower, upper = main.hypervolume_box()
    np.testing.assert_array_equal(lower, LOWER)
    np.testing.assert_array_equal(upper, UPPER)
    # without a satellite limit, T goes up to s * p of the upper bounds
    # (here 10 x 10; config.yaml has 12 x 12)
    monkeypatch.setattr(config.settings.optimiser.bounds, "s", (3, 10))
    monkeypatch.setattr(config.settings.optimiser.bounds, "p", (3, 10))
    monkeypatch.setattr(config.settings.constraints, "max_satellites", None)
    lower, upper = main.hypervolume_box()
    np.testing.assert_array_equal(upper, [10.0, 4.0, 3.0, 100.0])
    monkeypatch.setattr(config.settings.optimiser.bounds, "s", (4, 6))
    lower, upper = main.hypervolume_box()
    assert (lower[3], upper[3]) == (12.0, 60.0)


# two points, scaled (0.5, 0.5, 0.5, 0.5) and (0.2, 0.8, 0.5, 0.5):
# 0.5^4 + 0.2 * 0.5^3 - (the common part 0.2 * 0.5^3) ... by hand:
# A = 0.0625, B = 0.8 * 0.2 * 0.5 * 0.5 = 0.04, A and B = 0.5 * 0.2 *
# 0.5 * 0.5 = 0.025, so A or B = 0.0775
TWO_POINTS = unscale([[0.5, 0.5, 0.5, 0.5], [0.2, 0.8, 0.5, 0.5]])
TWO_POINTS_HV = 0.0775


def test_hypervolume_of_two_points_by_hand(main):
    assert main.normalised_hypervolume(TWO_POINTS, LOWER, UPPER) == (
        pytest.approx(TWO_POINTS_HV, abs=1e-12))
    np.testing.assert_allclose(TWO_POINTS[0], [5.0, 2.0, 1.5, 34.5])
    # one point at the lower corner fills the box
    assert main.normalised_hypervolume([LOWER], LOWER, UPPER) == 1.0
    assert main.normalised_hypervolume(np.zeros((0, 4)), LOWER, UPPER) == 0


def test_real_pymoo_hypervolume_agrees(monkeypatch):
    pytest.importorskip("moocore")
    pytest.importorskip("pymoo")
    sys.modules.pop("main", None)
    import main as real
    try:
        assert real.normalised_hypervolume(TWO_POINTS, LOWER, UPPER) == (
            pytest.approx(TWO_POINTS_HV, abs=1e-12))
        # the exact fake gives the same value as moocore for a random set
        rng = np.random.default_rng(5)
        F = unscale(rng.uniform(0.0, 1.0, (12, 4)))
        expected = real.normalised_hypervolume(F, LOWER, UPPER)
        assert fake_pymoo.Hypervolume(
            ref_point=np.ones(4), norm_ref_point=False).do(
                (F - LOWER) / (UPPER - LOWER)) == pytest.approx(expected)
    finally:
        sys.modules.pop("main", None)


def test_points_outside_the_box(main, monkeypatch):
    inside = unscale([[0.5, 0.5, 0.5, 0.5]])
    hv = main.normalised_hypervolume(inside, LOWER, UPPER)
    # a point on or above the upper end of an objective, or with a value
    # that is not finite, adds nothing
    for T in (60.0, 64.0):
        outside = inside.copy()
        outside[0, 3] = T
        both = np.vstack([inside, outside])
        assert main.normalised_hypervolume(outside, LOWER, UPPER) == 0.0
        assert main.normalised_hypervolume(both, LOWER, UPPER) == hv
    assert main.normalised_hypervolume(
        np.vstack([inside, [[np.nan, 1.0, 1.0, 20.0]]]), LOWER, UPPER) == hv
    # a value below the lower end counts as the lower end
    below = inside.copy()
    below[0, 3] = 4.0
    assert main.normalised_hypervolume(below, LOWER, UPPER) == (
        pytest.approx(0.5 ** 3))


def test_without_a_satellite_limit_t_goes_to_the_largest_design(
        main, monkeypatch):
    # max_satellites null: a feasible design can have 100 satellites. The
    # box ends at 100, so such a design adds no volume, and 80 satellites
    # adds a little (the bounds of s and p are 3 to 10 here)
    monkeypatch.setattr(config.settings.optimiser.bounds, "s", (3, 10))
    monkeypatch.setattr(config.settings.optimiser.bounds, "p", (3, 10))
    monkeypatch.setattr(config.settings.constraints, "max_satellites", None)
    term = main.build_termination()
    np.testing.assert_array_equal(term.upper, [10.0, 4.0, 3.0, 100.0])
    F = np.array([[5.0, 2.0, 1.5, 100.0]])
    term.update(algorithm(1, F))
    assert term.history == [(1, 0.0)]
    F = np.array([[5.0, 2.0, 1.5, 80.0]])
    term.update(algorithm(2, F))
    assert term.history[-1][1] == pytest.approx(0.125 * 20.0 / 91.0)


def test_only_the_feasible_designs_of_pop_and_da_count(main):
    good = unscale([[0.5, 0.5, 0.5, 0.5]])
    better = unscale([[0.2, 0.2, 0.2, 0.2]])
    # an infeasible design that dominates the feasible one is not used
    pop = StubPopulation(np.vstack([good, better]), [True, False])
    da = StubPopulation(np.vstack([good, good]), [True, True])
    F = main.feasible_objectives(types.SimpleNamespace(pop=pop, da=da))
    np.testing.assert_array_equal(F, good)
    # a feasible design that only da has counts
    da = StubPopulation(better, [True])
    F = main.feasible_objectives(types.SimpleNamespace(pop=pop, da=da))
    assert len(F) == 2
    # no archive, or no feasible design
    none = main.feasible_objectives(types.SimpleNamespace(pop=None, da=None))
    assert none.shape == (0, 4)
    pop = StubPopulation(better, [False])
    assert main.feasible_objectives(
        types.SimpleNamespace(pop=pop, da=None)).shape == (0, 4)


# ---------------------------------------------------------------------------
# the stop rule
# ---------------------------------------------------------------------------
def test_an_improving_front_does_not_stop(main):
    # 1 % more hypervolume in each generation: the gain over 20
    # generations is about 18 %, so only max_generations stops the run
    term = termination(main)
    fronts = [front_with_hv(0.01 * 1.01 ** n) for n in range(1, 400)]
    assert run_fronts(term, fronts) == 300
    assert term.reason.startswith("max_generations")
    assert len(term.history) == 300


def test_a_stalled_front_stops_at_min_generations(main):
    # the gain is defined from generation 21 (window 20) and is 0, but the
    # check starts at generation 30
    term = termination(main)
    assert run_fronts(term, [front_with_hv(0.2)] * 100) == 30
    assert term.reason.startswith("hv_tol")
    # with min_generations 5, the first generation with a value from 20
    # generations before (21) stops it
    term = termination(main, min_generations=5)
    assert run_fronts(term, [front_with_hv(0.2)] * 100) == 21


def test_a_front_that_stalls_stops_when_the_window_allows(main):
    # 1 % per generation up to generation 40, then no change: the gain over
    # the window is still about 1 % at generation 59 (from 39 to 40) and is
    # 0 at generation 60
    term = termination(main)
    hv = [0.01 * 1.01 ** min(n, 40) for n in range(1, 200)]
    assert run_fronts(term, [front_with_hv(v) for v in hv]) == 60
    gain = term.gain(59, term.hypervolume_at(59))
    assert gain == pytest.approx(1.0 - 1.0 / 1.01)
    # a gain just above hv_tol does not stop the run, a gain below does
    slow = [0.1 * (1.0 + 0.00026) ** n for n in range(1, 200)]
    term = termination(main, max_generations=150)
    assert run_fronts(term, [front_with_hv(v) for v in slow]) == 150
    slower = [0.1 * (1.0 + 0.00024) ** n for n in range(1, 200)]
    term = termination(main)
    assert run_fronts(term, [front_with_hv(v) for v in slower]) == 30


def test_a_smaller_hypervolume_stops_the_run(main):
    shrinking = [front_with_hv(0.5 * 0.99 ** n) for n in range(1, 100)]
    assert run_fronts(termination(main), shrinking) == 30


def test_a_gain_equal_to_hv_tol_does_not_stop(main):
    # the rule is gain < hv_tol. The scaled point (0.75, 0, 0, 0) has the
    # hypervolume 0.25 and (0.5, 0, 0, 0) has 0.5, both exact, so the gain
    # from the first to the second is exactly (0.5 - 0.25) / 0.5 = 0.5
    quarter = unscale([[0.75, 0.0, 0.0, 0.0]])
    half = unscale([[0.5, 0.0, 0.0, 0.0]])
    term = termination(main, min_generations=2, window=1, hv_tol=0.5)
    assert run_fronts(term, [quarter, half, half]) == 3
    assert term.gain(2, term.hypervolume_at(2)) == 0.5
    term = termination(main, min_generations=2, window=1, hv_tol=0.5000001)
    assert run_fronts(term, [quarter, half]) == 2


def test_no_feasible_design_stops_only_at_a_cap(main, monkeypatch):
    F = unscale([[0.5, 0.5, 0.5, 0.5]])
    term = termination(main, min_generations=2, window=1, max_generations=50)
    for n in range(1, 50):
        term.update(algorithm(n, F, feasible=[False]))
        assert not term.has_terminated()
        assert term.gain(n, 0.0) is None
    term.update(algorithm(50, F, feasible=[False]))
    assert term.has_terminated() and term.reason.startswith("max_generations")
    assert {hv for _, hv in term.history} == {0.0}

    # the time cap stops it too
    clock = [0.0]
    monkeypatch.setattr(main, "_clock", lambda: clock[0])
    term = termination(main, max_hours=1.0)
    term.update(algorithm(1, F, feasible=[False]))
    assert not term.has_terminated()
    clock[0] = 3600.0
    term.update(algorithm(2, F, feasible=[False]))
    assert term.has_terminated() and term.reason.startswith("max_hours")


def test_max_hours_counts_from_the_start_in_this_process(main, monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(main, "_clock", lambda: clock[0])
    term = termination(main, max_hours=0.5)
    front = front_with_hv(0.2)
    clock[0] = 1000.0 + 1799.0
    term.update(algorithm(1, front))
    assert not term.has_terminated()
    # a loaded copy (--resume) starts its clock again
    clock[0] = 1000.0 + 1801.0
    loaded = pickle.loads(pickle.dumps(term))
    loaded.update(algorithm(2, front))
    assert not loaded.has_terminated()
    term.update(algorithm(2, front))
    assert term.has_terminated()
    assert term.reason.startswith("max_hours: 0.5 hours")
    clock[0] += 1800.0
    loaded.update(algorithm(3, front))
    assert loaded.has_terminated()


def test_the_progress_value_never_stops_a_run_below_1(main):
    # pymoo stops when the value of update() is 1.0 or more
    # (Termination.has_terminated); the progress is n_gen / max_generations
    term = termination(main, max_generations=10)
    assert term.update(algorithm(5, front_with_hv(0.01 * 5))) == 0.5
    assert not term.has_terminated()
    assert term.update(algorithm(9, front_with_hv(0.01 * 9))) == 0.9
    assert term.update(algorithm(10, front_with_hv(0.01 * 10))) == 1.0
    assert term.has_terminated()


def test_a_generation_evaluated_again_replaces_its_history(main):
    term = termination(main)
    run_fronts(term, [front_with_hv(0.1), front_with_hv(0.2),
                      front_with_hv(0.3)])
    term.update(algorithm(2, front_with_hv(0.25)))
    assert [n for n, _ in term.history] == [1, 2]
    assert term.hypervolume_at(2) == pytest.approx(0.25)


# ---------------------------------------------------------------------------
# progress.jsonl and the printed line
# ---------------------------------------------------------------------------
def test_each_generation_writes_one_progress_line(main, tmp_path, capsys):
    path = tmp_path / "progress.jsonl"
    main.set_progress_log(str(path))
    previous = main.set_evaluations_log(None, "session-1")
    try:
        term = termination(main, min_generations=1, window=2)
        fronts = [front_with_hv(0.1), front_with_hv(0.2), front_with_hv(0.2),
                  front_with_hv(0.2)]
        assert run_fronts(term, fronts) == 4
    finally:
        main.set_evaluations_log(*previous)
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert [line["generation"] for line in lines] == [1, 2, 3, 4]
    assert {line["session"] for line in lines} == {"session-1"}
    assert [line["hv"] for line in lines] == pytest.approx([0.1, 0.2, 0.2,
                                                            0.2])
    assert lines[0]["gain"] is None and lines[1]["gain"] is None
    assert lines[2]["gain"] == pytest.approx(0.5)
    assert lines[3]["gain"] == pytest.approx(0.0)
    assert [line["n_feasible"] for line in lines] == [1, 1, 1, 1]
    assert [line["reason"] is None for line in lines] == [True] * 3 + [False]
    assert lines[3]["reason"].startswith("hv_tol")
    # the fields of before are kept, and the new fields follow
    assert {"session", "generation", "hv", "gain", "n_feasible",
            "reason"} <= set(lines[0])
    assert set(lines[0]) == set(PROGRESS_FIELDS)
    out = capsys.readouterr().out
    assert out.count("\u2500\u2500 generation ") == 4
    assert "hypervolume  0.1   gain n/a (window fills at generation 3)" in out
    assert "stopped      hv_tol: the hypervolume gain" in out


def test_no_progress_file_without_a_log(main, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    term = termination(main)
    term.update(algorithm(1, front_with_hv(0.1)))
    assert list(tmp_path.iterdir()) == []


# ---------------------------------------------------------------------------
# pickle and resume
# ---------------------------------------------------------------------------
def test_the_termination_pickles_with_numbers_and_lists_only(main, tmp_path):
    main.set_progress_log(str(tmp_path / "progress.jsonl"))
    term = termination(main, min_generations=2, window=1)
    run_fronts(term, [front_with_hv(0.1), front_with_hv(0.2)])
    allowed = (int, float, bool, list, tuple, np.ndarray, type(None), str)
    assert all(isinstance(value, allowed) for value in vars(term).values())
    data = pickle.dumps(term)
    assert b"__main__" not in data
    loaded = pickle.loads(data)
    assert type(loaded) is main.HypervolumeTermination
    assert loaded.history == term.history
    np.testing.assert_array_equal(loaded.upper, UPPER)
    assert loaded.perc == term.perc


def saved_run(main, n_gen, history, previous=None):
    """A stand-in for a run loaded from evolution_<n_gen - 1>.npy: pymoo
    has already incremented n_gen."""
    run = algorithm(n_gen, front_with_hv(history[-1]))
    if previous is None:
        previous = termination(main)
        previous.history = [(n, v) for n, v in
                            enumerate(history, start=1)]
    run.termination = previous
    return run


def test_resume_keeps_the_history_of_the_same_rule(main, capsys):
    run = saved_run(main, 11, [0.1 * n for n in range(1, 11)])
    previous = run.termination
    term = main.replace_termination(run)
    assert run.termination is term and term is not previous
    assert term.history == previous.history
    assert [n for n, _ in term.history] == list(range(1, 11))
    assert term.perc < 1.0 and not term.has_terminated()
    assert "resumed after generation 10" in capsys.readouterr().out
    # the next generation has a gain over the window at once (window 5)
    term.window = 5
    term.update(algorithm(11, front_with_hv(1.05)))
    assert term.gain(11, term.hypervolume_at(11)) is not None


def test_resume_of_an_old_rule_starts_the_window_again(main):
    # an old run has the RobustTermination of the old rule: only the
    # hypervolume of the loaded generation is known
    old = fake_pymoo.RobustTermination(
        fake_pymoo.MultiObjectiveSpaceTermination(tol=1e-3, n_skip=4))
    run = saved_run(main, 41, [0.3], previous=old)
    term = main.replace_termination(run)
    assert isinstance(run.termination, main.HypervolumeTermination)
    assert term.history == [(40, pytest.approx(0.3))]
    assert not term.has_terminated()
    # the window (20) fills again: the first stop is at generation 60
    assert run_fronts(term, [front_with_hv(0.3)] * 40, first=41) == 60


def test_resume_drops_the_history_after_the_loaded_generation(main):
    # only the generations up to the loaded one are kept: the history of a
    # later generation does not belong to this run any more
    run = saved_run(main, 11, [0.1] * 15)
    term = main.replace_termination(run)
    assert [n for n, _ in term.history] == list(range(1, 11))


def test_resume_of_a_box_that_changed_starts_the_window_again(main):
    previous = main.HypervolumeTermination(LOWER, UPPER * 2, 30, 20, 0.005,
                                           300)
    previous.history = [(n, 0.5) for n in range(1, 41)]
    run = saved_run(main, 41, [0.3], previous=previous)
    term = main.replace_termination(run)
    assert term.history == [(40, pytest.approx(0.3))]


def test_resume_of_a_stopped_run_stops_at_once(main, monkeypatch, tmp_path):
    path = tmp_path / "progress.jsonl"
    main.set_progress_log(str(path))
    # stopped by the hypervolume rule: the same reason again
    run = saved_run(main, 31, [0.2] * 30)
    term = main.replace_termination(run)
    assert term.has_terminated() and term.reason.startswith("hv_tol")
    # stopped at max_generations
    monkeypatch.setattr(config.settings.optimiser.termination,
                        "max_generations", 30)
    run = saved_run(main, 31, [0.01 * n for n in range(1, 31)])
    term = main.replace_termination(run)
    assert term.has_terminated()
    assert term.reason == "max_generations: 30 generations"
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert [line["generation"] for line in lines] == [30, 30]
    assert lines[1]["reason"] == term.reason
    # max_hours does not stop a resumed run at once: its clock starts again
    monkeypatch.setattr(config.settings.optimiser.termination,
                        "max_generations", 300)
    monkeypatch.setattr(config.settings.optimiser.termination,
                        "max_hours", 0.001)
    run = saved_run(main, 31, [0.01 * n for n in range(1, 31)])
    assert not main.replace_termination(run).has_terminated()


def test_resume_of_a_run_before_its_first_generation(main):
    run = saved_run(main, None, [0.1])
    run.termination.history = []
    term = main.replace_termination(run)
    assert term.history == [] and term.perc == 0.0
