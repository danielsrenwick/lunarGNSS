"""The saved generation files must load after the refactoring.

A generation file (main.save_generation) is a pickle of the pymoo
algorithm. It names main.iterationProblem, main.IntegerRepair and
main.compare_parents, so these names must stay in main.py. pickle does not
call __init__ when it loads an object, so an instance attribute that a new
version of iterationProblem sets in __init__ would be missing in an object
loaded from an old file.

These tests use the real pymoo 0.6 and a synthetic poolHandler (no
simulation, no pool) and write the files to tmp_path.
"""
import pickle
import sys

import numpy as np
import pytest

from fakes.eval_results import rows_to_results


# the problem with the satellite limit of the earlier runs (4 or 5
# constraints); see test_main.py for the problem without the limit
@pytest.fixture(autouse=True)
def _satellite_limit_60(monkeypatch):
    import config
    monkeypatch.setattr(config.settings.constraints, "max_satellites", 60)
    monkeypatch.setattr(config.settings.constraints, "max_apoapsis", None)


@pytest.fixture
def main_module(monkeypatch):
    pytest.importorskip("pymoo")
    sys.modules.pop("main", None)
    import main

    def synthetic_pool_handler(configs):
        # cheap analytic objectives of the design variables
        X = np.array(configs, dtype=float)
        a, e, i, aop, s, p, f = X.T
        gdop = 1.0 + a / 10000.0 + 4.0 * e + 0.01 * np.abs(i - 45.0)
        hdop = 0.5 + 0.5 * gdop + 0.1 * f
        deltav = 0.2 * e + 0.00001 * a
        return rows_to_results(
            np.column_stack([gdop, hdop, deltav, s * p]).tolist())

    def no_pool(*args, **kwargs):
        raise AssertionError("the real pool must not be used")

    monkeypatch.setattr(main, "poolHandler", synthetic_pool_handler)
    monkeypatch.setattr(main, "get_pool", no_pool)
    yield main
    sys.modules.pop("main", None)


class _RecordingUnpickler(pickle.Unpickler):
    """Records each (module, name) that the pickle refers to."""

    def __init__(self, handle):
        pickle.Unpickler.__init__(self, handle)
        self.names = set()

    def find_class(self, module, name):
        self.names.add((module, name))
        return pickle.Unpickler.find_class(self, module, name)


def _pickled_names(path):
    # a .npy file of an object array is a header and then one pickle
    with open(path, "rb") as handle:
        version = np.lib.format.read_magic(handle)
        if version == (1, 0):
            np.lib.format.read_array_header_1_0(handle)
        else:
            np.lib.format.read_array_header_2_0(handle)
        unpickler = _RecordingUnpickler(handle)
        unpickler.load()
    return unpickler.names


def test_save_load_and_continue(main_module, tmp_path):
    run = main_module.new_run()
    run.next()
    path = main_module.save_generation(run, str(tmp_path))
    assert path.endswith("evolution_1.npy")

    # the file names the classes of the module main, never of __main__
    names = _pickled_names(path)
    for name in ("iterationProblem", "IntegerRepair", "compare_parents"):
        assert ("main", name) in names
    assert not any(module == "__main__" for module, _ in names)

    loaded = main_module.load_run(path)
    assert type(loaded.problem) is main_module.iterationProblem
    assert main_module.completed_generations(loaded) == 1
    np.testing.assert_array_equal(loaded.pop.get("X"), run.pop.get("X"))

    # one more generation runs from the loaded file
    loaded.next()
    assert main_module.completed_generations(loaded) == 2
    X = loaded.pop.get("X")
    np.testing.assert_array_equal(X[:, 4:6], np.round(X[:, 4:6]))


def test_problem_without_a_satellite_limit_runs_saves_and_loads(
        main_module, monkeypatch, tmp_path):
    # constraints.max_satellites None (the default of config.yaml): the
    # problem has 3 constraints, and real pymoo runs, saves, loads and
    # continues it
    import config
    monkeypatch.setattr(config.settings.constraints, "max_satellites", None)
    run = main_module.new_run()
    assert run.problem.n_ieq_constr == 3
    run.next()
    assert run.pop.get("G").shape == (len(run.pop), 3)
    path = main_module.save_generation(run, str(tmp_path))
    loaded = main_module.load_run(path)
    assert loaded.problem.n_ieq_constr == 3
    loaded.next()
    assert main_module.completed_generations(loaded) == 2


def test_problem_with_the_default_constraints_runs_saves_and_loads(
        main_module, monkeypatch, tmp_path):
    # the defaults of config.yaml (no satellite limit, apoapsis 30000 km):
    # 4 constraints, and real pymoo runs, saves, loads and continues
    import config
    monkeypatch.setattr(config.settings.constraints, "max_satellites", None)
    monkeypatch.setattr(config.settings.constraints, "max_apoapsis", 30000.0)
    run = main_module.new_run()
    assert run.problem.n_ieq_constr == 4
    run.next()
    assert run.pop.get("G").shape == (len(run.pop), 4)
    path = main_module.save_generation(run, str(tmp_path))
    loaded = main_module.load_run(path)
    assert loaded.problem.n_ieq_constr == 4
    loaded.next()
    assert main_module.completed_generations(loaded) == 2


def test_iteration_problem_adds_no_instance_attributes(main_module):
    # an old file has only the attributes that pymoo's Problem sets, so
    # each new setting of iterationProblem must be a class attribute
    from pymoo.core.problem import Problem
    problem = main_module.iterationProblem()
    base = Problem(n_var=7, n_obj=4, n_ieq_constr=4, xl=problem.xl,
                   xu=problem.xu)
    assert set(vars(problem)) == set(vars(base))


def test_extras_and_records_survive_save_and_load(main_module, tmp_path):
    # the numeric out keys of _evaluate (evaluation.extras) are copied by
    # pymoo to each individual, are saved in the generation file and do
    # not stop a loaded run. The records get the generation number
    import json
    log = tmp_path / "evaluations.jsonl"
    main_module.set_evaluations_log(str(log))
    try:
        run = main_module.new_run()
        run.next()
        for key in ("outcome", "gap_fraction", "n_nan_dv"):
            assert run.pop.get(key).shape == (len(run.pop), )
        # every synthetic design is simulated and OK (0), also the
        # designs with more than 60 satellites
        X = run.pop.get("X")
        big = np.round(X[:, 4]) * np.round(X[:, 5]) > 60
        assert big.any()
        np.testing.assert_array_equal(run.pop.get("outcome"), 0.0)

        path = main_module.save_generation(run, str(tmp_path))
        loaded = main_module.load_run(path)
        np.testing.assert_array_equal(loaded.pop.get("outcome"),
                                      run.pop.get("outcome"))
        # dataPrep reads the file with the extras as before
        import dataPrep
        table = dataPrep.load_generations(str(tmp_path), first=1)
        assert len(table) > 0
        assert list(table.columns) == (dataPrep.X_COLUMNS +
                                       dataPrep.F_COLUMNS)
        loaded.next()
        assert main_module.completed_generations(loaded) == 2
        assert loaded.pop.get("outcome").shape == (len(loaded.pop), )
    finally:
        main_module.set_evaluations_log(None)

    records = [json.loads(line) for line in log.read_text().splitlines()]
    generations = [r["generation"] for r in records]
    # generation 1 is the first population, generation 2 its offspring
    assert generations.count(1) == run.pop_size
    assert set(generations) == {1, 2}
    assert all(len(r["x"]) == 7 for r in records)


def test_old_file_without_extras_still_continues(main_module, tmp_path):
    # a generation file of the code before the extras has individuals
    # without the keys and requires_kwargs False: the run continues, and
    # the records have no generation number
    run = main_module.new_run()
    run.next()
    run.problem.requires_kwargs = False
    for ind in list(run.pop) + list(run.opt):
        for key in ("outcome", "gap_fraction", "n_nan_dv"):
            ind.data.pop(key, None)
    path = main_module.save_generation(run, str(tmp_path))
    loaded = main_module.load_run(path)
    log = tmp_path / "evaluations.jsonl"
    main_module.set_evaluations_log(str(log))
    try:
        loaded.next()
    finally:
        main_module.set_evaluations_log(None)
    assert main_module.completed_generations(loaded) == 2
    records = log.read_text().splitlines()
    assert records and all('"generation": null' in r for r in records)


def test_coverage_gap_problem_runs_saves_and_loads(main_module, monkeypatch,
                                                  tmp_path):
    # constraints.max_coverage_gap set: the problem has 5 constraints, and
    # a generation runs, is saved, loads and continues with the real pymoo
    import config
    import evaluation

    monkeypatch.setattr(config.settings.constraints, "max_coverage_gap",
                        0.2)

    def gap_pool_handler(configs):
        # synthetic covered DOP and gap fraction: few satellites give more
        # gaps
        X = np.array(configs, dtype=float)
        results = []
        for a, e, i, aop, s, p, f in X:
            gaps = max(0.0, 0.6 - 0.01 * s * p)
            values = np.full(100, 1.0 + a / 20000.0 + e)
            values[:int(round(100 * gaps))] = np.nan
            stats = evaluation.covered_stats(values)
            results.append(evaluation.EvalResult(
                evaluation.Outcome.PARTIAL if gaps else evaluation.Outcome.OK,
                "coverage_gap" if gaps else "ok", int(s * p),
                gdop_3sigma=1.0e6, hdop_3sigma=1.0e6, mean_dv=0.01 * e,
                gap_fraction=evaluation.gap_fraction(values), gdop=stats,
                hdop=stats, completed_fraction=1.0))
        return results

    monkeypatch.setattr(main_module, "poolHandler", gap_pool_handler)
    run = main_module.new_run()
    assert run.problem.n_ieq_constr == 5
    run.next()
    G = run.pop.get("G")
    assert G.shape == (len(run.pop), 5)
    F = run.pop.get("F")
    # the covered DOP, not the legacy value 1e6
    assert (F[:, 0] < 10.0).all()
    # some designs violate only g5 (too many gaps), some are feasible
    assert (G[:, 4] > 0).any() and (G[:, 4] <= 0).any()

    path = main_module.save_generation(run, str(tmp_path))
    loaded = main_module.load_run(path)
    assert loaded.problem.n_ieq_constr == 5
    np.testing.assert_array_equal(loaded.pop.get("G"), G)
    loaded.next()
    assert main_module.completed_generations(loaded) == 2
    assert loaded.pop.get("G").shape[1] == 5


def test_termination_is_saved_and_continues_after_load(main_module,
                                                       tmp_path):
    # main.HypervolumeTermination is saved with each generation. It is a
    # class of the module main, it holds no file, and after a load its
    # history goes on with the next generation
    run = main_module.new_run()
    run.next()
    run.next()
    path = main_module.save_generation(run, str(tmp_path))
    names = _pickled_names(path)
    assert ("main", "HypervolumeTermination") in names
    assert not any(module == "__main__" for module, _ in names)

    loaded = main_module.load_run(path)
    assert type(loaded.termination) is main_module.HypervolumeTermination
    assert loaded.termination.history == run.termination.history
    assert [n for n, _ in loaded.termination.history] == [1, 2]
    loaded.next()
    assert [n for n, _ in loaded.termination.history] == [1, 2, 3]
    # the same front as the run that was not stopped
    run.next()
    assert loaded.termination.history == run.termination.history


def test_a_replaced_termination_takes_effect(main_module, tmp_path,
                                             monkeypatch):
    # --resume replaces algorithm.termination. pymoo reads it in
    # has_next() and updates it after each generation (advance), so the
    # new object stops the loaded run
    import config
    run = main_module.new_run()
    run.next()
    run.next()
    path = main_module.save_generation(run, str(tmp_path))
    monkeypatch.setattr(config.settings.optimiser.termination,
                        "min_generations", 2)
    monkeypatch.setattr(config.settings.optimiser.termination,
                        "max_generations", 3)
    loaded = main_module.load_run(path)
    old = loaded.termination
    new = main_module.replace_termination(loaded)
    assert loaded.termination is new and new is not old
    assert loaded.has_next()
    loaded.next()
    assert [n for n, _ in new.history] == [1, 2, 3]
    assert old.history == run.termination.history
    assert not loaded.has_next()
    assert new.reason == "max_generations: 3 generations"
    # a resume of the stopped run stops at once
    path = main_module.save_generation(loaded, str(tmp_path))
    again = main_module.load_run(path)
    main_module.replace_termination(again)
    assert not again.has_next()
