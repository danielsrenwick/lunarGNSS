"""Tests of main.py with a fake pymoo and a fake pool (no JVM, no workers).

main.py is imported again for each test, after the fake pymoo modules are
in sys.modules, because iterationProblem is a subclass of pymoo's Problem.
The tests at the end use the real pymoo 0.6 (they are skipped when it is not
installed), with a fake simulation. All designs and results are synthetic.
"""
import json
import os
import pickle
import subprocess
import sys
import types

import numpy as np
import pytest
import yaml

from fakes import fake_pymoo
from fakes.eval_results import bug, failed, ok, rows_to_results

import config
import evaluation

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TESTS = os.path.dirname(os.path.abspath(__file__))


# Most tests here check the problem of the earlier runs: the satellite
# limit of 60 (constraint g1 = satellites - 60) and no apoapsis limit. The
# tests of the problem without the satellite limit or with the apoapsis
# limit of config.yaml (30000 km) set them themselves.
@pytest.fixture(autouse=True)
def _satellite_limit_60(monkeypatch):
    monkeypatch.setattr(config.settings.constraints, "max_satellites", 60)
    monkeypatch.setattr(config.settings.constraints, "max_apoapsis", None)


class FakePool(object):
    """A fake workers.SupervisedPool: runs imap in this process and records
    how it was made and used."""

    def __init__(self, context, processes, initializer=None,
                 maxtasksperchild=None, retries=None, timeout=None,
                 on_failure=None, log=None):
        self.context = context
        self.processes = processes
        self.initializer = initializer
        self.maxtasksperchild = maxtasksperchild
        self.retries = retries
        self.timeout = timeout
        self.on_failure = on_failure
        self.log = log
        context.pools.append(self)
        self.imap_calls = 0
        self.terminated = False
        self.joined = False

    def imap(self, func, iterable, chunksize=1, labels=None):
        self.labels = labels
        self.imap_calls += 1
        return (func(item) for item in iterable)

    def terminate(self):
        self.terminated = True

    def join(self):
        self.joined = True


class FakeContext(object):
    def __init__(self, method):
        self.method = method
        self.pools = []


@pytest.fixture
def main(monkeypatch):
    fake_pymoo.install_optimiser(monkeypatch)
    sys.modules.pop("main", None)
    import main as module

    contexts = []

    def get_context(method):
        context = FakeContext(method)
        contexts.append(context)
        return context

    registered = []
    checks = []
    monkeypatch.setattr(module, "get_context", get_context)
    monkeypatch.setattr(module.workers, "SupervisedPool", FakePool)
    monkeypatch.setattr(module, "atexit",
                        types.SimpleNamespace(register=registered.append))
    monkeypatch.setattr(module.orekit_setup, "check_data_files",
                        lambda **paths: checks.append(paths))
    # a test that runs designs without its own fake simulation must not
    # run the real simulation (analyses() would hide its errors)
    real_simulations = []
    monkeypatch.setattr(module.analysis, "designEvaluation",
                        lambda *args: real_simulations.append(args))
    module._test_contexts = contexts
    module._test_registered = registered
    module._test_checks = checks
    yield module
    module._pool = None
    sys.modules.pop("main", None)
    assert real_simulations == [], "the real simulation was called"


def fake_results(value=1.0):
    """A fake analysis.designEvaluation that returns synthetic results."""
    calls = []

    def analysis_fn(design, stepSize, points):
        calls.append((list(design), stepSize, points))
        s, p = int(round(design[4])), int(round(design[5]))
        return ok(2.0 * value, value, 0.01 * value, s * p)

    return analysis_fn, calls


# ---------------------------------------------------------------------------
# import
# ---------------------------------------------------------------------------
def test_names_used_by_saved_generations_exist(main):
    assert isinstance(main.iterationProblem, type)
    assert callable(main.poolHandler)
    assert issubclass(main.iterationProblem, fake_pymoo.Problem)
    assert issubclass(main.HypervolumeTermination, fake_pymoo.Termination)
    assert main.HypervolumeTermination.__module__ == "main"


def test_import_starts_no_jvm_and_no_pool():
    """Importing main.py must not start a JVM (P3, M7)."""
    code = (
        "import sys\n"
        "sys.path[:0] = [%r, %r]\n"
        "from fakes import fake_pymoo\n"
        "sys.modules.update(fake_pymoo.build_optimiser_modules())\n"
        "import main\n"
        "java = [m for m in sys.modules if m == 'orekit' or "
        "m.startswith(('org.', 'java'))]\n"
        "print(java, main._pool)\n" % (REPO, TESTS))
    output = subprocess.check_output([sys.executable, "-c", code], cwd=REPO)
    assert output.decode().strip() == "[] None"


def test_no_unused_imports_or_module_level_jvm():
    """M5 and P3: the old unused imports and initVM() are gone."""
    with open(os.path.join(REPO, "main.py")) as handle:
        source = handle.read()
    # (import time is used again, by the clock of HypervolumeTermination)
    for text in ("import random", "from itertools",
                 "import pandas", "initVM", "setup_orekit_curdir",
                 "from numpy import array"):
        assert text not in source


# ---------------------------------------------------------------------------
# iterationProblem
# ---------------------------------------------------------------------------
def test_problem_bounds_unchanged(main):
    problem = main.iterationProblem()
    assert (problem.n_var, problem.n_obj, problem.n_ieq_constr) == (7, 4, 4)
    assert (problem.n_eq_constr, problem.n_constr) == (0, 4)
    # the pymoo 0.4 keyword n_constr is not used any more
    assert "n_constr" not in problem.data
    # s and p (columns 4 and 5) have bounds 0.5 wider than [3, 12], as the
    # integer operators of pymoo 0.4 used; IntegerRepair limits them again
    np.testing.assert_array_equal(problem.xl,
                                  [3500.0, 0.0, 0.0, 0.0, 2.5, 2.5, 0])
    np.testing.assert_array_equal(problem.xu,
                                  [22000.0, 0.5, 90.0, 360.0, 12.5, 12.5, 1])


def test_constraints_use_config(main, monkeypatch):
    # results of the four designs; every design is simulated, also the
    # second one with 70 satellites (no design is skipped)
    c = config.settings.constraints
    results = [[3.0, 2.0, 0.5, 20], [4.0, 1.0, 0.25, 70],
               [12.0, 11.0, 30.0, 50]]
    seen = []

    def pool_handler(x):
        seen.append(np.array(x))
        return rows_to_results(results) + [failed(9)]

    monkeypatch.setattr(main, "poolHandler", pool_handler)
    x = np.array([[8000.0, 0.1, 50.0, 0.0, 4, 5, 0.5],
                  [8000.0, 0.1, 50.0, 0.0, 7, 10, 0.5],
                  [8000.0, 0.1, 50.0, 0.0, 5, 10, 0.5],
                  [8000.0, 0.1, 50.0, 0.0, 3.0000001, 2.9999999, 0.5]])

    out = main.iterationProblem().evaluate(x, return_as_dictionary=True)
    assert len(seen) == 1
    np.testing.assert_array_equal(seen[0], x)
    np.testing.assert_array_equal(
        out["F"], np.array(results + [[c.penalty] * 4], dtype=float))
    G = out["G"]
    assert G.shape == (4, 4)
    np.testing.assert_allclose(G[:, 0], [20 - c.max_satellites,
                                         70 - c.max_satellites,
                                         50 - c.max_satellites,
                                         9 - c.max_satellites])
    np.testing.assert_allclose(G[:, 1], [3.0 - c.max_gdop, 4.0 - c.max_gdop,
                                         12.0 - c.max_gdop,
                                         c.penalty - c.max_gdop])
    np.testing.assert_allclose(G[:, 2], [2.0 - c.max_hdop, 1.0 - c.max_hdop,
                                         11.0 - c.max_hdop,
                                         c.penalty - c.max_hdop])
    np.testing.assert_allclose(G[:, 3], [0.5 - c.max_dv_per_year, 0.25 - c.max_dv_per_year,
                                         30.0 - c.max_dv_per_year,
                                         c.penalty - c.max_dv_per_year])
    # feasible, infeasible (only g1), infeasible, infeasible
    assert np.all(G[0] <= 0)
    assert G[1, 0] > 0 and np.all(G[1, 1:] < 0)
    assert np.all(G[2, 1:] > 0)


def test_designs_with_too_many_satellites_are_simulated(main, monkeypatch):
    # the user's decision: a design with more than max_satellites
    # satellites is simulated and keeps its measured objectives; only g1
    # is violated
    c = config.settings.constraints
    seen = []

    def pool_handler(x):
        seen.append(np.array(x))
        return [ok(2.0, 1.5, 0.01, 70), ok(1.8, 1.2, 0.02, 100)]

    monkeypatch.setattr(main, "poolHandler", pool_handler)
    x = np.array([[8000.0, 0.1, 50.0, 0.0, 7, 10, 0.5],
                  [8000.0, 0.1, 50.0, 0.0, 10, 10, 0.5]])
    out = main.iterationProblem().evaluate(x, return_as_dictionary=True)
    np.testing.assert_array_equal(seen[0], x)
    np.testing.assert_array_equal(out["F"], [[2.0, 1.5, 0.01, 70],
                                             [1.8, 1.2, 0.02, 100]])
    np.testing.assert_allclose(
        out["G"], [[70 - c.max_satellites, 2.0 - c.max_gdop,
                    1.5 - c.max_hdop, 0.01 - c.max_dv_per_year],
                   [100 - c.max_satellites, 1.8 - c.max_gdop,
                    1.2 - c.max_hdop, 0.02 - c.max_dv_per_year]])
    np.testing.assert_array_equal(out["outcome"], [0.0, 0.0])


def test_an_empty_batch_simulates_nothing(main, monkeypatch):
    def no_pool(x):
        raise AssertionError("no design must be simulated")

    monkeypatch.setattr(main, "poolHandler", no_pool)
    out = {}
    main.iterationProblem()._evaluate(np.zeros((0, 7)), out)
    assert out["F"].shape == (0, 4) and out["G"].shape == (0, 4)


def test_coverage_gap_setting_adds_the_fifth_constraint(main, monkeypatch):
    c = config.settings.constraints
    assert c.max_coverage_gap is None
    assert main.iterationProblem().n_ieq_constr == 4

    monkeypatch.setattr(c, "max_coverage_gap", 0.1)
    problem = main.iterationProblem()
    assert (problem.n_obj, problem.n_ieq_constr) == (4, 5)
    gdop = np.linspace(1.0, 3.0, 20)
    gdop[:5] = np.nan
    stats = main.evaluation.covered_stats(gdop)
    monkeypatch.setattr(main, "poolHandler", lambda x: [
        ok(500.0, 400.0, 0.5, 20, gap_fraction=0.25, gdop=stats,
           hdop=stats, outcome=evaluation.Outcome.PARTIAL,
           reason="coverage_gap"),
        failed(9)])
    x = np.array([[8000.0, 0.1, 50.0, 0.0, 4, 5, 0.5],
                  [8000.0, 0.1, 50.0, 0.0, 3, 3, 0.5]])
    out = problem.evaluate(x, return_as_dictionary=True)
    assert out["G"].shape == (2, 5)
    # the covered DOP, not the legacy 3 sigma value with the gaps
    assert out["F"][0, :2].tolist() == [stats.mean_3std] * 2
    np.testing.assert_allclose(out["G"][:, 4], [0.25 - 0.1, 1.0 - 0.1])


def test_a_changed_coverage_gap_setting_is_refused(main, monkeypatch):
    # the number of constraints is fixed when the run starts; G with
    # another number of columns would break pymoo. It is refused before
    # any design is simulated
    problem = main.iterationProblem()
    monkeypatch.setattr(config.settings.constraints, "max_coverage_gap",
                        0.1)

    def no_pool(x):
        raise AssertionError("no design must be simulated")

    monkeypatch.setattr(main, "poolHandler", no_pool)
    out = {}
    with pytest.raises(main.ConstraintCountError, match="started with 4"):
        problem._evaluate(np.array([[8000.0, 0.1, 50.0, 0.0, 4, 5, 0.5]]),
                          out)
    assert out == {}
    assert issubclass(main.ConstraintCountError, ValueError)


def test_design_at_the_satellite_limit_is_simulated(main, monkeypatch):
    seen = []

    def pool_handler(x):
        seen.append(np.array(x))
        return [ok(3.0, 2.0, 0.5, 60)]

    monkeypatch.setattr(main, "poolHandler", pool_handler)
    x = np.array([[8000.0, 0.1, 50.0, 0.0, 6, 10, 0.5]])
    F, G = main.iterationProblem().evaluate(x)
    assert len(seen) == 1
    np.testing.assert_allclose(G[0], [0.0, 3.0 - config.settings.constraints.max_gdop,
                                      2.0 - config.settings.constraints.max_hdop,
                                      0.5 - config.settings.constraints.max_dv_per_year])


def test_constraints_follow_changed_settings(main, monkeypatch):
    monkeypatch.setattr(main, "poolHandler",
                        lambda x: [ok(3.0, 2.0, 0.5, 20)])
    monkeypatch.setattr(config.settings.constraints, "max_gdop", 2.5)
    monkeypatch.setattr(config.settings.constraints, "max_hdop", 1.0)
    monkeypatch.setattr(config.settings.constraints, "max_dv_per_year", 0.1)
    monkeypatch.setattr(config.settings.constraints, "max_satellites", 30)
    x = np.array([[8000.0, 0.1, 50.0, 0.0, 4, 5, 0.5]])
    F, G = main.iterationProblem().evaluate(x)
    np.testing.assert_allclose(G[0], [-10.0, 0.5, 1.0, 0.4])

    # with a lower limit the same design is still simulated; only g1
    # changes
    monkeypatch.setattr(config.settings.constraints, "max_satellites", 10)
    F, G = main.iterationProblem().evaluate(x)
    np.testing.assert_allclose(G[0], [10.0, 0.5, 1.0, 0.4])


# ---------------------------------------------------------------------------
# analyses and the pool
# ---------------------------------------------------------------------------
def test_analyses_uses_step_size_and_points(main, monkeypatch):
    fn, calls = fake_results()
    monkeypatch.setattr(main.analysis, "designEvaluation", fn)
    monkeypatch.setattr(config.settings.simulation, "step_size", 450.0)
    monkeypatch.setattr(config.settings.simulation, "points", 123)
    design = [8000.0, 0.1, 50.0, 0.0, 4, 5, 0.5]
    result = main.analyses(design)
    assert evaluation.legacy_values(result, 1.0e6) == [2.0, 1.0, 0.01, 20]
    assert calls == [(design, 450.0, 123)]


def test_analyses_gives_a_bug_on_a_python_error(main, monkeypatch, capsys):
    # a Python exception is a bug in the program: the worker catches it
    # (so the pool survives) and returns a BUG record with the traceback
    def broken(design, stepSize, points):
        raise ValueError("synthetic failure")

    monkeypatch.setattr(main.analysis, "designEvaluation", broken)
    result = main.analyses([1, 2, 3, 4, 5, 6, 7])
    assert result.outcome == evaluation.Outcome.BUG
    assert result.reason == "bug" and result.t == 30
    assert result.message.startswith("Traceback (most recent call last)")
    assert "ValueError: synthetic failure" in result.message
    assert "synthetic failure" in capsys.readouterr().err
    # the record goes back through the pool, so it must pickle
    copy = pickle.loads(pickle.dumps(result))
    assert (copy.outcome, copy.t, copy.message) == (result.outcome, 30,
                                                    result.message)


def test_analyses_gives_a_propagation_failure_on_a_java_error(
        main, monkeypatch, capsys):
    # a Java exception outside the propagation loop (for example while the
    # propagators are built) is a failure of the design, not a bug
    from fakes.fake_orekit import JException
    monkeypatch.setitem(sys.modules, "jpype",
                        types.SimpleNamespace(JException=JException))

    def broken(design, stepSize, points):
        raise JException("synthetic Java failure")

    monkeypatch.setattr(main.analysis, "designEvaluation", broken)
    result = main.analyses([8000.0, 0.1, 50.0, 0.0, 4, 5, 0.5])
    assert result.outcome == evaluation.Outcome.PROPAGATION_FAILED
    assert result.reason == "orekit_error" and result.t == 20
    assert result.message == "JException: synthetic Java failure"
    capsys.readouterr()


def test_pool_created_once_with_initializer_and_reused(main, monkeypatch):
    fn, calls = fake_results()
    monkeypatch.setattr(main.analysis, "designEvaluation", fn)
    designs = np.array([[8000.0, 0.1, 50.0, 0.0, 4, 5, 0.5],
                        [9000.0, 0.2, 60.0, 10.0, 3, 3, 0.1]])

    first = main.poolHandler(designs)
    second = main.poolHandler(designs)

    for results in (first, second):
        assert [evaluation.legacy_values(r, 1.0e6) for r in results] == [
            [2.0, 1.0, 0.01, 20], [2.0, 1.0, 0.01, 9]]
    assert len(calls) == 4
    # one pool for all generations (P3)
    pools = [pool for c in main._test_contexts for pool in c.pools]
    assert len(pools) == 1
    pool = pools[0]
    assert pool.imap_calls == 2
    assert pool.processes == config.settings.parallel.cpus
    assert pool.initializer is main.orekit_setup.init_orekit
    assert pool.maxtasksperchild == config.settings.parallel.max_tasks_per_child
    assert pool.retries == config.settings.parallel.retries
    assert pool.on_failure is main.worker_failure
    assert pool.log is main.pool_log
    assert pool.context is main._test_contexts[0]
    assert main._test_contexts[0].method in ("forkserver", "spawn")
    # the data files are checked before any worker starts
    # with the paths of the settings, passed explicitly
    assert main._test_checks == [{
        "data_file": config.settings.orekit.data_file,
        "gravity_dir": config.settings.gravity.data_dir,
        "file_pattern": config.settings.gravity.file_pattern,
        "source": config.settings.source}]
    # the pool is closed when Python exits
    assert main._test_registered == [main.close_pool]


def test_largest_designs_are_simulated_first(main, monkeypatch):
    fn, calls = fake_results()
    monkeypatch.setattr(main.analysis, "designEvaluation", fn)
    # 9, 20, 36, 20 and 12 satellites
    designs = np.array([[8000.0, 0.1, 50.0, 0.0, 3, 3, 0.1],
                        [8100.0, 0.1, 50.0, 0.0, 4, 5, 0.2],
                        [8200.0, 0.1, 50.0, 0.0, 6, 6, 0.3],
                        [8300.0, 0.1, 50.0, 0.0, 5, 4, 0.4],
                        [8400.0, 0.1, 50.0, 0.0, 3, 4, 0.5]])
    results = main.poolHandler(designs)
    # the simulation order: most satellites first, ties in their old order
    assert [c[0][0] for c in calls] == [8200.0, 8100.0, 8300.0, 8400.0,
                                       8000.0]
    # the results are in the order of the designs
    assert [r.t for r in results] == [9, 20, 36, 20, 12]
    # the log lines of the pool name each design by its row
    pool, = [pool for c in main._test_contexts for pool in c.pools]
    assert pool.labels == ["2 (36 satellites)", "1 (20 satellites)",
                           "3 (20 satellites)", "4 (12 satellites)",
                           "0 (9 satellites)"]


def test_simulation_order(main):
    designs = [[0, 0, 0, 0, 3, 3, 0], [0, 0, 0, 0, 10, 6, 0],
               [0, 0, 0, 0, 2.9999999, 3.0000001, 0], [0, 0, 0, 0, 4, 4, 0]]
    assert main.simulation_order(designs).tolist() == [1, 3, 0, 2]
    assert main.simulation_order(np.zeros((0, 7))).tolist() == []


def test_pool_size_from_argument_and_close(main, monkeypatch):
    monkeypatch.setattr(config.settings.parallel, "max_tasks_per_child", 7)
    pool = main.get_pool(3)
    assert main.get_pool(5) is pool
    assert pool.processes == 3
    assert pool.maxtasksperchild == 7

    main.close_pool()
    assert pool.terminated and pool.joined
    assert main._pool is None
    # a second close does nothing
    main.close_pool()


def test_pool_timeout_in_seconds(main, monkeypatch):
    monkeypatch.setattr(config.settings.parallel, "timeout_minutes", None)
    assert main.get_pool(2).timeout is None
    main.close_pool()
    monkeypatch.setattr(config.settings.parallel, "timeout_minutes", 2.5)
    monkeypatch.setattr(config.settings.parallel, "retries", 0)
    pool = main.get_pool(2)
    assert pool.timeout == 150.0 and pool.retries == 0


def test_worker_failure_is_an_infeasible_failed_design(main):
    result = main.worker_failure([8000.0, 0.1, 50.0, 0.0, 4, 5, 0.5],
                                 "the worker stopped (signal SIGSEGV), 3 times")
    assert result.outcome == evaluation.Outcome.PROPAGATION_FAILED
    assert result.reason == "worker_crash" and result.t == 20
    assert result.message == "the worker stopped (signal SIGSEGV), 3 times"
    assert evaluation.outcome_bucket(result.outcome, result.reason) == "failed"
    # the design gets the penalty values, as each other failed design
    assert evaluation.legacy_values(result, 1.0e6) == [1.0e6] * 4


def test_pool_log_writes_to_stderr(main, capsys):
    main.pool_log("design 3: the worker stopped (signal SIGSEGV)")
    assert "design 3: the worker stopped" in capsys.readouterr().err


def test_forkserver_preferred(main, monkeypatch):
    monkeypatch.setattr(main.multiprocessing, "get_all_start_methods",
                        lambda: ["fork", "spawn", "forkserver"])
    assert main._pool_context().method == "forkserver"
    monkeypatch.setattr(main.multiprocessing, "get_all_start_methods",
                        lambda: ["spawn"])
    assert main._pool_context().method == "spawn"


# ---------------------------------------------------------------------------
# command line
# ---------------------------------------------------------------------------
def test_parse_args_defaults(main):
    args = main.parse_args([])
    assert args.resume is None
    assert args.generations_dir == config.settings.optimiser.generations_dir
    assert args.cpus == config.settings.parallel.cpus


def test_parse_args_loads_the_config_option(main, tmp_path, monkeypatch):
    import yaml
    saved = {name: getattr(config.settings, name)
             for name in config.Settings.model_fields}
    monkeypatch.delenv(config.CONFIG_ENV, raising=False)
    data = yaml.safe_load(open(config.DEFAULT_CONFIG_FILE, encoding="utf-8"))
    data["parallel"]["cpus"] = 3
    data["optimiser"]["generations_dir"] = "runs"
    data["optimiser"]["population_size"] = 40
    path = tmp_path / "small.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    try:
        args = main.parse_args(["--config", str(path), "--resume", "x.npy"])
        assert args.config == str(path)
        assert args.resume == "x.npy"
        # the defaults come from the file given with --config
        assert args.cpus == 3
        assert args.generations_dir == str(tmp_path / "runs")
        assert config.settings.optimiser.population_size == 40
        # the worker processes read the same file
        assert os.environ[config.CONFIG_ENV] == str(path)
        # an option on the command line still wins
        assert main.parse_args(["--config", str(path), "--cpus", "5"]).cpus == 5
    finally:
        for name, value in saved.items():
            setattr(config.settings, name, value)


def test_problem_and_repair_follow_the_bounds_in_the_settings(main,
                                                              monkeypatch):
    bounds = config.settings.optimiser.bounds
    monkeypatch.setattr(bounds, "a", (6000.0, 20000.0))
    monkeypatch.setattr(bounds, "s", (2, 5))
    problem = main.iterationProblem()
    assert problem.xl[0] == 6000.0 and problem.xu[0] == 20000.0
    assert problem.xl[4] == 1.5 and problem.xu[4] == 5.5
    X = np.array([[8000.0, 0.1, 50.0, 0.0, 1.6, 9.9, 0.5],
                  [8000.0, 0.1, 50.0, 0.0, 5.4, 2.6, 0.5]])
    repaired = main.IntegerRepair()._do(problem, X)
    np.testing.assert_array_equal(repaired[:, 4:6], [[2, 10], [5, 3]])


def test_parse_args_options(main):
    args = main.parse_args(
        ["--resume", "gens/evolution_4.npy", "--generations-dir", "out",
         "--cpus", "3"])
    assert args.resume == "gens/evolution_4.npy"
    assert args.generations_dir == "out"
    assert args.cpus == 3


@pytest.mark.parametrize("value", ["0", "-2", "two"])
def test_parse_args_rejects_bad_cpus(main, value, capsys):
    with pytest.raises(SystemExit):
        main.parse_args(["--cpus", value])


# ---------------------------------------------------------------------------
# the optimisation loop
# ---------------------------------------------------------------------------
def test_algorithm_settings_unchanged(main):
    algorithm = main.build_algorithm()
    assert isinstance(algorithm, fake_pymoo.FakeCTAEA)
    assert algorithm.ref_dirs.name == "energy"
    assert algorithm.ref_dirs.args == (4, 200)
    assert algorithm.ref_dirs.kwargs == {"seed": 1}
    assert algorithm.ref_dirs.shape == (200, 4)
    assert algorithm.pop_size == 200
    assert algorithm.eliminate_duplicates is True

    assert isinstance(algorithm.sampling, fake_pymoo.FloatRandomSampling)

    crossover = algorithm.crossover
    assert isinstance(crossover, fake_pymoo.SBX)
    assert (crossover.prob, crossover.eta, crossover.n_offsprings) == (
        0.9, 5.0, 2)
    # the other SBX values keep the pymoo defaults (the same as pymoo 0.4)
    assert (crossover.prob_var, crossover.prob_exch, crossover.prob_bin) == (
        0.5, 1.0, 0.5)

    mutation = algorithm.mutation
    assert isinstance(mutation, fake_pymoo.PM)
    assert (mutation.prob, mutation.eta) == (1.0, 10.0)
    # per-variable probability: the pymoo default 1 / n_var
    assert mutation.prob_var is None

    assert isinstance(algorithm.repair, main.IntegerRepair)
    assert isinstance(algorithm.selection, fake_pymoo.RestrictedMating)
    assert algorithm.selection.func_comp is main.compare_parents
    assert algorithm.selection.pressure == 2


def test_termination_settings(main):
    termination = main.build_termination()
    assert isinstance(termination, main.HypervolumeTermination)
    assert isinstance(termination, fake_pymoo.Termination)
    assert (termination.min_generations, termination.window,
            termination.hv_tol, termination.max_generations,
            termination.max_hours) == (30, 20, 0.005, 300, None)
    # the box: 0 to the limits of config.yaml, and T from 3 * 3 to the
    # satellite limit (60 here, set by the fixture _satellite_limit_60)
    np.testing.assert_array_equal(termination.lower, [0, 0, 0, 9])
    np.testing.assert_array_equal(termination.upper, [10, 4, 1.5, 60])
    assert termination.history == [] and termination.perc == 0.0


def test_new_run_setup(main):
    run = main.new_run()
    # optimiser.seed of config.yaml
    assert run.seed == config.settings.optimiser.seed == 2
    assert isinstance(run.problem, main.iterationProblem)
    assert isinstance(run.termination, main.HypervolumeTermination)
    assert run.n_gen is None
    assert main.completed_generations(run) == 0


def test_new_run_takes_the_seed_from_the_settings(main, monkeypatch):
    monkeypatch.setattr(config.settings.optimiser, "seed", 7)
    assert main.new_run().seed == 7


def test_integer_repair_rounds_only_s_and_p(main):
    X = np.array([[5000.4, 0.26, 10.5, 359.6, 3.4, 9.6, 0.5],
                  [49999.9, 0.01, 0.4, 0.5, 4.5, 5.5, 0.49]])
    original = X.copy()
    problem = main.iterationProblem()
    pop = fake_pymoo.FakePopulation.new(X)

    repaired = main.IntegerRepair()(problem, pop).get("X")

    assert repaired.dtype == np.float64
    # rounded half up (4.5 -> 5, where np.round gives 4)
    np.testing.assert_array_equal(repaired[:, [4, 5]],
                                  [[3.0, 10.0], [5.0, 6.0]])
    # the other variables are not changed
    np.testing.assert_array_equal(repaired[:, [0, 1, 2, 3, 6]],
                                  original[:, [0, 1, 2, 3, 6]])
    # the array given to the repair is not changed
    np.testing.assert_array_equal(X, original)
    assert main.INTEGER_VARIABLES == [4, 5]


def test_compare_parents_calls_the_ctaea_tournament(main):
    calls = fake_pymoo.comp_by_cv_dom_then_random.calls
    del calls[:]
    pop, P, rng = object(), np.array([[3, 1], [0, 2]]), object()
    S = main.compare_parents(pop, P, random_state=rng, algorithm="a")
    np.testing.assert_array_equal(S, [[3], [0]])
    assert calls == [(pop, P, rng, {"algorithm": "a"})]


def test_compare_parents_and_repair_can_be_pickled(main):
    assert pickle.loads(pickle.dumps(main.compare_parents)) is (
        main.compare_parents)
    assert type(pickle.loads(pickle.dumps(main.IntegerRepair()))) is (
        main.IntegerRepair)


def test_completed_generations_follows_pymoo_06_n_gen(main):
    run = types.SimpleNamespace(n_gen=None)
    assert main.completed_generations(run) == 0
    # pymoo 0.6: after the first generation n_gen is 2
    run.n_gen = 2
    assert main.completed_generations(run) == 1
    run.n_gen = 121
    assert main.completed_generations(run) == 120


def large_designs(calls):
    """The number of simulated designs with more than max_satellites
    satellites (they are simulated like any other)."""
    limit = config.settings.constraints.max_satellites
    return sum(1 for design, _, _ in calls if design[4] * design[5] > limit)


def test_main_creates_generations_dir_and_saves(main, monkeypatch, tmp_path):
    fn, calls = fake_results()
    monkeypatch.setattr(main.analysis, "designEvaluation", fn)
    target = tmp_path / "does" / "not" / "exist"

    run = main.main(["--generations-dir", str(target), "--cpus", "2"])

    # F9: the folder is made, and one file per generation is saved
    assert sorted(os.listdir(str(target))) == [
        "evaluations.jsonl", "evolution_1.npy", "evolution_2.npy",
        "progress.jsonl", "settings.yaml"
    ]
    # one record for each evaluated design
    with open(os.path.join(str(target), "evaluations.jsonl")) as handle:
        records = [json.loads(line) for line in handle]
    assert len(records) == 2 * run.pop_size
    assert {r["outcome"] for r in records} == {"OK"}
    # main() sets the file only for the run
    assert main._evaluationsLog is None
    assert main.completed_generations(run) == 2
    assert run.n_gen == 3
    # every design of both generations was simulated through the pool,
    # also the designs with more than max_satellites satellites
    assert len(calls) == 2 * run.pop_size
    assert large_designs(calls) > 0
    # the repair rounded s and p before the simulation
    for design, _, _ in calls:
        assert design[4] == round(design[4]) and design[5] == round(design[5])
    pools = [pool for c in main._test_contexts for pool in c.pools]
    assert len(pools) == 1 and pools[0].processes == 2
    # the pool is stopped at the end of the run
    assert pools[0].terminated and main._pool is None

    saved, = np.load(str(target / "evolution_2.npy"),
                     allow_pickle=True).flatten()
    assert saved.n_gen == 3
    assert isinstance(saved.problem, main.iterationProblem)
    np.testing.assert_array_equal(saved.F, run.F)


def test_main_prints_completed_generations(main, monkeypatch, tmp_path,
                                           capsys):
    fn, _ = fake_results()
    monkeypatch.setattr(main.analysis, "designEvaluation", fn)
    main.main(["--generations-dir", str(tmp_path)])
    lines = [line.strip() for line in capsys.readouterr().out.splitlines()
             if line.strip()]
    # each generation prints its summary (main.format_summary), and no
    # bare number of the generation follows it
    heads = [line for line in lines if line.startswith("\u2500\u2500")]
    assert [line.split()[1:3] for line in heads] == [["generation", "1"],
                                                     ["generation", "2"]]
    assert not any(line.isdigit() for line in lines)
    labels = [line.split()[0] for line in lines if line not in heads]
    assert labels == ["hypervolume", "feasible", "best", "outcomes",
                      "stop"] * 2
    # the fake designs are all OK: the outcome line counts them
    outcomes = [line for line in lines if line.startswith("outcomes")]
    assert outcomes[0].split()[1:3] == ["ok", str(
        config.settings.optimiser.population_size)]


def test_main_existing_dir_is_kept(main, monkeypatch, tmp_path):
    fn, _ = fake_results()
    monkeypatch.setattr(main.analysis, "designEvaluation", fn)
    (tmp_path / "keep.txt").write_text("synthetic")
    main.main(["--generations-dir", str(tmp_path)])
    assert (tmp_path / "keep.txt").exists()
    assert (tmp_path / "evolution_2.npy").exists()


def test_main_resume(main, monkeypatch, tmp_path):
    fn, calls = fake_results()
    monkeypatch.setattr(main.analysis, "designEvaluation", fn)

    run = main.new_run()
    run.max_gen = 4
    run.next()
    run.next()
    path = main.save_generation(run, str(tmp_path))
    assert os.path.basename(path) == "evolution_2.npy"
    del calls[:]

    out = tmp_path / "resumed"
    resumed = main.main(["--resume", path, "--generations-dir", str(out)])
    assert main.completed_generations(resumed) == 4
    # the generation file has no stored settings (as in a run from before
    # the settings were stored), so none is copied
    assert sorted(os.listdir(str(out))) == [
        "evaluations.jsonl", "evolution_3.npy", "evolution_4.npy",
        "progress.jsonl"
    ]
    # main() asks pymoo for the algorithm also in a resumed run, so the
    # records have the generation number
    assert resumed.problem.requires_kwargs is True
    assert len(calls) == 2 * run.pop_size


def write_pymoo04_file(path, monkeypatch):
    """Writes a synthetic generation file that refers to a pymoo 0.4 class
    (pymoo.algorithms.ctaea.CTAEA), as the files in generationsOld/ do.

    The module exists only while the file is written; pymoo 0.6 does not
    have it.
    """
    old = types.ModuleType("pymoo.algorithms.ctaea")

    class CTAEA(object):
        pass

    CTAEA.__module__ = "pymoo.algorithms.ctaea"
    CTAEA.__qualname__ = "CTAEA"
    old.CTAEA = CTAEA
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, "pymoo.algorithms.ctaea", old)
        run = CTAEA()
        run.n_gen = 5
        np.save(path, run)
    with open(path, "rb") as handle:
        assert b"pymoo.algorithms.ctaea" in handle.read()


def test_load_run_rejects_pymoo04_file(main, tmp_path, monkeypatch):
    import dataPrep
    path = str(tmp_path / "evolution_5.npy")
    write_pymoo04_file(path, monkeypatch)
    with pytest.raises(dataPrep.Pymoo04FileError,
                       match="written by pymoo 0.4.*again") as info:
        main.load_run(path)
    assert path in str(info.value)
    assert isinstance(info.value.__cause__, ModuleNotFoundError)


def test_resume_from_pymoo04_file_fails_before_the_pool(main, tmp_path,
                                                        monkeypatch):
    import dataPrep
    path = str(tmp_path / "evolution_5.npy")
    write_pymoo04_file(path, monkeypatch)
    with pytest.raises(dataPrep.Pymoo04FileError):
        main.main(["--resume", path, "--generations-dir", str(tmp_path)])
    assert main._test_contexts == []


def test_load_run_reads_new_file(main, tmp_path, monkeypatch):
    fn, _ = fake_results()
    monkeypatch.setattr(main.analysis, "designEvaluation", fn)
    run = main.new_run()
    run.next()
    path = main.save_generation(run, str(tmp_path))
    loaded = main.load_run(path)
    assert type(loaded.problem) is main.iterationProblem
    assert loaded.n_gen == run.n_gen == 2
    np.testing.assert_array_equal(loaded.X, run.X)


def test_load_run_has_no_class_switch(main):
    """The pymoo 0.4 compatibility code (__class__ switch) is removed."""
    with open(os.path.join(REPO, "main.py")) as handle:
        source = handle.read()
    assert "__class__" not in source
    assert "pymoo.model" not in source
    assert "pymoo.factory" not in source


def test_saved_generation_refers_to_module_main(main, tmp_path):
    """New files must name main.iterationProblem, not __main__."""
    run = main.new_run()
    path = main.save_generation(run, str(tmp_path))
    assert os.path.basename(path) == "evolution_0.npy"
    with open(path, "rb") as handle:
        data = handle.read()
    assert b"__main__" not in data
    assert b"iterationProblem" in data
    assert b"IntegerRepair" in data
    assert b"compare_parents" in data
    # pickle protocol 2+ stores module and name as separate strings
    assert pickle.loads(pickle.dumps(run)).problem.__class__ is (
        main.iterationProblem)


def test_script_entry_runs_module_main():
    """`python main.py` must run main() of the module "main"."""
    with open(os.path.join(REPO, "main.py")) as handle:
        source = handle.read()
    guard = source.split("if __name__ == '__main__':", 1)[1]
    assert "import main as _main" in guard
    assert "_main.main()" in guard


def test_script_run_saves_files_that_name_module_main(tmp_path):
    """Runs main.py as a script (run_name "__main__") with fakes for pymoo,
    the pool and the simulation, and checks the saved generation files."""
    out = tmp_path / "gens"
    code = (
        "import multiprocessing, runpy, sys\n"
        "sys.path[:0] = [%(repo)r, %(tests)r]\n"
        "from fakes import fake_pymoo\n"
        "sys.modules.update(fake_pymoo.build_optimiser_modules())\n"
        "class Pool(object):\n"
        "    def __init__(self, *a, **k): pass\n"
        "    def imap(self, f, items, chunksize=1, labels=None):\n"
        "        return (f(i) for i in items)\n"
        "    def terminate(self): pass\n"
        "    def join(self): pass\n"
        "class Context(object):\n"
        "    Pool = Pool\n"
        "multiprocessing.get_context = lambda method: Context()\n"
        "import workers\n"
        "workers.SupervisedPool = lambda context, *a, **k: Pool()\n"
        "import analysis, orekit_setup\n"
        "import evaluation\n"
        "analysis.designEvaluation = lambda d, s, p: evaluation.EvalResult("
        "evaluation.Outcome.OK, 'ok', 9, gdop_3sigma=1.0, hdop_3sigma=1.0, "
        "mean_dv=0.0)\n"
        "orekit_setup.check_data_files = lambda **paths: None\n"
        "sys.argv = ['main.py', '--generations-dir', %(out)r, '--cpus', '1']\n"
        "runpy.run_path(%(main)r, run_name='__main__')\n"
        "print(sorted(m for m in sys.modules if m in ('main', 'orekit')))\n"
        % {"repo": REPO, "tests": TESTS, "out": str(out),
           "main": os.path.join(REPO, "main.py")})
    output = subprocess.check_output([sys.executable, "-c", code], cwd=REPO)
    assert output.decode().strip().splitlines()[-1] == "['main']"

    with open(str(out / "evolution_2.npy"), "rb") as handle:
        data = handle.read()
    assert b"__main__" not in data
    assert b"iterationProblem" in data


# ---------------------------------------------------------------------------
# the real pymoo 0.6 (skipped when it is not installed)
# ---------------------------------------------------------------------------
def _real_pymoo_or_skip():
    pytest.importorskip("pymoo")
    from pymoo.version import __version__
    if tuple(int(n) for n in __version__.split(".")[:2]) < (0, 6):
        pytest.skip("needs pymoo 0.6, found %s" % __version__)


@pytest.fixture
def real_main(monkeypatch):
    """main.py imported with the real pymoo 0.6 and a synthetic poolHandler.

    poolHandler returns cheap analytic objectives instead of running the
    pool and the simulation. Each population that pymoo evaluates is
    recorded in module._test_evaluated.
    """
    _real_pymoo_or_skip()
    sys.modules.pop("main", None)
    import main as module

    evaluated = []

    def synthetic_pool_handler(configs):
        X = np.array(configs, dtype=float, copy=True)
        evaluated.append(X)
        a, e, i, aop, s, p, f = X.T
        gdop = 1.0 + a / 10000.0 + 4.0 * e + 0.01 * np.abs(i - 45.0)
        hdop = 0.5 + 0.5 * gdop - 0.002 * aop / 3.6 + 0.1 * f
        deltav = 0.2 * e + 0.00001 * a
        return rows_to_results(
            np.column_stack([gdop, hdop, deltav, s * p]).tolist())

    def no_pool(*args, **kwargs):
        raise AssertionError("the real pool must not be used")

    monkeypatch.setattr(module, "poolHandler", synthetic_pool_handler)
    monkeypatch.setattr(module, "get_pool", no_pool)
    module._test_evaluated = evaluated
    yield module
    sys.modules.pop("main", None)


def _check_population(problem, X):
    assert X.dtype == np.float64
    # s and p are whole numbers in every evaluated population
    np.testing.assert_array_equal(X[:, 4:6], np.round(X[:, 4:6]))
    # the bounds hold
    assert np.all(X >= problem.xl) and np.all(X <= problem.xu)


def test_real_pymoo_algorithm_settings(real_main):
    from pymoo.algorithms.moo.ctaea import CTAEA
    from pymoo.operators.crossover.sbx import SBX
    from pymoo.operators.mutation.pm import PM
    from pymoo.operators.sampling.rnd import FloatRandomSampling
    from pymoo.core.termination import Termination

    algorithm = real_main.build_algorithm()
    assert isinstance(algorithm, CTAEA)
    assert algorithm.ref_dirs.shape == (200, 4)
    assert algorithm.pop_size == algorithm.n_offsprings == 200
    assert isinstance(algorithm.initialization.sampling, FloatRandomSampling)
    # the repair is used after the sampling and after the mating
    assert isinstance(algorithm.repair, real_main.IntegerRepair)
    assert algorithm.initialization.repair is algorithm.repair
    assert algorithm.mating.repair is algorithm.repair
    crossover, mutation = algorithm.mating.crossover, algorithm.mating.mutation
    assert isinstance(crossover, SBX) and isinstance(mutation, PM)
    assert crossover.n_offsprings == 2
    assert (crossover.prob.value, crossover.eta.value,
            crossover.prob_var.value) == (0.9, 5.0, 0.5)
    assert (mutation.prob.value, mutation.eta.value) == (1.0, 10.0)
    assert mutation.get_prob_var(real_main.iterationProblem()) == (
        pytest.approx(1 / 7))
    assert algorithm.mating.selection.func_comp is real_main.compare_parents

    termination = real_main.build_termination()
    assert isinstance(termination, real_main.HypervolumeTermination)
    assert isinstance(termination, Termination)


def test_real_pymoo_integer_repair(real_main):
    from pymoo.core.population import Population

    problem = real_main.iterationProblem()
    X = np.array([[5000.4, 0.26, 10.5, 359.6, 3.4, 9.6, 0.5],
                  [49999.9, 0.01, 0.4, 0.5, 4.5, 5.5, 0.49]])
    pop = real_main.IntegerRepair()(problem, Population.new(X=X))
    repaired = pop.get("X")
    assert repaired.dtype == np.float64
    np.testing.assert_array_equal(repaired[:, 4:6], [[3.0, 10.0], [5.0, 6.0]])
    np.testing.assert_array_equal(repaired[:, [0, 1, 2, 3, 6]],
                                  X[:, [0, 1, 2, 3, 6]])


def test_integer_repair_keeps_the_widened_ends_inside_3_to_12(main):
    problem = main.iterationProblem()
    X = np.tile([20000.0, 0.1, 45.0, 90.0, 0.0, 0.0, 0.5], (6, 1))
    X[:, 4] = [2.5, 2.9999, 3.4999, 11.5, 12.4999, 12.5]
    X[:, 5] = X[::-1, 4]
    pop = fake_pymoo.FakePopulation.new(X)

    repaired = main.IntegerRepair()(problem, pop).get("X")

    # 2.5 is the lower end of the wider bounds: it must give 3, not 2
    np.testing.assert_array_equal(repaired[:, 4],
                                  [3.0, 3.0, 3.0, 12.0, 12.0, 12.0])
    np.testing.assert_array_equal(repaired[:, 5],
                                  [12.0, 12.0, 12.0, 3.0, 3.0, 3.0])


def test_real_pymoo_sampling_gives_every_s_and_p_the_same_chance(real_main):
    # the initial population of a real run: sampling, then IntegerRepair.
    # With the exact bounds [3, 12], 3 and 12 would get about half the
    # share of the other values
    from pymoo.core.initialization import Initialization
    from pymoo.operators.sampling.rnd import FloatRandomSampling

    problem = real_main.iterationProblem()
    init = Initialization(FloatRandomSampling(),
                          repair=real_main.IntegerRepair())
    X = init.do(problem, 80000, random_state=np.random.default_rng(3)).get("X")

    for column in (4, 5):
        values, counts = np.unique(X[:, column], return_counts=True)
        np.testing.assert_array_equal(values, np.arange(3.0, 13.0))
        share = counts / counts.sum()
        # 1/10 each, within 5 standard deviations of the sampling noise
        assert np.all(np.abs(share - 1.0 / 10.0) < 5 * np.sqrt(
            (1 / 10) * (9 / 10) / counts.sum())), share


def test_real_pymoo_run_save_load_and_resume(real_main, tmp_path):
    import dataPrep
    from pymoo.algorithms.moo.ctaea import CTAEA

    run = real_main.new_run()
    problem = run.problem
    paths = []
    for generation in (1, 2, 3):
        run.next()
        assert real_main.completed_generations(run) == generation
        paths.append(real_main.save_generation(run, str(tmp_path)))
    assert [os.path.basename(p) for p in paths] == [
        "evolution_1.npy", "evolution_2.npy", "evolution_3.npy"]

    evaluated = real_main._test_evaluated
    # the first population has 200 designs; each later one has the 200
    # offspring of the generation. Every design goes to the simulation,
    # also a design with more than max_satellites satellites
    assert len(evaluated) == 3
    assert all(len(X) == 200 for X in evaluated)
    for X in evaluated:
        _check_population(problem, X)
    assert np.any(np.concatenate(evaluated)[:, 4] *
                  np.concatenate(evaluated)[:, 5] >
                  config.settings.constraints.max_satellites)
    for X in (run.pop.get("X"), run.da.get("X")):
        _check_population(problem, X)
    # the integer variables take more than one value
    assert len(np.unique(np.concatenate(evaluated)[:, 4])) > 1
    assert run.has_next()

    # the saved generation loads, refers to the module main, and continues
    # exactly as the run that was not stopped (the random state is saved)
    with open(paths[1], "rb") as handle:
        data = handle.read()
    assert b"__main__" not in data
    resumed = real_main.load_run(paths[1])
    assert isinstance(resumed, CTAEA)
    assert type(resumed.problem) is real_main.iterationProblem
    assert real_main.completed_generations(resumed) == 2
    resumed.next()
    assert real_main.completed_generations(resumed) == 3
    _check_population(problem, evaluated[-1])
    np.testing.assert_array_equal(evaluated[-1], evaluated[2])
    np.testing.assert_array_equal(resumed.pop.get("X"), run.pop.get("X"))
    np.testing.assert_array_equal(resumed.result().F, run.result().F)

    # dataPrep reads the files of the real pymoo
    designs = dataPrep.load_generations(str(tmp_path), first=1, last=3)
    assert len(designs) > 0
    np.testing.assert_array_equal(designs[["s", "p"]],
                                  np.round(designs[["s", "p"]]))
    assert (designs["T"] == designs["s"] * designs["p"]).all()


def test_real_pymoo_run_optimisation_names_files(real_main, tmp_path):
    from pymoo.termination.max_gen import MaximumGenerationTermination

    run = real_main.new_run()
    # pymoo 0.6 updates the termination before it increments n_gen, so
    # this stops after 4 completed generations
    run.termination = MaximumGenerationTermination(4)
    real_main.run_optimisation(run, str(tmp_path))
    assert sorted(os.listdir(str(tmp_path))) == [
        "evolution_1.npy", "evolution_2.npy", "evolution_3.npy",
        "evolution_4.npy"]
    assert not run.has_next()
    assert real_main.completed_generations(run) == 4


def test_real_pymoo_stops_with_the_hypervolume_rule(real_main, tmp_path,
                                                    monkeypatch):
    """The real CTAEA, run by run_optimisation, stops with
    HypervolumeTermination at max_generations, and has_next() reads the
    termination."""
    monkeypatch.setattr(config.settings.optimiser.termination,
                        "min_generations", 2)
    monkeypatch.setattr(config.settings.optimiser.termination,
                        "max_generations", 3)
    run = real_main.new_run()
    real_main.run_optimisation(run, str(tmp_path))
    assert sorted(os.listdir(str(tmp_path))) == [
        "evolution_1.npy", "evolution_2.npy", "evolution_3.npy"]
    assert not run.has_next()
    assert run.termination.reason.startswith("max_generations")
    assert [n for n, _ in run.termination.history] == [1, 2, 3]
    # the synthetic objectives give feasible designs, so the hypervolume
    # is more than 0
    assert all(0.0 < hv <= 1.0 for _, hv in run.termination.history)


# ---------------------------------------------------------------------------
# explicit parameters: main reads the settings and passes them down
# ---------------------------------------------------------------------------
def test_evaluate_gives_the_penalty_to_failed_designs(main, monkeypatch):
    monkeypatch.setattr(config.settings.constraints, "penalty", 3.0e5)
    monkeypatch.setattr(main, "poolHandler", lambda x: [failed(20)])
    x = np.array([[8000.0, 0.1, 50.0, 0.0, 4, 5, 0.5]])
    F, G = main.iterationProblem().evaluate(x)
    np.testing.assert_array_equal(F[0], [3.0e5] * 4)


# ---------------------------------------------------------------------------
# Phase A: BUG results stop the run, records of each evaluation
# ---------------------------------------------------------------------------
def test_a_bug_stops_the_evaluation_before_pymoo_stores_anything(
        main, monkeypatch):
    monkeypatch.setattr(main, "poolHandler", lambda x: [
        ok(3.0, 2.0, 0.5, 20), bug(9, "Traceback: synthetic bug")])
    x = np.array([[8000.0, 0.1, 50.0, 0.0, 4, 5, 0.5],
                  [8000.0, 0.1, 50.0, 0.0, 3, 3, 0.5]])
    out = {"F": None, "G": None}
    with pytest.raises(main.EvaluationBugError,
                       match="Traceback: synthetic bug") as caught:
        main.iterationProblem()._evaluate(x, out)
    assert out == {"F": None, "G": None}
    assert [r.t for r in caught.value.results] == [9]
    assert "--resume" in str(caught.value)


def test_a_bug_stops_the_run_before_the_generation_is_saved(
        main, monkeypatch, tmp_path):
    # the generation with the bug is not saved, so --resume repeats it
    calls = []

    def pool_handler(x):
        calls.append(len(x))
        results = [ok(3.0, 2.0, 0.5, 9) for _ in x]
        if len(calls) == 2:
            results[0] = bug(9)
        return results

    monkeypatch.setattr(main, "poolHandler", pool_handler)
    run = main.new_run()
    with pytest.raises(main.EvaluationBugError):
        main.run_optimisation(run, str(tmp_path))
    assert len(calls) == 2
    assert sorted(os.listdir(str(tmp_path))) == ["evolution_1.npy"]


def test_evaluate_writes_one_record_per_design(main, monkeypatch, tmp_path):
    log = tmp_path / "evaluations.jsonl"
    monkeypatch.setattr(main, "_evaluationsLog", str(log))
    monkeypatch.setattr(main, "poolHandler", lambda x: [
        ok(3.0, 2.0, float("nan"), 20, outcome=evaluation.Outcome.PARTIAL,
           reason="nan_dv", dv=(0.1, float("nan")), n_nan_dv=1),
        ok(2.0, 1.0, 0.25, 70), bug(9)])
    x = np.array([[8000.0, 0.1, 50.0, 0.0, 4, 5, 0.5],
                  [8000.0, 0.1, 50.0, 0.0, 7, 10, 0.5],
                  [8000.0, 0.1, 50.0, 0.0, 3, 3, 0.5]])
    algorithm = types.SimpleNamespace(n_iter=7)
    with pytest.raises(main.EvaluationBugError):
        main.iterationProblem()._evaluate(x, {}, algorithm=algorithm)
    records = [json.loads(line) for line in log.read_text().splitlines()]
    # the records are written before the bug stops the evaluation
    assert [r["outcome"] for r in records] == ["PARTIAL", "OK", "BUG"]
    assert [r["generation"] for r in records] == [7, 7, 7]
    assert records[0]["x"] == x[0].tolist()
    # NaN is null
    assert records[0]["mean_dv"] is None and records[0]["dv"] == [0.1, None]
    assert records[1]["t"] == 70


def test_evaluate_writes_no_records_without_a_log(main, monkeypatch,
                                                  tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(main, "poolHandler",
                        lambda x: [ok(3.0, 2.0, 0.5, 20)])
    assert main._evaluationsLog is None
    main.iterationProblem().evaluate(
        np.array([[8000.0, 0.1, 50.0, 0.0, 4, 5, 0.5]]))
    assert os.listdir(str(tmp_path)) == []


def test_evaluate_stores_the_extras(main, monkeypatch):
    monkeypatch.setattr(main, "poolHandler", lambda x: [
        ok(3.0, 2.0, 0.5, 20, outcome=evaluation.Outcome.PARTIAL,
           reason="coverage_gap", gap_fraction=0.25), failed(9)])
    x = np.array([[8000.0, 0.1, 50.0, 0.0, 4, 5, 0.5],
                  [8000.0, 0.1, 50.0, 0.0, 3, 3, 0.5]])
    out = {}
    main.iterationProblem()._evaluate(x, out)
    np.testing.assert_array_equal(out["outcome"], [1.0, 20.0])
    np.testing.assert_array_equal(out["gap_fraction"], [0.25, np.nan])
    np.testing.assert_array_equal(out["n_nan_dv"], [0.0, 0.0])


# ---------------------------------------------------------------------------
# the settings stored with the run (settings.yaml in the generations folder)
# ---------------------------------------------------------------------------
def settings_file(path, changes=None):
    """A synthetic settings file: config.yaml with {"section.key": value}
    changed. dump_settings writes the paths absolute, so the file can be
    in any folder."""
    values = config.read_settings(config.DEFAULT_CONFIG_FILE)
    for key, value in (changes or {}).items():
        node = values
        *sections, name = key.split(".")
        for section in sections:
            node = getattr(node, section)
        setattr(node, name, value)
    return config.dump_settings(values, str(path))


def start_from_defaults():
    """The settings of a new process without --config: config.yaml."""
    config.load(config.DEFAULT_CONFIG_FILE)
    os.environ.pop(config.CONFIG_ENV)


def recording_results(main, monkeypatch):
    """A fake simulation that records the max_gdop of the shared settings
    while the run goes on."""
    seen = []

    def analysis_fn(design, stepSize, points):
        seen.append(config.settings.constraints.max_gdop)
        s, p = int(round(design[4])), int(round(design[5]))
        return ok(2.0, 1.0, 0.01, s * p)

    monkeypatch.setattr(main.analysis, "designEvaluation", analysis_fn)
    return seen


def test_parse_args_tells_which_options_were_given(main):
    assert main.parse_args([]).given == set()
    assert main.parse_args(["--cpus", "2"]).given == {"cpus"}
    assert main.parse_args(["--generations-dir", "x", "--cpus", "2"]).given \
        == {"generations_dir", "cpus"}


def test_new_run_stores_its_settings(main, monkeypatch, tmp_path):
    # main() stores the shared settings, so they must be those of
    # config.yaml: a satellite limit of 120 and an apoapsis limit of
    # 30000 km (the fixture _satellite_limit_60 changed both)
    monkeypatch.setattr(config.settings.constraints, "max_satellites", 120)
    monkeypatch.setattr(config.settings.constraints, "max_apoapsis", 30000.0)
    recording_results(main, monkeypatch)
    target = tmp_path / "run"
    main.main(["--generations-dir", str(target), "--cpus", "2"])

    path = str(target / "settings.yaml")
    stored = config.read_settings(path)
    default = config.read_settings(config.DEFAULT_CONFIG_FILE)
    # the stored settings are those of config.yaml, with the folder that
    # the run really used. --cpus does not change a result, so it is not
    # stored
    assert config.diff_settings(default, stored) == [
        ("optimiser.generations_dir", default.optimiser.generations_dir,
         str(target))]
    assert stored.parallel.cpus == default.parallel.cpus
    assert "# source: %s\n" % config.DEFAULT_CONFIG_FILE in open(path).read()
    # the run (and its worker processes) use the stored file
    assert config.settings.source == path
    assert os.environ[config.CONFIG_ENV] == path


def test_new_run_stores_the_settings_of_the_config_option(main, monkeypatch,
                                                          tmp_path):
    seen = recording_results(main, monkeypatch)
    live = settings_file(tmp_path / "live.yaml",
                         {"constraints.max_gdop": 7.0})
    target = tmp_path / "run"
    main.main(["--config", live, "--generations-dir", str(target)])
    stored = config.read_settings(str(target / "settings.yaml"))
    assert stored.constraints.max_gdop == 7.0
    assert set(seen) == {7.0}
    assert "# source: %s\n" % live in open(
        str(target / "settings.yaml")).read()


def remove_generations(folder):
    """Removes the saved generations of a run, as if it had stopped in
    its first generation."""
    for name in os.listdir(str(folder)):
        if name.startswith("evolution_"):
            os.remove(str(folder / name))


def test_new_run_in_a_folder_of_the_same_settings(main, monkeypatch,
                                                  tmp_path):
    # main() stores the shared settings, so they must be those of
    # config.yaml: a satellite limit of 120 and an apoapsis limit of
    # 30000 km (the fixture _satellite_limit_60 changed both)
    monkeypatch.setattr(config.settings.constraints, "max_satellites", 120)
    monkeypatch.setattr(config.settings.constraints, "max_apoapsis", 30000.0)
    # a folder with the same settings and no saved generation (a run that
    # stopped in its first generation) can take a new run
    recording_results(main, monkeypatch)
    main.main(["--generations-dir", str(tmp_path)])
    remove_generations(tmp_path)
    before = (tmp_path / "settings.yaml").read_bytes()
    start_from_defaults()
    main.main(["--generations-dir", str(tmp_path), "--cpus", "3"])
    # the file is kept as it is
    assert (tmp_path / "settings.yaml").read_bytes() == before
    assert (tmp_path / "evolution_1.npy").exists()


def test_new_run_in_a_folder_with_saved_generations_stops(main, monkeypatch,
                                                          tmp_path):
    # a second new run in the same folder would overwrite evolution_1.npy
    # and the later files of the first run, also with the same settings
    recording_results(main, monkeypatch)
    main.main(["--generations-dir", str(tmp_path)])
    before = {name: (tmp_path / name).read_bytes()
              for name in os.listdir(str(tmp_path))}
    del main._test_contexts[:]
    start_from_defaults()
    with pytest.raises(main.RunExistsError, match="--resume") as info:
        main.main(["--generations-dir", str(tmp_path)])
    assert str(tmp_path) in str(info.value)
    # nothing in the folder changed, and no pool was made
    assert {name: (tmp_path / name).read_bytes()
            for name in os.listdir(str(tmp_path))} == before
    assert main._test_contexts == []


def test_new_run_in_the_folder_of_another_run_stops(main, monkeypatch,
                                                    tmp_path):
    recording_results(main, monkeypatch)
    main.main(["--generations-dir", str(tmp_path)])
    # (with saved generations, RunExistsError would stop it first)
    remove_generations(tmp_path)
    before = {name: (tmp_path / name).read_bytes()
              for name in os.listdir(str(tmp_path))}
    del main._test_contexts[:]

    start_from_defaults()
    other = settings_file(tmp_path.parent / "other.yaml",
                          {"constraints.max_gdop": 7.0})
    with pytest.raises(main.SettingsMismatchError) as info:
        main.main(["--config", other, "--generations-dir", str(tmp_path)])
    message = str(info.value)
    assert str(tmp_path / "settings.yaml") in message
    assert ("constraints.max_gdop: 10.0 in the folder, 7.0 in this run"
            in message)
    # nothing in the folder changed, and no pool was made
    assert {name: (tmp_path / name).read_bytes()
            for name in os.listdir(str(tmp_path))} == before
    assert main._test_contexts == []


def stored_run(main, monkeypatch, tmp_path, changes):
    """A run of two generations in tmp_path/run with the settings of
    config.yaml and `changes`. The shared settings are then those of
    config.yaml again, as in a new process."""
    recording_results(main, monkeypatch)
    folder = tmp_path / "run"
    main.main(["--config", settings_file(tmp_path / "first.yaml", changes),
               "--generations-dir", str(folder)])
    start_from_defaults()
    del main._test_contexts[:]
    return folder


def test_resume_uses_the_stored_settings(main, monkeypatch, tmp_path,
                                         capsys):
    folder = stored_run(main, monkeypatch, tmp_path,
                        {"constraints.max_gdop": 7.0, "parallel.cpus": 3})
    stored = (folder / "settings.yaml").read_bytes()
    records = len((folder / "evaluations.jsonl").read_text().splitlines())
    capsys.readouterr()
    seen = recording_results(main, monkeypatch)

    run = main.main(["--resume", str(folder / "evolution_1.npy")])

    # generation 2 is made again with the stored settings
    assert main.completed_generations(run) == 2
    assert seen and set(seen) == {7.0}
    assert config.settings.constraints.max_gdop == 7.0
    # the worker processes read the stored file
    assert os.environ[config.CONFIG_ENV] == str(folder / "settings.yaml")
    # the options that were not given come from the stored run: the
    # folder of the file, and the number of workers of the run
    pools = [pool for c in main._test_contexts for pool in c.pools]
    assert [pool.processes for pool in pools] == [3]
    assert len((folder / "evaluations.jsonl").read_text().splitlines()) > (
        records)
    assert (folder / "settings.yaml").read_bytes() == stored
    # the differences from config.yaml are printed, key by key
    err = capsys.readouterr().err
    assert "These differ from %s" % config.DEFAULT_CONFIG_FILE in err
    assert "constraints.max_gdop: 7.0 in the run, 10.0 in the settings file" \
        in err
    assert "parallel.cpus: 3 in the run, %d in the settings file" % (
        config.read_settings(config.DEFAULT_CONFIG_FILE).parallel.cpus) in err


def test_resume_takes_the_pool_limits_from_the_settings_file(
        main, monkeypatch, tmp_path, capsys):
    folder = stored_run(main, monkeypatch, tmp_path,
                        {"parallel.retries": 5,
                         "parallel.timeout_minutes": 30.0})
    capsys.readouterr()
    live = settings_file(tmp_path / "live.yaml",
                         {"parallel.retries": 1,
                          "parallel.timeout_minutes": 2.0})
    main.main(["--config", live, "--resume",
               str(folder / "evolution_1.npy")])
    pool, = [pool for c in main._test_contexts for pool in c.pools]
    # the retries and the timeout of this session, not of the stored run
    assert pool.retries == 1 and pool.timeout == 120.0
    err = capsys.readouterr().err
    assert "parallel.retries" not in err
    assert "parallel.timeout_minutes" not in err


def test_resume_prints_only_the_keys_that_differ(main, monkeypatch,
                                                tmp_path, capsys):
    folder = stored_run(main, monkeypatch, tmp_path, {})
    capsys.readouterr()
    main.main(["--resume", str(folder / "evolution_1.npy")])
    lines = [line.strip() for line in capsys.readouterr().err.splitlines()
             if " in the run, " in line]
    # the run used --generations-dir, so only its folder differs from
    # config.yaml
    default = config.read_settings(config.DEFAULT_CONFIG_FILE)
    assert lines == ["optimiser.generations_dir: %r in the run, %r in the "
                     "settings file" % (str(folder),
                                        default.optimiser.generations_dir)]


def test_resume_prints_nothing_without_differences(main, monkeypatch,
                                                   tmp_path, capsys):
    recording_results(main, monkeypatch)
    folder = tmp_path / "run"
    live = settings_file(tmp_path / "live.yaml",
                         {"optimiser.generations_dir": str(folder)})
    main.main(["--config", live])
    start_from_defaults()
    capsys.readouterr()
    main.main(["--config", live, "--resume", str(folder / "evolution_1.npy")])
    err = capsys.readouterr().err
    assert "differ" not in err and "WARNING" not in err


def test_resume_compares_with_the_config_option(main, monkeypatch, tmp_path,
                                                capsys):
    folder = stored_run(main, monkeypatch, tmp_path,
                        {"constraints.max_gdop": 7.0})
    live = settings_file(tmp_path / "live.yaml",
                         {"constraints.max_gdop": 12.0})
    capsys.readouterr()
    seen = recording_results(main, monkeypatch)
    main.main(["--config", live, "--resume", str(folder / "evolution_1.npy")])
    # the stored value still wins
    assert set(seen) == {7.0}
    err = capsys.readouterr().err
    assert "These differ from %s" % live in err
    assert "constraints.max_gdop: 7.0 in the run, 12.0 in the settings file" \
        in err


def test_resume_options_on_the_command_line_win(main, monkeypatch, tmp_path):
    folder = stored_run(main, monkeypatch, tmp_path, {"parallel.cpus": 3})
    out = tmp_path / "continued"
    seen = recording_results(main, monkeypatch)
    main.main(["--resume", str(folder / "evolution_1.npy"),
               "--generations-dir", str(out), "--cpus", "5"])
    pools = [pool for c in main._test_contexts for pool in c.pools]
    assert [pool.processes for pool in pools] == [5]
    assert seen
    # the settings go with the run to the new folder, with the new folder
    # as optimiser.generations_dir
    assert sorted(os.listdir(str(out))) == [
        "evaluations.jsonl", "evolution_2.npy", "progress.jsonl",
        "settings.yaml"]
    old = config.read_settings(str(folder / "settings.yaml"))
    new = config.read_settings(str(out / "settings.yaml"))
    assert config.diff_settings(old, new) == [
        ("optimiser.generations_dir", str(folder), str(out))]
    assert os.environ[config.CONFIG_ENV] == str(out / "settings.yaml")

    # a resume from the new folder finds them
    start_from_defaults()
    del main._test_contexts[:]
    main.main(["--resume", str(out / "evolution_2.npy")])
    assert config.settings.parallel.cpus == 3
    assert config.settings.source == str(out / "settings.yaml")


def test_resume_into_the_folder_of_another_run_stops(main, monkeypatch,
                                                     tmp_path):
    folder = stored_run(main, monkeypatch, tmp_path,
                        {"constraints.max_gdop": 7.0})
    other = tmp_path / "other"
    other.mkdir()
    settings_file(other / "settings.yaml")
    with pytest.raises(main.SettingsMismatchError,
                       match="constraints.max_gdop: 10.0 in the folder, "
                       "7.0 in this run"):
        main.main(["--resume", str(folder / "evolution_1.npy"),
                   "--generations-dir", str(other)])
    assert os.listdir(str(other)) == ["settings.yaml"]
    assert main._test_contexts == []


@pytest.mark.parametrize("version", [1, 2])
def test_resume_of_a_run_with_the_old_delta_v_stops(main, monkeypatch,
                                                    tmp_path, version):
    # a synthetic stored run of an older version: its generations have the
    # delta v in km/s for the run, which cannot be compared with the new
    # delta v in km/s per year. The stored file has the old key names
    folder = stored_run(main, monkeypatch, tmp_path, {})
    path = folder / "settings.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    data["schema_version"] = version
    data["constraints"]["max_dv"] = 1.0
    del data["constraints"]["max_dv_per_year"]
    data["results"]["max_dv"] = 0.1
    del data["results"]["max_dv_per_year"]
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    before = {name: (folder / name).read_bytes()
              for name in os.listdir(str(folder))}
    seen = recording_results(main, monkeypatch)

    with pytest.raises(config.OldDeltaVError) as info:
        main.main(["--resume", str(folder / "evolution_1.npy")])
    message = str(info.value)
    assert "schema_version %d" % version in message
    assert ("delta v definition changed from km/s per run to km/s per "
            "year" in message)
    assert "Start the run again" in message
    # nothing was simulated, no pool was made and the folder is unchanged
    assert seen == []
    assert main._test_contexts == []
    assert {name: (folder / name).read_bytes()
            for name in os.listdir(str(folder))} == before
    assert config.settings.source == config.DEFAULT_CONFIG_FILE


def test_resume_without_stored_settings_warns(main, monkeypatch, tmp_path,
                                              capsys):
    # a generation file of a run from before the settings were stored
    seen = recording_results(main, monkeypatch)
    run = main.new_run()
    run.next()
    path = main.save_generation(run, str(tmp_path))
    monkeypatch.setattr(config.settings.constraints, "max_gdop", 9.0)
    capsys.readouterr()
    del seen[:]

    main.main(["--resume", path, "--generations-dir", str(tmp_path)])
    err = capsys.readouterr().err
    assert "WARNING: %s does not exist" % (tmp_path / "settings.yaml") in err
    # the current settings are used, and no file is made
    assert set(seen) == {9.0}
    assert not (tmp_path / "settings.yaml").exists()
    assert config.CONFIG_ENV not in os.environ


def test_resume_with_another_constraint_count_stops_before_the_pool(
        main, monkeypatch, tmp_path, capsys):
    # a run from before the settings were stored (4 constraints), resumed
    # after max_coverage_gap was set in the settings file: main() stops
    # before the pool is made, before any design is simulated and before
    # any record is written
    recording_results(main, monkeypatch)
    run = main.new_run()
    run.next()
    path = main.save_generation(run, str(tmp_path))
    seen = recording_results(main, monkeypatch)
    monkeypatch.setattr(config.settings.constraints, "max_coverage_gap",
                        0.01)
    del main._test_contexts[:]
    with pytest.raises(main.ConstraintCountError,
                       match="give 5 constraints, but this run was "
                       "started with 4"):
        main.main(["--resume", path, "--generations-dir", str(tmp_path)])
    assert seen == []
    assert main._test_contexts == []
    assert not (tmp_path / "evaluations.jsonl").exists()


def test_each_main_call_writes_its_own_session(main, monkeypatch, tmp_path):
    # a resume from generation 1 evaluates generation 2 again; the records
    # of the two attempts have different sessions
    folder = stored_run(main, monkeypatch, tmp_path, {})
    main.main(["--resume", str(folder / "evolution_1.npy")])
    records = [json.loads(line) for line in
               (folder / "evaluations.jsonl").read_text().splitlines()]
    sessions = [r["session"] for r in records]
    assert all(sessions)
    # the records of the first run, then those of the resume
    first, second = sorted(set(sessions), key=sessions.index)
    assert sessions == [first] * sessions.count(first) + [second] * (
        sessions.count(second))
    assert sessions.count(second) < sessions.count(first)
    # the session is cleared again after main()
    assert (main._evaluationsLog, main._evaluationsSession) == (None, None)


def test_new_session_names_the_time_and_the_process():
    import main as module
    name = module.new_session()
    stamp, pid = name.rsplit("-", 1)
    assert pid == str(os.getpid())
    assert stamp.endswith("Z") and "T" in stamp


# ---------------------------------------------------------------------------
# constraints.max_satellites None (the default of config.yaml)
# ---------------------------------------------------------------------------
def test_problem_without_a_satellite_limit(main, monkeypatch):
    c = config.settings.constraints
    monkeypatch.setattr(c, "max_satellites", None)
    problem = main.iterationProblem()
    assert (problem.n_obj, problem.n_ieq_constr) == (4, 3)
    monkeypatch.setattr(main, "poolHandler", lambda x: [
        ok(2.0, 1.0, 0.05, 100), ok(3.0, 1.5, 0.08, 9)])
    x = np.array([[8000.0, 0.1, 50.0, 0.0, 10, 10, 0.5],
                  [8000.0, 0.1, 50.0, 0.0, 3, 3, 0.5]])
    out = problem.evaluate(x, return_as_dictionary=True)
    # both designs are feasible, also the one with 100 satellites; the
    # number of satellites is still the 4th objective
    assert out["G"].shape == (2, 3)
    assert (out["G"] <= 0).all()
    assert out["F"][:, 3].tolist() == [100, 9]
    # with a coverage gap limit, g5 is the last of 4 columns
    monkeypatch.setattr(c, "max_coverage_gap", 0.1)
    assert main.iterationProblem().n_ieq_constr == 4


def test_resume_with_another_satellite_limit_is_refused(main, monkeypatch):
    # a run made with the limit of 60 has 4 constraints; settings without
    # the limit give 3, so the run is refused before any design is
    # simulated
    problem = main.iterationProblem()
    assert problem.n_ieq_constr == 4
    monkeypatch.setattr(config.settings.constraints, "max_satellites", None)

    def pool(x):
        raise AssertionError("no design must be simulated")
    monkeypatch.setattr(main, "poolHandler", pool)
    with pytest.raises(main.ConstraintCountError,
                       match="give 3 constraints, but this run was "
                             "started with 4"):
        problem.evaluate(np.array([[8000.0, 0.1, 50.0, 0.0, 3, 3, 0.5]]),
                         return_as_dictionary=True)


# ---------------------------------------------------------------------------
# constraints.max_apoapsis (30000 km in config.yaml)
# ---------------------------------------------------------------------------
def test_problem_with_the_default_constraints(main, monkeypatch):
    # the defaults of config.yaml: no satellite limit, apoapsis 30000 km.
    # A design above the limit is simulated all the same
    c = config.settings.constraints
    monkeypatch.setattr(c, "max_satellites", None)
    monkeypatch.setattr(c, "max_apoapsis", 30000.0)
    problem = main.iterationProblem()
    assert problem.n_ieq_constr == 4
    seen = []

    def pool(x):
        seen.append(len(x))
        return [ok(2.0, 1.0, 0.05, 9), ok(2.0, 1.0, 0.05, 9)]
    monkeypatch.setattr(main, "poolHandler", pool)
    x = np.array([[20000.0, 0.25, 50.0, 0.0, 3, 3, 0.5],    # 25000 km
                  [40000.0, 0.5, 50.0, 0.0, 3, 3, 0.5]])    # 60000 km
    out = problem.evaluate(x, return_as_dictionary=True)
    assert seen == [2]
    assert out["G"].shape == (2, 4)
    np.testing.assert_allclose(out["G"][:, 3], [25000 / 30000 - 1, 1.0])
    assert (out["G"][0] <= 0).all() and out["G"][1, 3] > 0


# ---------------------------------------------------------------------------
# the stop rule in main() (HypervolumeTermination) and --resume
# ---------------------------------------------------------------------------
def progress_lines(folder):
    with open(os.path.join(str(folder), "progress.jsonl")) as handle:
        return [json.loads(line) for line in handle]


def test_main_stops_with_the_termination_and_a_resume_stops_at_once(
        main, monkeypatch, tmp_path, capsys):
    # the fake CTAEA could go on for 10 generations; the termination
    # (max_generations 3 in the settings file) stops it after 3
    monkeypatch.setattr(fake_pymoo.FakeCTAEA, "max_gen", 10)
    fn, calls = fake_results()
    monkeypatch.setattr(main.analysis, "designEvaluation", fn)
    folder = tmp_path / "run"
    first = settings_file(tmp_path / "first.yaml", {
        "optimiser.termination.min_generations": 2,
        "optimiser.termination.max_generations": 3})
    run = main.main(["--config", first, "--generations-dir", str(folder)])
    assert main.completed_generations(run) == 3
    assert not run.has_next()
    lines = progress_lines(folder)
    assert [line["generation"] for line in lines] == [1, 2, 3]
    assert [line["reason"] for line in lines] == [
        None, None, "max_generations: 3 generations"]
    # the session is that of the evaluation records of the same call
    with open(str(folder / "evaluations.jsonl")) as handle:
        sessions = {json.loads(line)["session"] for line in handle}
    assert {line["session"] for line in lines} == sessions
    assert main._progressLog is None

    # --resume of the stopped run: the same reason, no pool, no design
    start_from_defaults()
    del main._test_contexts[:]
    del calls[:]
    capsys.readouterr()
    resumed = main.main(["--resume", str(folder / "evolution_3.npy")])
    assert calls == [] and main._test_contexts == []
    assert isinstance(resumed.termination, main.HypervolumeTermination)
    assert resumed.termination.reason == "max_generations: 3 generations"
    out = capsys.readouterr().out
    assert "The run has stopped: max_generations: 3 generations" in out
    lines = progress_lines(folder)
    assert len(lines) == 4
    assert lines[3]["generation"] == 3
    assert lines[3]["reason"] == "max_generations: 3 generations"
    assert lines[3]["session"] not in sessions
    assert sorted(name for name in os.listdir(str(folder))
                  if name.endswith(".npy")) == [
        "evolution_1.npy", "evolution_2.npy", "evolution_3.npy"]


def test_resume_replaces_an_old_termination(main, monkeypatch, tmp_path):
    # a run saved with the termination of the old rule continues with the
    # hypervolume rule of the settings
    fn, calls = fake_results()
    monkeypatch.setattr(main.analysis, "designEvaluation", fn)
    run = main.new_run()
    run.max_gen = 3
    run.next()
    run.next()
    run.termination = fake_pymoo.RobustTermination(
        fake_pymoo.MultiObjectiveSpaceTermination(tol=1e-3, n_skip=4))
    path = main.save_generation(run, str(tmp_path))
    del calls[:]
    resumed = main.main(["--resume", path, "--generations-dir",
                         str(tmp_path)])
    assert isinstance(resumed.termination, main.HypervolumeTermination)
    # the window starts again at the loaded generation
    assert [n for n, _ in resumed.termination.history] == [2, 3]
    assert main.completed_generations(resumed) == 3
    assert len(calls) == run.pop_size
    lines = progress_lines(tmp_path)
    assert [line["generation"] for line in lines] == [3]


def test_resume_keeps_the_history_of_a_saved_termination(main, monkeypatch,
                                                         tmp_path):
    fn, _ = fake_results()
    monkeypatch.setattr(main.analysis, "designEvaluation", fn)
    run = main.new_run()
    run.max_gen = 4
    run.next()
    run.next()
    saved = list(run.termination.history)
    assert [n for n, _ in saved] == [1, 2]
    path = main.save_generation(run, str(tmp_path))
    resumed = main.main(["--resume", path, "--generations-dir",
                         str(tmp_path)])
    assert resumed.termination.history[:2] == saved
    assert [n for n, _ in resumed.termination.history] == [1, 2, 3, 4]
