"""Tests of main.py with a fake pymoo and a fake pool (no JVM, no workers).

main.py is imported again for each test, after the fake pymoo modules are
in sys.modules, because iterationProblem is a subclass of pymoo's Problem.
All designs and results are synthetic.
"""
import os
import pickle
import subprocess
import sys
import types

import numpy as np
import pytest

from fakes import fake_pymoo

import config

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TESTS = os.path.dirname(os.path.abspath(__file__))


class FakePool(object):
    """Runs imap in this process and records how it was made and used."""

    def __init__(self, processes, initializer=None, maxtasksperchild=None):
        self.processes = processes
        self.initializer = initializer
        self.maxtasksperchild = maxtasksperchild
        self.imap_calls = 0
        self.terminated = False
        self.joined = False

    def imap(self, func, iterable, chunksize=1):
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

    def Pool(self, *args, **kwargs):
        pool = FakePool(*args, **kwargs)
        self.pools.append(pool)
        return pool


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
    monkeypatch.setattr(module, "atexit",
                        types.SimpleNamespace(register=registered.append))
    monkeypatch.setattr(module.orekit_setup, "check_data_files",
                        lambda: checks.append(True))
    module._test_contexts = contexts
    module._test_registered = registered
    module._test_checks = checks
    yield module
    module._pool = None
    sys.modules.pop("main", None)


def fake_results(value=1.0):
    """A fake constellationAnalysis that returns synthetic results."""
    calls = []

    def analysis_fn(design, stepSize, points):
        calls.append((list(design), stepSize, points))
        s, p = int(round(design[4])), int(round(design[5]))
        return [2.0 * value, value, 0.01 * value, s * p]

    return analysis_fn, calls


# ---------------------------------------------------------------------------
# import
# ---------------------------------------------------------------------------
def test_names_used_by_saved_generations_exist(main):
    assert isinstance(main.iterationProblem, type)
    assert callable(main.poolHandler)
    assert issubclass(main.iterationProblem, fake_pymoo.Problem)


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
    for text in ("import random", "import time", "from itertools",
                 "import pandas", "initVM", "setup_orekit_curdir",
                 "from numpy import array"):
        assert text not in source


# ---------------------------------------------------------------------------
# iterationProblem
# ---------------------------------------------------------------------------
def test_problem_bounds_unchanged(main):
    problem = main.iterationProblem()
    assert (problem.n_var, problem.n_obj, problem.n_constr) == (7, 4, 4)
    np.testing.assert_array_equal(problem.xl,
                                  [5000.0, 0.0, 0.0, 0.0, 3, 3, 0])
    np.testing.assert_array_equal(problem.xu,
                                  [50000.0, 0.5, 90.0, 360.0, 10, 10, 1])


def test_constraints_use_config(main, monkeypatch):
    results = [[3.0, 2.0, 0.5, 20], [12.0, 11.0, 1.5, 70],
               [config.PENALTY] * 4]
    monkeypatch.setattr(main, "poolHandler", lambda x: results)
    x = np.array([[8000.0, 0.1, 50.0, 0.0, 4, 5, 0.5],
                  [8000.0, 0.1, 50.0, 0.0, 7, 10, 0.5],
                  [8000.0, 0.1, 50.0, 0.0, 3.0000001, 2.9999999, 0.5]])

    out = main.iterationProblem().evaluate(x)
    np.testing.assert_array_equal(out["F"], np.array(results, dtype=float))
    G = out["G"]
    assert G.shape == (3, 4)
    np.testing.assert_allclose(G[:, 0],
                               [20 - config.MAX_SATELLITES,
                                70 - config.MAX_SATELLITES,
                                9 - config.MAX_SATELLITES])
    np.testing.assert_allclose(G[:, 1], [3.0 - config.MAX_GDOP,
                                         12.0 - config.MAX_GDOP,
                                         config.PENALTY - config.MAX_GDOP])
    np.testing.assert_allclose(G[:, 2], [2.0 - config.MAX_HDOP,
                                         11.0 - config.MAX_HDOP,
                                         config.PENALTY - config.MAX_HDOP])
    np.testing.assert_allclose(
        G[:, 3], [0.5 - config.MAX_DV_OPTIMISER, 1.5 - config.MAX_DV_OPTIMISER,
                  config.PENALTY - config.MAX_DV_OPTIMISER])
    # feasible, infeasible, infeasible
    assert np.all(G[0] <= 0)
    assert np.all(G[1] > 0)


def test_constraints_follow_changed_settings(main, monkeypatch):
    monkeypatch.setattr(main, "poolHandler",
                        lambda x: [[3.0, 2.0, 0.5, 20]])
    monkeypatch.setattr(config, "MAX_GDOP", 2.5)
    monkeypatch.setattr(config, "MAX_HDOP", 1.0)
    monkeypatch.setattr(config, "MAX_DV_OPTIMISER", 0.1)
    monkeypatch.setattr(config, "MAX_SATELLITES", 10)
    x = np.array([[8000.0, 0.1, 50.0, 0.0, 4, 5, 0.5]])
    G = main.iterationProblem().evaluate(x)["G"]
    np.testing.assert_allclose(G[0], [10.0, 0.5, 1.0, 0.4])


# ---------------------------------------------------------------------------
# analyses and the pool
# ---------------------------------------------------------------------------
def test_analyses_uses_step_size_and_points(main, monkeypatch):
    fn, calls = fake_results()
    monkeypatch.setattr(main.analysis, "constellationAnalysis", fn)
    monkeypatch.setattr(config, "STEP_SIZE", 450.0)
    monkeypatch.setattr(config, "POINTS", 123)
    design = [8000.0, 0.1, 50.0, 0.0, 4, 5, 0.5]
    assert main.analyses(design) == [2.0, 1.0, 0.01, 20]
    assert calls == [(design, 450.0, 123)]


def test_analyses_gives_penalty_on_unexpected_error(main, monkeypatch,
                                                    capsys):
    def broken(design, stepSize, points):
        raise ValueError("synthetic failure")

    monkeypatch.setattr(main.analysis, "constellationAnalysis", broken)
    assert main.analyses([1, 2, 3, 4, 5, 6, 7]) == [config.PENALTY] * 4
    assert "synthetic failure" in capsys.readouterr().err


def test_pool_created_once_with_initializer_and_reused(main, monkeypatch):
    fn, calls = fake_results()
    monkeypatch.setattr(main.analysis, "constellationAnalysis", fn)
    designs = np.array([[8000.0, 0.1, 50.0, 0.0, 4, 5, 0.5],
                        [9000.0, 0.2, 60.0, 10.0, 3, 3, 0.1]])

    first = main.poolHandler(designs)
    second = main.poolHandler(designs)

    assert first == second == [[2.0, 1.0, 0.01, 20], [2.0, 1.0, 0.01, 9]]
    assert len(calls) == 4
    # one pool for all generations (P3)
    pools = [pool for c in main._test_contexts for pool in c.pools]
    assert len(pools) == 1
    pool = pools[0]
    assert pool.imap_calls == 2
    assert pool.processes == config.CPUS
    assert pool.initializer is main.orekit_setup.init_orekit
    assert pool.maxtasksperchild == config.MAX_TASKS_PER_CHILD
    assert main._test_contexts[0].method in ("forkserver", "spawn")
    # the data files are checked before any worker starts
    assert main._test_checks == [True]
    # the pool is closed when Python exits
    assert main._test_registered == [main.close_pool]


def test_pool_size_from_argument_and_close(main, monkeypatch):
    monkeypatch.setattr(config, "MAX_TASKS_PER_CHILD", 7)
    pool = main.get_pool(3)
    assert main.get_pool(5) is pool
    assert pool.processes == 3
    assert pool.maxtasksperchild == 7

    main.close_pool()
    assert pool.terminated and pool.joined
    assert main._pool is None
    # a second close does nothing
    main.close_pool()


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
    assert args.generations_dir == config.GENERATIONS_DIR
    assert args.cpus == config.CPUS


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
    assert algorithm.ref_dirs.args == (4, 200)
    assert algorithm.ref_dirs.name == "energy"
    assert algorithm.kwargs["eliminate_duplicates"] is True

    mask = ["real", "real", "real", "real", "int", "int", "real"]
    sampling = algorithm.kwargs["sampling"]
    crossover = algorithm.kwargs["crossover"]
    mutation = algorithm.kwargs["mutation"]
    for operator in (sampling, crossover, mutation):
        assert operator.mask == mask
    assert sampling.operators["real"].name == "real_random"
    assert sampling.operators["int"].name == "int_random"
    assert crossover.operators["real"].name == "real_sbx"
    assert crossover.operators["int"].name == "int_sbx"
    for op in crossover.operators.values():
        assert op.kwargs == {"prob": 0.75, "eta": 5.0}
    assert mutation.operators["real"].name == "real_pm"
    assert mutation.operators["int"].name == "int_pm"
    for op in mutation.operators.values():
        assert op.kwargs == {"eta": 10.0}

    termination = main.build_termination()
    assert (termination.tol, termination.n_last,
            termination.nth_gen) == (1e-3, 30, 5)

    run = main.new_run()
    assert run.seed == 1
    assert isinstance(run.problem, main.iterationProblem)


def test_main_creates_generations_dir_and_saves(main, monkeypatch, tmp_path):
    fn, calls = fake_results()
    monkeypatch.setattr(main.analysis, "constellationAnalysis", fn)
    target = tmp_path / "does" / "not" / "exist"

    run = main.main(["--generations-dir", str(target), "--cpus", "2"])

    # F9: the folder is made, and one file per generation is saved
    assert sorted(os.listdir(str(target))) == [
        "evolution_1.npy", "evolution_2.npy"
    ]
    assert run.n_gen == 2
    # every design of both generations was simulated through the pool
    assert len(calls) == 2 * fake_pymoo.FakeCTAEA.pop_size
    pools = [pool for c in main._test_contexts for pool in c.pools]
    assert len(pools) == 1 and pools[0].processes == 2
    # the pool is stopped at the end of the run
    assert pools[0].terminated and main._pool is None

    saved, = np.load(str(target / "evolution_2.npy"),
                     allow_pickle=True).flatten()
    assert saved.n_gen == 2
    assert isinstance(saved.problem, main.iterationProblem)
    np.testing.assert_array_equal(saved.F, run.F)


def test_main_existing_dir_is_kept(main, monkeypatch, tmp_path):
    fn, _ = fake_results()
    monkeypatch.setattr(main.analysis, "constellationAnalysis", fn)
    (tmp_path / "keep.txt").write_text("synthetic")
    main.main(["--generations-dir", str(tmp_path)])
    assert (tmp_path / "keep.txt").exists()
    assert (tmp_path / "evolution_2.npy").exists()


def test_main_resume(main, monkeypatch, tmp_path):
    fn, calls = fake_results()
    monkeypatch.setattr(main.analysis, "constellationAnalysis", fn)

    run = main.new_run()
    run.max_gen = 4
    run.next()
    run.next()
    path = main.save_generation(run, str(tmp_path))
    assert os.path.basename(path) == "evolution_2.npy"
    del calls[:]

    out = tmp_path / "resumed"
    resumed = main.main(["--resume", path, "--generations-dir", str(out)])
    assert resumed.n_gen == 4
    assert sorted(os.listdir(str(out))) == [
        "evolution_3.npy", "evolution_4.npy"
    ]
    assert len(calls) == 2 * fake_pymoo.FakeCTAEA.pop_size


def test_load_run_adopts_problem_saved_from_script(main, tmp_path,
                                                   monkeypatch):
    """Old files refer to __main__.iterationProblem; after loading, the
    problem must use the pool of the module main."""
    script = types.ModuleType("fake_script_main")

    class iterationProblem(fake_pymoo.Problem):
        pass

    iterationProblem.__module__ = "fake_script_main"
    iterationProblem.__qualname__ = "iterationProblem"
    script.iterationProblem = iterationProblem
    monkeypatch.setitem(sys.modules, "fake_script_main", script)

    run = fake_pymoo.FakeCTAEA()
    run.setup(iterationProblem(n_var=7, n_obj=4, n_constr=4,
                               xl=np.zeros(7), xu=np.ones(7)))
    run.n_gen = 5
    path = str(tmp_path / "evolution_5.npy")
    np.save(path, run)

    loaded = main.load_run(path)
    assert type(loaded.problem) is main.iterationProblem
    assert loaded.n_gen == 5


def test_saved_generation_refers_to_module_main(main, tmp_path):
    """New files must name main.iterationProblem, not __main__."""
    run = main.new_run()
    path = main.save_generation(run, str(tmp_path))
    with open(path, "rb") as handle:
        data = handle.read()
    assert b"__main__" not in data
    assert b"iterationProblem" in data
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
        "    def imap(self, f, items, chunksize=1):\n"
        "        return (f(i) for i in items)\n"
        "    def terminate(self): pass\n"
        "    def join(self): pass\n"
        "class Context(object):\n"
        "    Pool = Pool\n"
        "multiprocessing.get_context = lambda method: Context()\n"
        "import analysis, orekit_setup\n"
        "analysis.constellationAnalysis = lambda d, s, p: [1.0, 1.0, 0.0, 9]\n"
        "orekit_setup.check_data_files = lambda: None\n"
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
