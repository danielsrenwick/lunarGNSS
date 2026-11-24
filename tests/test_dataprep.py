"""Tests for dataPrep.py (fixes F8, F11, M2, M3 and M7).

All the data is synthetic. pymoo is replaced by tests/fakes/fake_pymoo.py,
which copies the PBI decomposition of pymoo 0.4.2.2.
"""
import os
import re
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import config
import dataPrep
from fakes import fake_pymoo
from fakes.fake_pymoo import FakeRun

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COLUMNS = dataPrep.X_COLUMNS + dataPrep.F_COLUMNS


@pytest.fixture(autouse=True)
def fake_pymoo_installed(monkeypatch):
    return fake_pymoo.install(monkeypatch)


def design(f, x=None):
    """One synthetic design: variables x (7 values) and objectives f (4 values)."""
    if x is None:
        x = [10000.0, 0.01, 50.0, 10.0, 5, 6, 0.5]
    return list(x) + list(f)


def frame(rows):
    return pd.DataFrame(rows, columns=COLUMNS, dtype=float)


def pbi(F_norm):
    """PBI value with the weights and theta of dataPrep.py."""
    decomp = fake_pymoo.get_decomposition("pbi", theta=dataPrep.THETA, eps=0)
    return np.ravel(decomp.do(np.asarray(F_norm, dtype=float), dataPrep.WEIGHTS))


def old_per_generation(generations):
    """The old algorithm of dataPrep.py: normalise each generation by its own
    maximum, then filter and remove duplicates."""
    parts = []
    for gen in generations:
        F = gen[dataPrep.F_COLUMNS].to_numpy(dtype=float)
        part = gen.copy()
        part['Decomp'] = pbi(F / F.max(axis=0))
        parts.append(part)
    results = pd.concat(parts, ignore_index=True)
    results = results[results['GDoP'].between(0, 10)]
    results = results[results['HDoP'].between(0, 10)]
    results = results[results['dV'].between(0, 0.1)]
    results = results[results['T'].between(0, 60)]
    return results.drop_duplicates(subset=COLUMNS)


def decomp_of(results, a):
    """Decomp value of the design with semi-major axis a."""
    row = results[results['a'] == a]
    assert len(row) == 1
    return float(row['Decomp'].iloc[0])


# ---------------------------------------------------------------------------
# the fake PBI (sanity checks against values calculated by hand)
# ---------------------------------------------------------------------------
def test_fake_pbi_matches_hand_calculation():
    decomp = fake_pymoo.get_decomposition("pbi", theta=0.5, eps=0)
    # on the weight vector: d1 = |F|, d2 = 0
    assert decomp.do(np.array([[3.0, 4.0]]), np.array([3.0, 4.0]))[0] == pytest.approx(5.0)
    # perpendicular to the weight vector: d1 = 0, d2 = |F|
    assert decomp.do(np.array([[0.0, 2.0]]), np.array([1.0, 0.0]))[0] == pytest.approx(1.0)
    # 45 degrees: d1 = d2 = 1
    assert decomp.do(np.array([[1.0, 1.0]]), np.array([1.0, 0.0]))[0] == pytest.approx(1.5)


# ---------------------------------------------------------------------------
# F8: one normalisation over all generations
# ---------------------------------------------------------------------------
def test_per_generation_normalisation_inverts_order_but_new_code_does_not():
    # design A dominates design B (B is 20 % worse in every objective)
    a = design([2.0, 1.0, 0.01, 20.0], x=[11000.0, 0.01, 50.0, 10.0, 4, 5, 0.5])
    b = design([2.4, 1.2, 0.012, 24.0], x=[12000.0, 0.01, 50.0, 10.0, 4, 6, 0.5])
    # a poor design that is in the same generation as B
    d = design([9.0, 9.0, 0.09, 50.0], x=[13000.0, 0.01, 50.0, 10.0, 5, 10, 0.5])
    gen1 = frame([a])
    gen2 = frame([b, d])

    old = old_per_generation([gen1, gen2])
    # old method: A is the maximum of its own generation, so it is scaled
    # to (1, 1, 1, 1), and B is scaled down by D: the dominated design wins
    assert decomp_of(old, 11000.0) > decomp_of(old, 12000.0)

    new = dataPrep.build_results(pd.concat([gen1, gen2], ignore_index=True))
    assert decomp_of(new, 11000.0) < decomp_of(new, 12000.0)
    # PBI is linear in F along a ray from the origin, so B = 1.2 A gives
    # exactly 1.2 times the Decomp value of A
    assert decomp_of(new, 12000.0) == pytest.approx(1.2 * decomp_of(new, 11000.0))


def test_proportionally_dominated_designs_always_rank_lower():
    # random synthetic generations; each pair (A, B = c * A, c > 1) is put
    # in two different generations with random other designs
    rng = np.random.default_rng(12345)
    rows_by_gen = [[] for _ in range(6)]
    pairs = []
    a_value = 5000.0
    for k in range(40):
        f_a = np.array([rng.uniform(1, 6), rng.uniform(0.5, 5),
                        rng.uniform(0.001, 0.06), rng.integers(9, 40)])
        c = rng.uniform(1.01, 1.5)
        f_b = f_a * c
        ga, gb = rng.choice(len(rows_by_gen), size=2, replace=False)
        rows_by_gen[ga].append(design(f_a, x=[a_value, 0, 0, 0, 3, 3, 0]))
        rows_by_gen[gb].append(design(f_b, x=[a_value + 1, 0, 0, 0, 3, 3, 0]))
        pairs.append((a_value, a_value + 1))
        a_value += 10.0
    for g in range(len(rows_by_gen)):
        for _ in range(5):
            f = [rng.uniform(1, 10), rng.uniform(0.5, 10),
                 rng.uniform(0, 0.1), rng.integers(9, 61)]
            rows_by_gen[g].append(design(f, x=[rng.uniform(40000, 50000), 0, 0, 0, 3, 3, 0]))

    df = frame([row for rows in rows_by_gen for row in rows])
    new = dataPrep.build_results(df)
    for a_a, a_b in pairs:
        assert decomp_of(new, a_a) < decomp_of(new, a_b)


def test_identical_objectives_get_identical_decomp_across_generations():
    # the same objectives found in two generations (with different
    # variables) must get the same Decomp value
    f = [3.0, 1.5, 0.02, 24.0]
    gen1 = frame([design(f, x=[20000.0, 0, 0, 0, 4, 6, 0.1]),
                  design([9.0, 9.0, 0.09, 60.0], x=[21000.0, 0, 0, 0, 6, 10, 0])])
    gen2 = frame([design(f, x=[22000.0, 0, 0, 0, 4, 6, 0.2]),
                  design([3.5, 2.0, 0.03, 30.0], x=[23000.0, 0, 0, 0, 5, 6, 0])])
    new = dataPrep.build_results(pd.concat([gen1, gen2], ignore_index=True))
    assert decomp_of(new, 20000.0) == decomp_of(new, 22000.0)
    old = old_per_generation([gen1, gen2])
    assert decomp_of(old, 20000.0) != decomp_of(old, 22000.0)


def test_decomp_uses_max_of_filtered_designs():
    rows = [design([2.0, 1.0, 0.02, 12.0], x=[1.0, 0, 0, 0, 3, 4, 0]),
            design([4.0, 2.0, 0.05, 24.0], x=[2.0, 0, 0, 0, 4, 6, 0]),
            # failed design with penalty values: removed before normalising
            design([1e6, 1e6, 1e6, 30.0], x=[3.0, 0, 0, 0, 5, 6, 0])]
    new = dataPrep.build_results(frame(rows))
    F = np.array([[2.0, 1.0, 0.02, 12.0], [4.0, 2.0, 0.05, 24.0]])
    expected = pbi(F / F.max(axis=0))
    np.testing.assert_allclose(new['Decomp'].to_numpy(), expected)


def test_pbi_is_not_pareto_monotone_in_general():
    # documents a limit of the method: with theta = 0.5 and these weights a
    # design with a worse dV can get a LOWER (better) PBI value, because it
    # is nearer to the weight vector. Consistent normalisation cannot fix this.
    better = np.array([[1.0, 1.0, 0.0, 1.0]])
    worse_dv = np.array([[1.0, 1.0, 0.3, 1.0]])
    assert pbi(worse_dv)[0] < pbi(better)[0]


# ---------------------------------------------------------------------------
# filters (M2, M3) and duplicates
# ---------------------------------------------------------------------------
def test_filters_keep_designs_within_limits_only():
    ok = [3.0, 1.5, 0.02, 24.0]
    rows = {
        1.0: ok,                                         # kept
        2.0: [config.MAX_GDOP, config.MAX_HDOP,          # kept: limits included
              config.MAX_DV_REPORT, config.MAX_SATELLITES],
        3.0: [0.0, 0.0, 0.0, 0.0],                       # kept: lower limits
        4.0: [config.MAX_GDOP + 0.1, 1.5, 0.02, 24.0],   # GDoP too high
        5.0: [3.0, config.MAX_HDOP + 0.1, 0.02, 24.0],   # HDoP too high
        6.0: [3.0, 1.5, 0.5, 24.0],                      # dV above report limit
        7.0: [3.0, 1.5, 0.02, config.MAX_SATELLITES + 1],  # too many satellites
        8.0: [-1.0, 1.5, 0.02, 24.0],                    # negative GDoP
        9.0: [config.PENALTY] * 3 + [24.0],              # failed simulation
        10.0: [np.nan, 1.5, 0.02, 24.0],                 # NaN
    }
    df = frame([design(f, x=[a, 0, 0, 0, 3, 3, 0]) for a, f in rows.items()])
    new = dataPrep.build_results(df)
    assert sorted(new['a']) == [1.0, 2.0, 3.0]


def test_dv_report_limit_is_tighter_than_optimiser_limit():
    # M3: the two limits come from config.py
    assert config.MAX_DV_REPORT < config.MAX_DV_OPTIMISER
    df = frame([design([3.0, 1.5, config.MAX_DV_OPTIMISER, 24.0])])
    assert len(dataPrep.build_results(df)) == 0


def test_duplicates_are_removed():
    row = design([3.0, 1.5, 0.02, 24.0])
    other = design([4.0, 2.0, 0.03, 30.0], x=[15000.0, 0, 0, 0, 5, 6, 0])
    df = frame([row, other, row, row])
    new = dataPrep.build_results(df)
    assert len(new) == 2
    assert list(new.columns) == COLUMNS + ['Decomp']
    assert list(new.index) == [0, 1]


def test_empty_after_filter_gives_empty_table():
    df = frame([design([50.0, 50.0, 1.0, 100.0])])
    new = dataPrep.build_results(df)
    assert len(new) == 0
    assert list(new.columns) == COLUMNS + ['Decomp']


# ---------------------------------------------------------------------------
# load_generations (F11) with synthetic pickled generation files
# ---------------------------------------------------------------------------
def write_generation(folder, n, X, F):
    # main.py saves each generation as np.save("evolution_%d" % n, run)
    np.save(os.path.join(str(folder), "evolution_%d" % n), FakeRun(X, F))


def synthetic_generations(folder, numbers):
    for n in numbers:
        X = np.array([[1000.0 * n, 0.0, 10.0, 20.0, 3, 4, 0.5],
                      [1000.0 * n + 1, 0.1, 20.0, 30.0, 4, 5, 0.25]])
        F = np.array([[n, 1.0, 0.01, 12.0], [n + 0.5, 2.0, 0.02, 20.0]])
        write_generation(folder, n, X, F)


def test_load_generations_reads_range_in_numeric_order(tmp_path):
    synthetic_generations(tmp_path, range(1, 13))
    df = dataPrep.load_generations(str(tmp_path), first=2, last=11)
    assert list(df.columns) == COLUMNS
    assert len(df) == 2 * 10
    assert list(df['GDoP'][::2]) == [float(n) for n in range(2, 12)]
    assert df.dtypes.map(lambda t: t == np.float64).all()


def test_load_generations_default_range(tmp_path):
    synthetic_generations(tmp_path, range(1, 9))
    df = dataPrep.load_generations(str(tmp_path))
    # by default the first five generations are ignored
    assert sorted(set(df['GDoP'][::2])) == [6.0, 7.0, 8.0]


def test_load_generations_skips_missing_and_empty(tmp_path):
    synthetic_generations(tmp_path, [6, 8])
    # a generation without a feasible design: pymoo gives X = F = None
    write_generation(tmp_path, 9, None, None)
    df = dataPrep.load_generations(str(tmp_path), first=6, last=9)
    assert sorted(set(df['GDoP'][::2])) == [6.0, 8.0]


def test_load_generations_without_files_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        dataPrep.load_generations(str(tmp_path))


def test_no_dataframe_append_and_one_concat(tmp_path, monkeypatch):
    synthetic_generations(tmp_path, range(1, 21))

    def forbidden(*args, **kwargs):
        raise AssertionError("DataFrame.append must not be used")

    monkeypatch.setattr(pd.DataFrame, "append", forbidden, raising=False)
    calls = []
    real_concat = pd.concat

    def counting_concat(*args, **kwargs):
        calls.append(1)
        return real_concat(*args, **kwargs)

    monkeypatch.setattr(dataPrep.pd, "concat", counting_concat)
    df = dataPrep.load_generations(str(tmp_path), first=1, last=20)
    dataPrep.build_results(df)
    assert len(df) == 40
    assert len(calls) == 1


# ---------------------------------------------------------------------------
# main() and M7
# ---------------------------------------------------------------------------
def test_main_writes_csv(tmp_path):
    gens = tmp_path / "gens"
    gens.mkdir()
    synthetic_generations(gens, range(1, 10))
    out = tmp_path / "out" / "results.csv"
    dataPrep.main(["--generations-dir", str(gens), "--first", "3",
                   "--last", "7", "--output", str(out)])
    written = pd.read_csv(str(out))
    assert list(written.columns) == COLUMNS + ['Decomp']
    assert sorted(set(written['GDoP'].round(1))) == [3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5]


def test_import_does_not_start_jvm_or_import_main():
    code = ("import sys, dataPrep; "
            "print(sorted(m for m in ('main', 'orekit', 'pymoo') if m in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO_DIR,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         universal_newlines=True, check=True)
    assert out.stdout.strip() == "[]"


def test_source_has_no_dataframe_append():
    with open(os.path.join(REPO_DIR, "dataPrep.py")) as handle:
        source = handle.read()
    assert "results.append(" not in source
    # M7: no import of main.py at module level (it would load pymoo and
    # the Orekit modules). The only import of main is the lazy one inside
    # _alias_old_problem_class(), for old generation files
    assert not re.search(r"^(import main\b|from main import)", source, re.M)
    lazy = re.findall(r"^\s+(?:import main\b|from main import).*$", source, re.M)
    assert len(lazy) == 1


# ---------------------------------------------------------------------------
# old generation files (R-pipe-1 / R-tests-4)
# ---------------------------------------------------------------------------
@pytest.fixture
def old_generation_file(tmp_path, monkeypatch):
    """A synthetic generation file whose problem object is pickled as
    __main__.iterationProblem, as the old main.py wrote it.

    Returns (folder, fake main module). The fake main module stands in for
    main.py, so that the test needs neither pymoo nor main's imports.
    """
    import __main__
    import types

    # the class as the old script defined it, in the __main__ namespace
    old_class = type("iterationProblem", (), {"__module__": "__main__"})
    monkeypatch.setattr(__main__, "iterationProblem", old_class, raising=False)
    run = FakeRun(np.array([[7000.0, 0.0, 10.0, 20.0, 3, 4, 0.5]]),
                  np.array([[2.0, 1.0, 0.01, 12.0]]))
    run.problem = old_class()
    np.save(os.path.join(str(tmp_path), "evolution_6"), run)
    with open(os.path.join(str(tmp_path), "evolution_6.npy"), "rb") as handle:
        assert b"__main__" in handle.read()

    # dataPrep runs as a script with no iterationProblem in __main__.
    # monkeypatch puts back the state from before the test afterwards
    monkeypatch.delattr(__main__, "iterationProblem")

    new_class = type("iterationProblem", (), {"__module__": "main"})
    fake_main = types.ModuleType("main")
    fake_main.iterationProblem = new_class
    monkeypatch.setitem(sys.modules, "main", fake_main)
    return tmp_path, fake_main


def test_old_generation_files_still_load(old_generation_file):
    folder, fake_main = old_generation_file
    df = dataPrep.load_generations(str(folder), first=6, last=6)
    assert len(df) == 1
    assert df['a'].iloc[0] == 7000.0
    run = dataPrep.load_run(os.path.join(str(folder), "evolution_6.npy"))
    assert isinstance(run.problem, fake_main.iterationProblem)


def test_old_generation_file_without_main_gives_clear_error(
        old_generation_file, monkeypatch):
    folder, _ = old_generation_file
    # main cannot be imported: None in sys.modules makes import fail
    monkeypatch.setitem(sys.modules, "main", None)
    with pytest.raises(RuntimeError, match="older main.py"):
        dataPrep.load_generations(str(folder), first=6, last=6)


def test_new_generation_files_do_not_import_main(tmp_path, monkeypatch):
    synthetic_generations(tmp_path, [6])
    monkeypatch.setitem(sys.modules, "main", None)
    df = dataPrep.load_generations(str(tmp_path), first=6, last=6)
    assert len(df) == 2


def test_other_attribute_errors_are_not_hidden(tmp_path, monkeypatch):
    def broken(*args, **kwargs):
        raise AttributeError("something else")

    synthetic_generations(tmp_path, [6])
    monkeypatch.setattr(dataPrep.np, "load", broken)
    with pytest.raises(AttributeError, match="something else"):
        dataPrep.load_generations(str(tmp_path), first=6, last=6)
