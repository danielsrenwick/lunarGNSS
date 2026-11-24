"""Tests for dataPrep.py (fixes F8, F11, M2, M3 and M7).

All the data is synthetic. pymoo is replaced by tests/fakes/fake_pymoo.py,
which copies the PBI decomposition of pymoo 0.6.2. The tests that use the
fixture real_pymoo use the real pymoo 0.6 instead (they are skipped when it
is not installed).
"""
import os
import re
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import yaml

import config
import dataPrep
from fakes import fake_pymoo
from fakes.fake_pymoo import FakeRun

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COLUMNS = dataPrep.X_COLUMNS + dataPrep.F_COLUMNS


@pytest.fixture(autouse=True)
def fake_pymoo_installed(request, monkeypatch):
    if "real_pymoo" in request.fixturenames:
        return None
    return fake_pymoo.install(monkeypatch)


@pytest.fixture
def real_pymoo():
    pymoo = pytest.importorskip("pymoo")
    from pymoo.version import __version__
    if tuple(int(n) for n in __version__.split(".")[:2]) < (0, 6):
        pytest.skip("needs pymoo 0.6, found %s" % __version__)
    return pymoo


def design(f, x=None):
    """One synthetic design: variables x (7 values) and objectives f (4 values)."""
    if x is None:
        x = [10000.0, 0.01, 50.0, 10.0, 5, 6, 0.5]
    return list(x) + list(f)


def frame(rows):
    return pd.DataFrame(rows, columns=COLUMNS, dtype=float)


def pbi(F_norm):
    """PBI value with the weights and theta of dataPrep.py."""
    decomp = fake_pymoo.PBI(theta=config.settings.results.theta, eps=0.0)
    return np.ravel(decomp.do(np.asarray(F_norm, dtype=float), np.asarray(config.settings.results.weights)))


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
    decomp = fake_pymoo.PBI(theta=0.5, eps=0.0)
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


def test_proportionally_dominated_designs_always_rank_lower(monkeypatch):
    # the synthetic designs have HDoP up to 10, the old limit
    monkeypatch.setattr(config.settings.constraints, "max_hdop", 10.0)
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


def test_pbi_is_not_pareto_monotone_in_general(monkeypatch):
    # documents a limit of the method: with theta = 0.5 and unequal weights
    # (the old default 0.3, 0.3, 0.1, 0.3) a design with a worse dV can get
    # a LOWER (better) PBI value, because it is nearer to the weight
    # vector. Consistent normalisation cannot fix this
    monkeypatch.setattr(config.settings.results, "weights",
                        (0.3, 0.3, 0.1, 0.3))
    better = np.array([[1.0, 1.0, 0.0, 1.0]])
    worse_dv = np.array([[1.0, 1.0, 0.3, 1.0]])
    assert pbi(worse_dv)[0] < pbi(better)[0]


def test_pbi_with_equal_weights_prefers_the_better_design():
    # with the default equal weights and theta = 0.5, a worse value of one
    # objective moves d1 by delta / 2 and d2 by at most delta * sqrt(3) / 2,
    # so the PBI value grows by at least delta * (1 - sqrt(3) / 2) / 2
    assert config.settings.results.weights == (0.25, 0.25, 0.25, 0.25)
    assert config.settings.results.theta == 0.5
    rng = np.random.default_rng(3)
    for _ in range(200):
        better = rng.uniform(0.0, 1.0, (1, 4))
        worse = better.copy()
        worse[0, rng.integers(4)] += rng.uniform(0.01, 0.5)
        assert pbi(worse)[0] > pbi(better)[0]


# ---------------------------------------------------------------------------
# filters (M2, M3) and duplicates
# ---------------------------------------------------------------------------
def test_filters_keep_designs_within_limits_only(monkeypatch):
    monkeypatch.setattr(config.settings.constraints, "max_satellites", 60)
    ok = [3.0, 1.5, 0.02, 24.0]
    rows = {
        1.0: ok,                                         # kept
        2.0: [config.settings.constraints.max_gdop, config.settings.constraints.max_hdop,          # kept: limits included
              config.settings.results.max_dv_per_year, config.settings.constraints.max_satellites],
        3.0: [0.0, 0.0, 0.0, 0.0],                       # kept: lower limits
        4.0: [config.settings.constraints.max_gdop + 0.1, 1.5, 0.02, 24.0],   # GDoP too high
        5.0: [3.0, config.settings.constraints.max_hdop + 0.1, 0.02, 24.0],   # HDoP too high
        6.0: [3.0, 1.5, 5.0, 24.0],                      # dV above report limit
        7.0: [3.0, 1.5, 0.02, config.settings.constraints.max_satellites + 1],  # too many satellites
        8.0: [-1.0, 1.5, 0.02, 24.0],                    # negative GDoP
        9.0: [config.settings.constraints.penalty] * 3 + [24.0],              # failed simulation
        10.0: [np.nan, 1.5, 0.02, 24.0],                 # NaN
    }
    df = frame([design(f, x=[a, 0, 0, 0, 3, 3, 0]) for a, f in rows.items()])
    new = dataPrep.build_results(df)
    assert sorted(new['a']) == [1.0, 2.0, 3.0]


def test_dv_report_limit_is_tighter_than_optimiser_limit():
    # M3: the two limits come from config.py
    assert config.settings.results.max_dv_per_year < config.settings.constraints.max_dv_per_year
    df = frame([design([3.0, 1.5, config.settings.constraints.max_dv_per_year, 24.0])])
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


def test_main_reads_the_config_option(tmp_path, monkeypatch):
    # a synthetic settings file with its own generations folder, first
    # generation and output file (relative to the settings file)
    import yaml
    saved = {name: getattr(config.settings, name)
             for name in config.Settings.model_fields}
    monkeypatch.delenv(config.CONFIG_ENV, raising=False)
    data = yaml.safe_load(open(config.DEFAULT_CONFIG_FILE, encoding="utf-8"))
    for key in ("orekit", "gravity"):
        data[key] = {k: (os.path.join(REPO_DIR, v) if k in ("data_file",
                                                          "data_dir") else v)
                     for k, v in data[key].items()}
    data["optimiser"]["generations_dir"] = "gens"
    data["results"]["first_generation"] = 5
    data["results"]["output"] = "out/table.csv"
    settings_file = tmp_path / "settings.yaml"
    settings_file.write_text(yaml.safe_dump(data), encoding="utf-8")
    (tmp_path / "gens").mkdir()
    synthetic_generations(tmp_path / "gens", range(1, 10))
    try:
        results = dataPrep.main(["--config", str(settings_file)])
        written = pd.read_csv(str(tmp_path / "out" / "table.csv"))
        assert len(written) == len(results) > 0
        # generations 5 to 9 only
        assert sorted(set(written['GDoP'].round(1)))[0] == 5.0
    finally:
        for name, value in saved.items():
            setattr(config.settings, name, value)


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
    # M7: no import of main.py (it would load pymoo and the Orekit
    # modules). The old lazy import for the pymoo 0.4 files is removed too
    assert not re.search(r"^\s*(import main\b|from main import)", source, re.M)
    assert "_alias_old_problem_class" not in source
    assert "pymoo.factory" not in source


# ---------------------------------------------------------------------------
# the PBI decomposition of pymoo 0.6
# ---------------------------------------------------------------------------
def test_pbi_decomposition_uses_pymoo_06_pbi(fake_pymoo_installed):
    decomp = dataPrep.pbi_decomposition(0.5)
    assert isinstance(decomp, fake_pymoo_installed.PBI)
    assert (decomp.theta, decomp.eps) == (0.5, 0.0)
    # do() puts the ideal point, and so the utopian point, at the origin
    decomp.do(np.array([[1.0, 2.0, 3.0, 4.0]]), np.asarray(config.settings.results.weights))
    np.testing.assert_array_equal(decomp.utopian_point, np.zeros(4))


def test_real_pbi_matches_fake_pbi(real_pymoo):
    from pymoo.decomposition.pbi import PBI
    decomp = dataPrep.pbi_decomposition(config.settings.results.theta)
    assert isinstance(decomp, PBI)
    rng = np.random.default_rng(7)
    F = rng.uniform(0.0, 1.0, size=(50, 4))
    real = np.ravel(decomp.do(F, np.asarray(config.settings.results.weights)))
    np.testing.assert_allclose(real, pbi(F), rtol=1e-12, atol=1e-12)
    # the ideal point defaults to zeros, as in pymoo 0.4
    np.testing.assert_array_equal(decomp.ideal_point, np.zeros(4))
    np.testing.assert_array_equal(decomp.utopian_point, np.zeros(4))
    # the hand calculation of test_fake_pbi_matches_hand_calculation
    assert decomp.do(np.array([[1.0, 1.0]]), np.array([1.0, 0.0]))[0] == (
        pytest.approx(1.5))


def test_real_build_results_matches_fake(real_pymoo, monkeypatch):
    rows = [design([2.0, 1.0, 0.02, 12.0], x=[1.0, 0, 0, 0, 3, 4, 0]),
            design([4.0, 2.0, 0.05, 24.0], x=[2.0, 0, 0, 0, 4, 6, 0]),
            design([3.0, 6.0, 0.01, 30.0], x=[3.0, 0, 0, 0, 5, 6, 0])]
    real = dataPrep.build_results(frame(rows))
    with monkeypatch.context() as patch:
        fake_pymoo.install(patch)
        fake = dataPrep.build_results(frame(rows))
    pd.testing.assert_frame_equal(real, fake)


# ---------------------------------------------------------------------------
# generation files written by pymoo 0.4 (for example generationsOld/)
# ---------------------------------------------------------------------------
def write_pickle_with_class(path, module_name, class_name, monkeypatch):
    """Writes a synthetic generation file whose run object is an instance
    of module_name.class_name. The module exists only while the file is
    written, as a pymoo 0.4 module does not exist with pymoo 0.6."""
    import types
    module = types.ModuleType(module_name)
    cls = type(class_name, (FakeRun,), {"__module__": module_name})
    setattr(module, class_name, cls)
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, module_name, module)
        run = cls(np.array([[7000.0, 0.0, 10.0, 20.0, 3, 4, 0.5]]),
                  np.array([[2.0, 1.0, 0.01, 12.0]]))
        np.save(path, run)
    with open(path, "rb") as handle:
        assert module_name.encode() in handle.read()


def test_pymoo04_file_gives_clear_error(tmp_path, monkeypatch):
    # the first class in a pymoo 0.4 file is pymoo.algorithms.ctaea.CTAEA
    path = os.path.join(str(tmp_path), "evolution_6.npy")
    write_pickle_with_class(path, "pymoo.algorithms.ctaea", "CTAEA",
                            monkeypatch)
    with pytest.raises(dataPrep.Pymoo04FileError,
                       match=r"written by pymoo 0\.4.*again with main\.py"):
        dataPrep.load_generations(str(tmp_path), first=6, last=6)
    with pytest.raises(dataPrep.Pymoo04FileError) as info:
        dataPrep.load_run(path)
    assert path in str(info.value)
    assert isinstance(info.value.__cause__, ModuleNotFoundError)
    assert issubclass(dataPrep.Pymoo04FileError, RuntimeError)


def test_pymoo04_class_in_existing_module_gives_clear_error(tmp_path,
                                                            monkeypatch):
    # a pymoo 0.4 class whose module still exists in pymoo 0.6
    import types
    path = os.path.join(str(tmp_path), "evolution_6.npy")
    write_pickle_with_class(path, "pymoo.util.misc", "OldClass", monkeypatch)
    misc = types.ModuleType("pymoo.util.misc")
    monkeypatch.setitem(sys.modules, "pymoo.util.misc", misc)
    with pytest.raises(dataPrep.Pymoo04FileError) as info:
        dataPrep.load_run(path)
    assert isinstance(info.value.__cause__, AttributeError)


def test_missing_pymoo_is_not_reported_as_pymoo04(tmp_path, monkeypatch):
    path = os.path.join(str(tmp_path), "evolution_6.npy")
    write_pickle_with_class(path, "pymoo.algorithms.moo.ctaea", "CTAEA",
                            monkeypatch)
    # pymoo itself cannot be imported: None in sys.modules makes import fail
    monkeypatch.setitem(sys.modules, "pymoo", None)
    with pytest.raises(ModuleNotFoundError) as info:
        dataPrep.load_run(path)
    assert not isinstance(info.value, dataPrep.Pymoo04FileError)


def test_other_missing_modules_are_not_hidden(tmp_path, monkeypatch):
    path = os.path.join(str(tmp_path), "evolution_6.npy")
    write_pickle_with_class(path, "synthetic_missing_module", "Run",
                            monkeypatch)
    with pytest.raises(ModuleNotFoundError, match="synthetic_missing_module"):
        dataPrep.load_run(path)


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


def test_is_pymoo04_error_cases():
    import types
    assert dataPrep._is_pymoo04_error(
        ModuleNotFoundError("x", name="pymoo.model"))
    assert not dataPrep._is_pymoo04_error(ModuleNotFoundError("x", name="pymoo"))
    assert not dataPrep._is_pymoo04_error(ModuleNotFoundError("x", name=None))
    assert not dataPrep._is_pymoo04_error(
        ModuleNotFoundError("x", name="pymoo_other.model"))
    # Python 3.14: the module is in error.obj
    assert dataPrep._is_pymoo04_error(AttributeError(
        "no attribute", name="X", obj=types.ModuleType("pymoo.util.misc")))
    assert not dataPrep._is_pymoo04_error(AttributeError(
        "no attribute", name="X", obj=types.ModuleType("main")))
    # an AttributeError without obj: only the message is used
    assert dataPrep._is_pymoo04_error(AttributeError(
        "Can't get attribute 'X' on <module 'pymoo.util.misc' from 'f.py'>"))
    assert not dataPrep._is_pymoo04_error(AttributeError("something else"))
    assert not dataPrep._is_pymoo04_error(ValueError("pymoo.model"))


# ---------------------------------------------------------------------------
# explicit parameters: the limits are arguments, read once by main()
# ---------------------------------------------------------------------------
def test_design_limits_from_settings():
    s = config.settings
    assert dataPrep.design_limits(s) == {
        "max_gdop": s.constraints.max_gdop,
        "max_hdop": s.constraints.max_hdop,
        "max_dv_per_year": s.results.max_dv_per_year,
        "max_satellites": s.constraints.max_satellites,
        "max_apoapsis": s.constraints.max_apoapsis,
    }


def test_design_limits_take_max_dv_from_the_results_settings(tmp_path):
    run = config.read_settings(stored_settings(tmp_path, 4.0, 0.05))
    limits = dataPrep.design_limits(run, config.settings)
    assert limits["max_gdop"] == 4.0
    assert limits["max_dv_per_year"] == config.settings.results.max_dv_per_year
    assert dataPrep.design_limits(run)["max_dv_per_year"] == 0.05


def test_filter_designs_takes_the_limits(monkeypatch):
    from fakes.no_settings import forbid_settings
    forbid_settings(monkeypatch, dataPrep)
    rows = {
        1.0: [2.0, 1.0, 0.1, 10.0],    # kept: on every limit
        2.0: [2.1, 1.0, 0.1, 10.0],    # GDoP too high
        3.0: [2.0, 1.1, 0.1, 10.0],    # HDoP too high
        4.0: [2.0, 1.0, 0.11, 10.0],   # dV too high
        5.0: [2.0, 1.0, 0.1, 11.0],    # too many satellites
    }
    df = frame([design(f, x=[a, 0, 0, 0, 3, 3, 0]) for a, f in rows.items()])
    kept = dataPrep.filter_designs(df, max_gdop=2.0, max_hdop=1.0,
                                   max_dv_per_year=0.1, max_satellites=10,
                                   max_apoapsis=None)
    assert list(kept['a']) == [1.0]
    limits = {"max_gdop": 2.0, "max_hdop": 1.0, "max_dv_per_year": 0.1,
              "max_satellites": 10, "max_apoapsis": None}
    results = dataPrep.build_results(df, [0.25] * 4, 5.0, limits)
    assert list(results['a']) == [1.0]


def test_main_reads_the_settings_once_and_passes_them(monkeypatch, tmp_path):
    seen = []
    designs = frame([design([3.0, 1.5, 0.02, 24.0])])
    monkeypatch.setattr(dataPrep, "load_generations",
                        lambda folder, first, last: designs)

    def spy(df, weights=None, theta=None, limits=None):
        seen.append((weights, theta, limits))
        return df.assign(Decomp=0.0)

    monkeypatch.setattr(dataPrep, "build_results", spy)
    # a folder without stored settings: the limits of the settings file
    dataPrep.main(["--output", str(tmp_path / "results.csv"),
                   "--generations-dir", str(tmp_path)])
    s = config.settings
    assert seen == [(s.results.weights, s.results.theta,
                     dataPrep.design_limits(s))]


def stored_settings(folder, max_gdop, max_dv_per_year):
    """Writes synthetic settings of a run, as main.py stores them."""
    values = config.read_settings(config.DEFAULT_CONFIG_FILE)
    values.constraints.max_gdop = max_gdop
    values.results.max_dv_per_year = max_dv_per_year
    return config.dump_settings(values, str(folder / "settings.yaml"))


def spy_on_limits(monkeypatch):
    seen = []
    designs = frame([design([3.0, 1.5, 0.02, 24.0])])
    monkeypatch.setattr(dataPrep, "load_generations",
                        lambda folder, first, last: designs)

    def spy(df, weights=None, theta=None, limits=None):
        seen.append((weights, theta, limits))
        return df.assign(Decomp=0.0)

    monkeypatch.setattr(dataPrep, "build_results", spy)
    return seen


def test_main_takes_the_limits_stored_with_the_run(monkeypatch, tmp_path,
                                                   capsys):
    seen = spy_on_limits(monkeypatch)
    path = stored_settings(tmp_path, 4.0, 0.05)
    dataPrep.main(["--generations-dir", str(tmp_path),
                   "--output", str(tmp_path / "results.csv")])
    s = config.settings
    # the constraint limits of the run; the whole results section (the
    # weights, theta and max_dv_per_year) of the settings file
    assert seen == [(s.results.weights, s.results.theta,
                     dataPrep.design_limits(config.read_settings(path), s))]
    assert seen[0][2]["max_gdop"] == 4.0
    assert seen[0][2]["max_dv_per_year"] == s.results.max_dv_per_year != 0.05
    assert path in capsys.readouterr().out
    # the shared settings did not change
    assert s.constraints.max_gdop == 10.0


def test_main_config_option_wins_over_the_stored_settings(monkeypatch,
                                                          tmp_path):
    seen = spy_on_limits(monkeypatch)
    stored_settings(tmp_path, 4.0, 0.05)
    live = tmp_path / "live"
    live.mkdir()
    path = stored_settings(live, 6.0, 0.08)
    dataPrep.main(["--config", path, "--generations-dir", str(tmp_path),
                   "--output", str(tmp_path / "results.csv")])
    assert seen[0][2]["max_gdop"] == 6.0 and seen[0][2]["max_dv_per_year"] == 0.08


def old_stored_settings(folder, version):
    """Writes synthetic stored settings of an older version: the delta v
    limits under the old keys, in km/s for one run."""
    values = config.read_settings(config.DEFAULT_CONFIG_FILE)
    path = config.dump_settings(values, str(folder / "settings.yaml"))
    data = yaml.safe_load(open(path, encoding="utf-8"))
    data["schema_version"] = version
    data["constraints"]["max_dv"] = data["constraints"].pop("max_dv_per_year")
    data["results"]["max_dv"] = data["results"].pop("max_dv_per_year")
    with open(path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(data, handle, sort_keys=False)
    return path


@pytest.mark.parametrize("version", [1, 2])
def test_main_stops_for_a_run_with_the_old_delta_v(monkeypatch, tmp_path,
                                                   version):
    # the generations of the run have the delta v in km/s for the run, so
    # the limits in km/s per year must not filter them
    seen = spy_on_limits(monkeypatch)
    old_stored_settings(tmp_path, version)
    with pytest.raises(config.OldDeltaVError,
                       match="delta v definition changed"):
        dataPrep.main(["--generations-dir", str(tmp_path),
                       "--output", str(tmp_path / "results.csv")])
    assert seen == []
    assert not (tmp_path / "results.csv").exists()


@pytest.mark.parametrize("version", [1, 2])
def test_main_stops_for_the_old_delta_v_also_with_config(monkeypatch,
                                                         tmp_path, version):
    # --config gives the limits, but the dV values of the stored run are
    # still in km/s for the run, so the per-year limit must not filter
    # them. The check comes before the generations are loaded
    loaded = []
    monkeypatch.setattr(dataPrep, "load_generations",
                        lambda *args: loaded.append(args))
    old_stored_settings(tmp_path, version)
    live = tmp_path / "live"
    live.mkdir()
    path = stored_settings(live, 6.0, 0.08)
    with pytest.raises(config.OldDeltaVError,
                       match="schema_version %d" % version):
        dataPrep.main(["--config", path, "--generations-dir", str(tmp_path),
                       "--output", str(tmp_path / "results.csv")])
    assert loaded == []
    assert not (tmp_path / "results.csv").exists()


def test_main_with_config_reads_a_current_stored_run(monkeypatch, tmp_path):
    # a stored file of the current version passes the check, and --config
    # still gives the limits
    seen = spy_on_limits(monkeypatch)
    stored_settings(tmp_path, 4.0, 0.05)
    live = tmp_path / "live"
    live.mkdir()
    path = stored_settings(live, 6.0, 0.08)
    dataPrep.main(["--config", path, "--generations-dir", str(tmp_path),
                   "--output", str(tmp_path / "results.csv")])
    assert seen[0][2]["max_dv_per_year"] == 0.08


def test_limit_settings(tmp_path):
    assert dataPrep.limit_settings(str(tmp_path)) is config.settings
    path = stored_settings(tmp_path, 4.0, 0.05)
    assert dataPrep.limit_settings(str(tmp_path)).source == path
    assert dataPrep.limit_settings(str(tmp_path), "x.yaml") is (
        config.settings)


# ---------------------------------------------------------------------------
# constraints.max_satellites None: no limit on the number of satellites
# ---------------------------------------------------------------------------
def test_filter_without_a_satellite_limit_keeps_large_designs(monkeypatch):
    df = frame([design([3.0, 1.5, 0.02, 24.0], x=[1.0, 0, 0, 0, 3, 3, 0]),
                design([3.0, 1.5, 0.02, 100.0], x=[2.0, 0, 0, 0, 10, 10, 0])])
    kept = dataPrep.filter_designs(df, max_gdop=10.0, max_hdop=10.0,
                                   max_dv_per_year=0.1, max_satellites=None)
    assert sorted(kept['T']) == [24.0, 100.0]
    kept = dataPrep.filter_designs(df, max_gdop=10.0, max_hdop=10.0,
                                   max_dv_per_year=0.1, max_satellites=60)
    assert sorted(kept['T']) == [24.0]
    # without the argument, the limit comes from the settings
    monkeypatch.setattr(config.settings.constraints, "max_satellites", None)
    kept = dataPrep.filter_designs(df, max_gdop=10.0, max_hdop=10.0,
                                   max_dv_per_year=0.1)
    assert sorted(kept['T']) == [24.0, 100.0]
    monkeypatch.setattr(config.settings.constraints, "max_satellites", 60)
    kept = dataPrep.filter_designs(df, max_gdop=10.0, max_hdop=10.0,
                                   max_dv_per_year=0.1)
    assert sorted(kept['T']) == [24.0]


def test_filter_with_an_apoapsis_limit(monkeypatch):
    # a (1 + e): 24000, 30000 (on the limit, kept) and 31500 km
    df = frame([design([3.0, 1.5, 0.02, 24.0], x=[20000.0, 0.2, 0, 0, 3, 3, 0]),
                design([3.0, 1.5, 0.02, 24.0], x=[20000.0, 0.5, 0, 0, 3, 3, 0]),
                design([3.0, 1.5, 0.02, 24.0], x=[21000.0, 0.5, 0, 0, 3, 3, 0])])
    limits = dict(max_gdop=10.0, max_hdop=10.0, max_dv_per_year=0.1,
                  max_satellites=None)
    kept = dataPrep.filter_designs(df, max_apoapsis=30000.0, **limits)
    assert sorted(kept['a']) == [20000.0, 20000.0]
    assert len(dataPrep.filter_designs(df, max_apoapsis=None, **limits)) == 3
    # without the argument, the limit comes from the settings
    monkeypatch.setattr(config.settings.constraints, "max_apoapsis", 25000.0)
    assert len(dataPrep.filter_designs(df, **limits)) == 1
