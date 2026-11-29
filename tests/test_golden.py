"""Golden tests: the results stay the same bit for bit.

tests/golden/golden.json holds the results of analysis.constellationAnalysis
and of main.iterationProblem._evaluate for the synthetic cases of
tests/golden/cases.py, recorded with the code before the refactoring. The
values are float.hex strings and are compared exactly, so any change of a
floating-point operation (also of its order) makes a test fail.

The file was made again ON PURPOSE when the designs with more than 60
satellites started to be simulated (the "large_*" rows of "evaluate"; before,
they got the penalty without a simulation) and when
constraints.max_coverage_gap was added ("evaluate_coverage_gap" holds the
batch with that setting). The "analysis" values and every other row of
"evaluate" were compared with the file from before these changes and are
the same bit for bit.
It was also made again ON PURPOSE for each change of the delta v model
(dv.py): the turn of the line of apsides, the rate per year, the common
turn about the pole with the phase drift, and the least-squares fit over
all the samples in place of the window means. Each time only the delta v
objective (F column 2) and the delta v constraint changed; the GDoP, HDoP
and T values and the other constraints are the same bit for bit.

The simulation uses the fake Orekit (tests/fakes/fake_orekit.py), so these
tests check the numpy pipeline and the failure paths, not the Java wiring.

If a test fails, the change has changed the results. Do not make the golden
file again unless that is the purpose of the change
(see tests/golden/make_golden.py).
"""
import json
import sys

import numpy as np
import pytest

from golden import cases
from golden import make_golden

PENALTY = cases.SETTINGS[("constraints", "penalty")]


@pytest.fixture(scope="module")
def golden():
    with open(cases.GOLDEN_FILE, encoding="utf-8") as handle:
        return json.load(handle)


@pytest.fixture
def world(monkeypatch, tmp_path):
    return cases.install(monkeypatch, str(tmp_path))


@pytest.fixture
def main_module():
    """main.py with the real pymoo (the class that the saved generations
    name)."""
    pytest.importorskip("pymoo")
    sys.modules.pop("main", None)
    import main
    yield main
    sys.modules.pop("main", None)


def test_golden_file_has_the_cases_and_settings(golden):
    assert golden["settings"] == cases.settings_record()
    assert sorted(golden["analysis"]) == sorted(cases.CASES)
    for name, (design, _, _) in cases.CASES.items():
        assert golden["analysis"][name]["design"] == cases.to_hex(design)
    assert golden["evaluate"]["cases"] == [name for name, _ in cases.BATCH]


@pytest.mark.parametrize("name", sorted(cases.CASES))
def test_constellation_analysis_is_bit_identical(golden, world, name):
    result = cases.run_case(world, name)
    expected = golden["analysis"][name]
    assert cases.to_hex(result) == expected["result"]
    assert cases.type_names(result) == expected["types"]


def test_each_case_takes_its_path(world, monkeypatch):
    # a case that no longer reaches its failure path (or its coverage gaps
    # or NaN delta v) would compare only penalties and prove nothing
    make_golden._check_paths(world, monkeypatch)


def test_evaluate_is_bit_identical(golden, world, main_module, monkeypatch):
    calls = []
    monkeypatch.setattr(main_module, "poolHandler",
                        cases.fake_pool_handler(world, main_module, calls))
    X, F, G = cases.evaluate_batch(main_module)

    expected = golden["evaluate"]
    assert cases.to_hex(X) == expected["X"]
    assert cases.to_hex(F) == expected["F"]
    assert cases.to_hex(G) == expected["G"]
    # a DELIBERATE change (the user's decision): every design is simulated
    # now, also the designs with more than 60 satellites (the "large_*"
    # rows), so their rows of F and G are measured values. The golden file
    # was made again on purpose for this; the rows of all the other designs
    # did not change (they were compared with the file from before)
    assert calls == expected["simulated"]
    assert sorted(calls) == sorted(name for name, _ in cases.BATCH)


def _golden_rows(golden, key):
    return np.array([[float.fromhex(v) for v in row]
                     for row in golden["evaluate"][key]])


def test_t_is_the_penalty_for_a_failed_design_only(golden):
    # a quirk that the refactoring keeps: a design whose simulation fails
    # gets the penalty for all four objectives, also for t. A design that
    # is measured keeps its true t, also one with more than 60 satellites
    X = _golden_rows(golden, "X")
    F = _golden_rows(golden, "F")
    G = _golden_rows(golden, "G")
    names = golden["evaluate"]["cases"]
    failed = {"crash", "propagate_error", "detector_stop", "frame_failure"}
    nSats = np.round(X[:, 4]) * np.round(X[:, 5])
    for k, name in enumerate(names):
        if name in failed:
            assert F[k].tolist() == [PENALTY] * 4
        else:
            assert F[k, 3] == nSats[k]
            assert G[k, 0] == nSats[k] - 60
            assert (nSats[k] > 60) == name.startswith("large_")


def test_large_designs_are_measured(golden):
    # before, a design with more than 60 satellites got
    # [P, P, P, T] and G = [T - 60, 0, 0, 0] without a simulation. Now it
    # has measured objectives and real g2 to g4, and only g1 is violated
    # (the large designs of the batch have good geometry, except the
    # coplanar 7.6 x 7.5 design, whose HDoP is huge)
    F = _golden_rows(golden, "F")
    G = _golden_rows(golden, "G")
    names = golden["evaluate"]["cases"]
    for name in ("large_64", "large_100"):
        k = names.index(name)
        assert F[k, 0] < 10.0 and F[k, 1] < 10.0 and F[k, 2] < 1.0
        assert G[k, 0] > 0 and (G[k, 1:] < 0).all()
    k = names.index("large_rounded_64")
    assert F[k, 3] == 64 and G[k, 0] == 4
    assert G[k, 1:].tolist() != [0.0, 0.0, 0.0]


def test_evaluate_with_coverage_gaps_is_bit_identical(golden, world,
                                                      main_module,
                                                      monkeypatch):
    # the same batch with constraints.max_coverage_gap set: 5 constraints,
    # and the GDoP and HDoP of the covered samples only
    calls = []
    monkeypatch.setattr(main_module, "poolHandler",
                        cases.fake_pool_handler(world, main_module, calls))
    X, F, G = cases.evaluate_batch_with_gaps(main_module, monkeypatch)

    expected = golden["evaluate_coverage_gap"]
    assert expected["max_coverage_gap"] == cases.COVERAGE_GAP_LIMIT
    assert cases.to_hex(F) == expected["F"]
    assert cases.to_hex(G) == expected["G"]
    assert calls == expected["simulated"]
    assert G.shape == (len(cases.BATCH), 5)


def test_coverage_gap_mode_changes_only_the_designs_with_gaps(golden):
    # a design without gaps has the same F and g1 to g4 in both modes; a
    # design with gaps gets the covered-sample DOP and violates g5 (with
    # this limit); a failed design counts as all gaps. The covered DOP of
    # the synthetic gap designs is not small: their geometry is nearly
    # singular at many covered samples, so the covered mean + 3 std is
    # above the penalty and is limited to the penalty
    names = golden["evaluate"]["cases"]
    F0 = _golden_rows(golden, "F")
    G0 = _golden_rows(golden, "G")
    gaps = golden["evaluate_coverage_gap"]
    F1 = np.array([[float.fromhex(v) for v in r] for r in gaps["F"]])
    G1 = np.array([[float.fromhex(v) for v in r] for r in gaps["G"]])
    limit = cases.COVERAGE_GAP_LIMIT
    failed = {"crash", "propagate_error", "detector_stop", "frame_failure"}
    changed = {"coverage_gaps", "large_rounded_64"}
    for k, name in enumerate(names):
        if name in changed:
            # (large_rounded_64 has no covered sample, so its GDoP and
            # HDoP are the penalty; in the legacy mode its HDoP is not)
            assert F1[k, :2].tolist() != F0[k, :2].tolist()
            assert F1[k, :2].tolist() == [PENALTY, PENALTY]
            assert F1[k, 2:].tolist() == F0[k, 2:].tolist()
            assert G1[k, 4] > 0
        else:
            assert F1[k].tolist() == F0[k].tolist()
            assert G1[k, :4].tolist() == G0[k].tolist()
            assert G1[k, 4] == (1.0 - limit if name in failed else -limit)
    k = names.index("coverage_gaps")
    assert 0.0 < G1[k, 4] + limit < 1.0


def test_coverage_gaps_and_nan_dv_are_in_the_golden_values(golden):
    def result(name):
        return [float.fromhex(v) for v in golden["analysis"][name]["result"]]

    # the samples with fewer than four visible satellites count as the
    # penalty in the 3 sigma DOP, so the DOP is above the penalty
    gdop, hdop, dv, t = result("coverage_gaps")
    assert gdop > PENALTY and hdop > PENALTY and t == 8
    # one of 24 satellites has a NaN delta v, which counts as the penalty
    gdop, hdop, dv, t = result("nan_dv")
    assert dv >= PENALTY / 24 and gdop < 10.0 and t == 24


def test_a_python_error_now_stops_the_evaluation(world, main_module,
                                                 monkeypatch):
    # a DELIBERATE change of Phase A (failed_final.md): before, a Python
    # exception in the simulation of one design gave that design the
    # penalty, [P, P, P, P], like a failed propagation, so a bug in the
    # program could change the search without notice. Now the worker
    # returns a BUG record and _evaluate raises EvaluationBugError before
    # pymoo stores anything. The golden file has no case for this path, so
    # the other golden values do not change
    calls = []
    handler = cases.fake_pool_handler(world, main_module, calls)

    def python_error(propagator, date):
        raise TypeError("synthetic bug in the program")

    def pool_handler(configs):
        # the "normal" design of the batch gets a Python error in its
        # propagation; the other designs run as in the golden test
        results = []
        for row in configs:
            if cases.case_for(row) == "normal":
                cases.prepare(world, "normal")
                world.propagate_hook = python_error
                try:
                    results.append(main_module.analyses(row))
                finally:
                    cases.reset(world)
            else:
                results.extend(handler([row]))
        return results

    monkeypatch.setattr(main_module, "poolHandler", pool_handler)
    out = {}
    with pytest.raises(main_module.EvaluationBugError,
                       match="synthetic bug in the program") as caught:
        cases.evaluate_batch_into(main_module, out)
    assert out == {}
    (bug, ) = caught.value.results
    assert bug.reason == "bug" and bug.t == 24
    assert "TypeError: synthetic bug in the program" in bug.message
    # every other design was still simulated (the bug is caught in the
    # worker, so the pool survives)
    assert sorted(calls) == sorted(
        name for name, _ in cases.BATCH if name != "normal")
