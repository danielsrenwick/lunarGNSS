"""Writes tests/golden/golden.json, the values that tests/test_golden.py
compares bit for bit.

WARNING: MAKE THE GOLDEN FILE AGAIN ONLY ON PURPOSE.
The golden file records the results of the code as it was when the file
was made. tests/test_golden.py then proves that a change (for example a
refactoring) gives the same results bit for bit. If a test fails, the
change has changed the results: find out why first. Make the file again
only if the new results are correct and the change of the results is the
purpose of the change, and say so in the commit message.

Usage (from the repository folder):
    uv run python tests/golden/make_golden.py

The cases and the settings are in tests/golden/cases.py. Before it writes
the file, this script checks that each case goes through the path that it
is for (the failure reason of the propagation, the coverage gaps and the
NaN delta v), so that a case that no longer tests its path is found here.
"""
import json
import os
import platform
import sys
import tempfile

TESTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_DIR = os.path.dirname(TESTS_DIR)
for path in (REPO_DIR, TESTS_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from golden import cases  # noqa: E402

WARNING = ("Made by tests/golden/make_golden.py. Make it again ONLY ON "
           "PURPOSE: tests/test_golden.py proves that results stay the "
           "same bit for bit.")


def _check_paths(world, monkeypatch):
    """Runs each case once and checks that it takes its path."""
    import analysis
    import simulation

    # analysis.constellationAnalysis calls the loop through its module
    reasons, visible = [], []
    propagate = simulation.propagate_constellation
    dop_series = analysis.dop.dop_series

    def spy_propagate(*args, **kwargs):
        result = propagate(*args, **kwargs)
        reasons.append(result.reason)
        return result

    def spy_dop(*args):
        result = dop_series(*args)
        visible.append(np.asarray(result[2]))
        return result

    with monkeypatch.context() as patch:
        patch.setattr(simulation, "propagate_constellation", spy_propagate)
        patch.setattr(analysis.dop, "dop_series", spy_dop)
        for name, (_, _, path) in cases.CASES.items():
            del visible[:]
            result = cases.run_case(world, name)
            reason = reasons[-1]
            if path:
                assert reason.startswith(path), (name, reason)
            else:
                assert reason == "", (name, reason)
            if name == "coverage_gaps":
                gaps = float(np.mean(visible[0] < 4))
                assert 0.1 < gaps < 0.9, (name, gaps)
            if name == "nan_dv":
                # one satellite of 24 gets the penalty as its delta v
                assert result[2] > cases.SETTINGS[("constraints",
                                                   "penalty")] / 25, result


def make():
    import main
    with pytest.MonkeyPatch.context() as monkeypatch, \
            tempfile.TemporaryDirectory() as data_dir:
        world = cases.install(monkeypatch, data_dir)
        _check_paths(world, monkeypatch)

        analysis_values = {}
        for name, (design, _, _) in cases.CASES.items():
            result = cases.run_case(world, name)
            analysis_values[name] = {
                "design": cases.to_hex(design),
                "result": cases.to_hex(result),
                "types": cases.type_names(result),
            }

        calls = []
        monkeypatch.setattr(main, "poolHandler",
                            cases.fake_pool_handler(world, main, calls))
        X, F, G = cases.evaluate_batch(main)
        firstCalls = list(calls)
        del calls[:]
        Xg, Fg, Gg = cases.evaluate_batch_with_gaps(main, monkeypatch)
        assert (Xg == X).all()
        gapCalls = list(calls)

    return {
        "warning": WARNING,
        # for information only: the test does not compare these
        "made_with": {
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
        "settings": cases.settings_record(),
        "analysis": analysis_values,
        "evaluate": {
            "cases": [name for name, _ in cases.BATCH],
            "simulated": firstCalls,
            "X": cases.to_hex(X),
            "F": cases.to_hex(F),
            "G": cases.to_hex(G),
        },
        # the same batch with constraints.max_coverage_gap =
        # cases.COVERAGE_GAP_LIMIT (5 constraints)
        "evaluate_coverage_gap": {
            "max_coverage_gap": cases.COVERAGE_GAP_LIMIT,
            "simulated": gapCalls,
            "F": cases.to_hex(Fg),
            "G": cases.to_hex(Gg),
        },
    }


def main_():
    data = make()
    with open(cases.GOLDEN_FILE, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=1)
        handle.write("\n")
    print("wrote %s" % cases.GOLDEN_FILE)


if __name__ == "__main__":
    main_()
