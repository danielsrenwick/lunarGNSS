"""Tests of progress.py, the PNG of the progress of a run.

The progress.jsonl and evaluations.jsonl files are synthetic and are
written to tmp_path. The render test needs matplotlib (the group "plot")
and is skipped without it.
"""
import json
import os
import struct
import subprocess
import sys

import numpy as np
import pytest

from fakes.eval_results import failed, ok
from evaluation import Outcome
import config
import evaluation

import progress

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def old_line(generation, session="s1", hv=0.1, reason=None):
    """A line of the main.py before the progress display."""
    return {"session": session, "generation": generation, "hv": hv,
            "gain": None, "n_feasible": 2, "reason": reason}


def new_line(generation, session="s2", **fields):
    """A line of the current main.py (see main._report_progress)."""
    line = old_line(generation, session, hv=0.1 + 0.01 * generation)
    line.update({
        "gen_seconds": 180.0, "mean_gen_seconds": 181.0, "n_evaluated": 10,
        "n_feasible_evaluated": 3,
        "outcomes": {"ok": 4, "gaps": 3, "escapes": 2, "failed": 1,
                     "bug": 0},
        "escaped_satellites": 3, "escapes_with_gaps": 1,
        "failed_reasons": {"orekit_error": 1},
        "best": {"gdop": 2.0, "hdop": 1.0, "dv": 0.3, "t": 24},
        "n_nondominated": 3, "n_new_nondominated": 1,
        "limits": {"gdop": 10.0, "hdop": 4.0, "dv": 3.0, "t": 60.0},
        "window": 2, "hv_tol": 0.005, "min_generations": 3,
        "max_generations": 300, "max_hours": None,
        "stop_state": {"min_generations": generation >= 3}})
    line.update(fields)
    return line


def write_jsonl(path, lines, tail=""):
    with open(str(path), "w", encoding="utf-8") as handle:
        for line in lines:
            handle.write(json.dumps(line) + "\n")
        handle.write(tail)


def evaluations(generation, session, results):
    return [evaluation.record(r, [0.0] * 7, generation, session)
            for r in results]


def gaps_and_escapes():
    return ok(3.0, 2.0, 0.5, 20, outcome=Outcome.PARTIAL,
              reason="coverage_gap+nan_dv", gap_fraction=0.1, n_nan_dv=2)


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------
def test_old_and_new_lines_load(tmp_path):
    # an incomplete last line (main.py writes it now) is skipped
    write_jsonl(tmp_path / "progress.jsonl",
                [old_line(1), old_line(2), new_line(3, session="s1")],
                tail='{"session": "s1", "genera')
    data = progress.load_progress(str(tmp_path))
    records = data["records"]
    assert [r["generation"] for r in records] == [1, 2, 3]
    assert records[2]["outcomes"]["ok"] == 4
    # no evaluations.jsonl: the old lines have no outcome counts
    assert records[0].get("outcomes") is None
    assert data["resumes"] == []
    assert data["limits"] == {"gdop": 10.0, "hdop": 4.0, "dv": 3.0,
                              "t": 60.0}


def test_outcomes_are_rebuilt_from_the_evaluations(tmp_path):
    write_jsonl(tmp_path / "progress.jsonl", [old_line(1), old_line(2)])
    records = (
        evaluations(1, "s1", [ok(3, 2, 0.5, 20), failed(20)]) +
        # generation 2 was evaluated again by the session s2 (a resume):
        # only the records of s2 count
        evaluations(2, "s1", [failed(20)] * 5) +
        evaluations(2, "s2", [ok(3, 2, 0.5, 20), gaps_and_escapes(),
                              failed(20, reason="surface_impact")]) +
        # a record without a generation (an older run) is not used
        evaluations(None, "s0", [failed(20)]))
    write_jsonl(tmp_path / "evaluations.jsonl", records)
    first, second = progress.load_progress(str(tmp_path))["records"]
    assert first["outcomes"] == {"ok": 1, "gaps": 0, "escapes": 0,
                                 "failed": 1, "bug": 0}
    assert first["n_evaluated"] == 2 and first["rebuilt"]
    # a design with gaps and escapes is an escape
    assert second["outcomes"] == {"ok": 1, "gaps": 0, "escapes": 1,
                                  "failed": 1, "bug": 0}
    assert second["escaped_satellites"] == 2


def test_the_last_line_of_a_generation_wins(tmp_path):
    # s1 runs generations 1 to 4; s2 resumes from generation 2 and runs 3
    # and 4 again, and 5
    lines = ([new_line(g, session="s1", hv=0.1) for g in (1, 2, 3, 4)] +
             [new_line(g, session="s2", hv=0.2) for g in (3, 4, 5)])
    write_jsonl(tmp_path / "progress.jsonl", lines)
    data = progress.load_progress(str(tmp_path))
    assert [(r["generation"], r["session"]) for r in data["records"]] == [
        (1, "s1"), (2, "s1"), (3, "s2"), (4, "s2"), (5, "s2")]
    assert [r["hv"] for r in data["records"]] == [0.1, 0.1, 0.2, 0.2, 0.2]
    # the mark is before the first generation of the new session
    assert data["resumes"] == [2.5]


def test_a_resume_from_an_earlier_generation_drops_the_old_branch(tmp_path):
    # s1 runs generations 1 to 6 and s2 resumes from 4 (marker 4.5) and
    # runs 5 and 6. Then s3 resumes from generation 2 and has run only 3
    # and 4: the generations 5 and 6 of s1 and s2 are another branch, and
    # the marker of s2 goes with them
    lines = ([new_line(g, session="s1", hv=0.1) for g in range(1, 7)] +
             [new_line(g, session="s2", hv=0.2) for g in (5, 6)] +
             [new_line(g, session="s3", hv=0.3) for g in (3, 4)])
    write_jsonl(tmp_path / "progress.jsonl", lines)
    data = progress.load_progress(str(tmp_path))
    assert [(r["generation"], r["session"]) for r in data["records"]] == [
        (1, "s1"), (2, "s1"), (3, "s3"), (4, "s3")]
    assert data["resumes"] == [2.5]


def test_a_resume_of_a_stopped_run_keeps_the_generation_data(tmp_path):
    reason = "max_generations: 3 generations"
    stopped = new_line(3, session="s1", reason=reason)
    # the resumed run stops at once: the same generation again, without
    # an evaluated design
    again = new_line(3, session="s2", reason=reason, n_evaluated=0,
                     outcomes=None, gen_seconds=None, mean_gen_seconds=None,
                     n_new_nondominated=None)
    write_jsonl(tmp_path / "progress.jsonl",
                [new_line(1, session="s1"), new_line(2, session="s1"),
                 stopped, again])
    data = progress.load_progress(str(tmp_path))
    last = data["records"][-1]
    assert last["session"] == "s2"
    assert last["outcomes"] == stopped["outcomes"]
    assert last["gen_seconds"] == 180.0 and last["n_evaluated"] == 10
    assert last["n_new_nondominated"] == 1
    # the mark is after the loaded generation
    assert data["resumes"] == [3.5]


def test_limits_from_the_stored_settings(tmp_path):
    write_jsonl(tmp_path / "progress.jsonl", [old_line(1)])
    (tmp_path / "settings.yaml").write_text(
        "constraints:\n  max_gdop: 8.0\n  max_hdop: 3.0\n"
        "  max_dv_per_year: 2.0\n  max_satellites: null\n"
        "optimiser:\n  bounds:\n    s: [3, 10]\n    p: [3, 9]\n")
    assert progress.load_progress(str(tmp_path))["limits"] == {
        "gdop": 8.0, "hdop": 3.0, "dv": 2.0, "t": 90.0}
    (tmp_path / "settings.yaml").write_text("simulation: {}\n")
    assert progress.load_progress(str(tmp_path))["limits"] is None


# ---------------------------------------------------------------------------
# the front (panel e)
# ---------------------------------------------------------------------------
X = [8000.0, 0.1, 50.0, 0.0, 4.0, 6.0, 0.5]


def test_non_dominated():
    F = np.array([[1.0, 1.0, 1.0, 10.0],     # kept
                  [2.0, 2.0, 2.0, 10.0],     # dominated by the first row
                  [0.5, 3.0, 1.0, 12.0],     # kept: better GDOP
                  [1.0, 1.0, 1.0, 11.0],     # dominated (more satellites)
                  [3.0, 3.0, 0.1, 30.0]])    # kept: better dV
    assert progress.non_dominated(F).tolist() == [True, False, True, False,
                                                  True]
    assert progress.non_dominated(np.zeros((0, 4))).tolist() == []


def test_a_line_of_evaluations_gives_the_same_objectives():
    results = [ok(2.0, 1.0, 0.3, 24), failed(30),
               ok(3.0, 2.0, 0.5, 20, outcome=Outcome.PARTIAL,
                  reason="coverage_gap", gap_fraction=0.1)]
    lines = [json.loads(json.dumps(evaluation.record(r, X, 1, "s1")))
             for r in results]
    again = [progress.result_from_line(line) for line in lines]
    limits = config.settings.constraints
    F, G = evaluation.encode(results, [X] * 3, limits)
    F2, G2 = evaluation.encode(again, [X] * 3, limits)
    np.testing.assert_array_equal(F, F2)
    np.testing.assert_array_equal(G, G2)
    # a line that cannot be read gives None
    assert progress.result_from_line({"outcome": "NOT_AN_OUTCOME"}) is None
    assert progress.result_from_line({"outcome": "OK"}) is None


def stored_settings(folder):
    """settings.yaml of a synthetic run: the first-run limits."""
    values = config.settings.model_copy(deep=True)
    limits = values.constraints
    limits.max_satellites = 60
    limits.max_gdop, limits.max_hdop = 10.0, 4.0
    limits.max_dv_per_year = 3.0
    limits.max_apoapsis = None
    limits.max_coverage_gap = None
    config.dump_settings(values, str(folder / "settings.yaml"))


def test_the_front_of_the_run(tmp_path):
    stored_settings(tmp_path)
    write_jsonl(tmp_path / "progress.jsonl",
                [new_line(1, session="s1"), new_line(2, session="s1"),
                 new_line(2, session="s2")])
    lines = [evaluation.record(r, X, 1, "s1") for r in (
        ok(2.0, 1.0, 0.3, 24),        # front
        ok(3.0, 1.5, 0.2, 24),        # front: better dV
        ok(4.0, 2.0, 0.4, 24),        # dominated by the first
        ok(2.0, 1.0, 0.3, 24),        # the same as the first: counted once
        ok(11.0, 3.0, 0.1, 24),       # infeasible: GDOP above 10
        failed(24))]
    # generation 2 was evaluated again in session s2: the designs of s1
    # (here one that would dominate all) are not used
    lines += [evaluation.record(ok(1.0, 0.5, 0.1, 24), X, 2, "s1"),
              evaluation.record(ok(1.5, 0.8, 0.5, 24), X, 2, "s2")]
    write_jsonl(tmp_path / "evaluations.jsonl", lines)
    records = progress.load_progress(str(tmp_path))["records"]

    front = progress.load_front(str(tmp_path), records)

    assert front["n_feasible"] == 4
    assert sorted(map(tuple, front["F"].tolist())) == [
        (1.5, 0.8, 0.5, 24.0), (2.0, 1.0, 0.3, 24.0), (3.0, 1.5, 0.2, 24.0)]


def test_no_front_without_settings_or_evaluations(tmp_path):
    write_jsonl(tmp_path / "progress.jsonl", [new_line(1, session="s1")])
    records = progress.load_progress(str(tmp_path))["records"]
    write_jsonl(tmp_path / "evaluations.jsonl",
                [evaluation.record(ok(2.0, 1.0, 0.3, 24), X, 1, "s1")])
    assert progress.load_front(str(tmp_path), records) is None
    (tmp_path / "evaluations.jsonl").unlink()
    stored_settings(tmp_path)
    assert progress.load_front(str(tmp_path), records) is None
    # no feasible design yet
    write_jsonl(tmp_path / "evaluations.jsonl",
                [evaluation.record(failed(24), X, 1, "s1")])
    front = progress.load_front(str(tmp_path), records)
    assert front["n_feasible"] == 0 and front["F"].shape == (0, 4)


def test_render_with_the_front(tmp_path):
    pytest.importorskip("matplotlib")
    stored_settings(tmp_path)
    write_jsonl(tmp_path / "progress.jsonl",
                [new_line(g, session="s1") for g in range(1, 4)])
    write_jsonl(tmp_path / "evaluations.jsonl", [
        evaluation.record(ok(1.0 + 0.1 * k, 2.0 - 0.1 * k, 0.1 * k,
                             20 + k), X, 1 + k % 3, "s1")
        for k in range(12)])
    output = tmp_path / "out.png"
    progress.render(str(tmp_path), str(output))
    assert struct.unpack(">II", output.read_bytes()[16:24]) == (3840, 2160)


def test_the_state_text():
    assert progress.state_text(old_line(4, reason="hv_tol: x")) == (
        "stopped: hv_tol: x")
    assert progress.state_text(old_line(4)) == "running"
    text = progress.state_text(new_line(4, gain=0.01))
    assert text == ("running: min 3 met, gain 1 % >= hv_tol 0.5 %, "
                    "cap 4 / 300")
    assert "window not full" in progress.state_text(new_line(1))


def test_progress_imports_no_matplotlib_to_load():
    code = ("import sys; sys.path.insert(0, %r); import progress; "
            "print('matplotlib' in sys.modules)" % REPO)
    output = subprocess.check_output([sys.executable, "-c", code], cwd=REPO)
    assert output.decode().strip() == "False"


# ---------------------------------------------------------------------------
# the PNG file
# ---------------------------------------------------------------------------
PNG = b"\x89PNG\r\n\x1a\n"


def test_render_writes_a_png(tmp_path):
    pytest.importorskip("matplotlib")
    lines = ([new_line(g, session="s1", gain=0.2 / g if g > 2 else None)
              for g in range(1, 8)] +
             [new_line(g, session="s2", gain=0.001) for g in range(8, 12)])
    write_jsonl(tmp_path / "progress.jsonl", lines)
    output = tmp_path / "out.png"
    path = progress.render(str(tmp_path), str(output))
    assert path == str(output)
    data = output.read_bytes()
    assert data[:8] == PNG
    # a 4K UHD image: the width and the height are in the IHDR chunk
    assert struct.unpack(">II", data[16:24]) == (3840, 2160)
    # the temporary file was replaced: no other file is left
    assert sorted(os.listdir(str(tmp_path))) == ["out.png", "progress.jsonl"]


def test_render_of_old_lines_only(tmp_path):
    pytest.importorskip("matplotlib")
    write_jsonl(tmp_path / "progress.jsonl",
                [old_line(1), old_line(2, hv=0.2), old_line(2, "s2", 0.2)])
    write_jsonl(tmp_path / "evaluations.jsonl",
                evaluations(1, "s1", [ok(3, 2, 0.5, 20), failed(20)]))
    progress.main([str(tmp_path)])
    assert (tmp_path / "progress.png").read_bytes()[:8] == PNG


def test_watch_draws_again_until_ctrl_c(tmp_path, capsys):
    pytest.importorskip("matplotlib")
    write_jsonl(tmp_path / "progress.jsonl", [])
    sleeps = []

    def sleep(seconds):
        sleeps.append(seconds)
        if len(sleeps) == 1:
            # the run writes its first line while the script waits
            write_jsonl(tmp_path / "progress.jsonl", [new_line(1)])
            return
        raise KeyboardInterrupt

    progress.main([str(tmp_path), "--watch", "2"], sleep=sleep)
    assert sleeps == [2.0, 2.0]
    out = capsys.readouterr().out.splitlines()
    assert "has no progress lines yet" in out[0]
    assert out[1].endswith("progress.png")
    assert (tmp_path / "progress.png").read_bytes()[:8] == PNG


def test_errors_without_progress(tmp_path):
    with pytest.raises(SystemExit, match="does not exist"):
        progress.main([str(tmp_path)])
    write_jsonl(tmp_path / "progress.jsonl", [], tail="{not json")
    with pytest.raises(SystemExit, match="no progress lines"):
        progress.main([str(tmp_path)])
    with pytest.raises(SystemExit):
        progress.parse_args([str(tmp_path), "--watch", "0"])


def test_a_clear_error_without_matplotlib(tmp_path, monkeypatch):
    write_jsonl(tmp_path / "progress.jsonl", [new_line(1)])

    def draw(data):
        raise ModuleNotFoundError("No module named 'matplotlib'",
                                  name="matplotlib")

    monkeypatch.setattr(progress, "draw", draw)
    with pytest.raises(SystemExit, match="--group plot"):
        progress.main([str(tmp_path)])
    assert not (tmp_path / "progress.png").exists()

    # another missing module is not hidden
    def other(data):
        raise ModuleNotFoundError("No module named 'yaml'", name="yaml")

    monkeypatch.setattr(progress, "draw", other)
    with pytest.raises(ModuleNotFoundError):
        progress.main([str(tmp_path)])
