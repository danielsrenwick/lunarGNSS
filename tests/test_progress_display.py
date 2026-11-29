"""Tests of the progress display of a run: the summary of each generation
(main.format_summary), the outcome buckets (evaluation.outcome_counts),
the count of new non-dominated designs, the fields of progress.jsonl and
the counts after the progress bar (main.show_counts).

All the results, fronts and records are synthetic. main.py is imported
with the fake pymoo; no pool and no simulation runs.
"""
import json
import os
import re
import subprocess
import sys
import types

import numpy as np
import pytest

from fakes import fake_pymoo
from fakes.eval_results import bug, failed, ok

import config
import evaluation
from evaluation import Outcome

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TESTS = os.path.dirname(os.path.abspath(__file__))

LOWER = np.array([0.0, 0.0, 0.0, 9.0])
UPPER = np.array([10.0, 4.0, 3.0, 60.0])


@pytest.fixture
def main(monkeypatch):
    fake_pymoo.install_optimiser(monkeypatch)
    sys.modules.pop("main", None)
    import main as module
    previous = module.set_progress_log(None)
    module._take_evaluated()
    yield module
    module.set_progress_log(previous)
    module._take_evaluated()
    module._generationStart = None
    del module._generationSeconds[:]
    sys.modules.pop("main", None)


class StubPopulation(object):
    def __init__(self, F, feasible=None):
        self.F = np.asarray(F, dtype=float).reshape(-1, 4)
        self.feasible = (np.ones(len(self.F), dtype=bool) if feasible is None
                         else np.asarray(feasible, dtype=bool))

    def __len__(self):
        return len(self.F)

    def get(self, *names):
        values = {"F": self.F, "feas": self.feasible}
        return tuple(values[name] for name in names)


def algorithm(n_gen, F, feasible=None):
    return types.SimpleNamespace(n_gen=n_gen, pop=StubPopulation(F, feasible),
                                 da=None, opt=None)


def termination(main, **values):
    settings = dict(min_generations=30, window=20, hv_tol=0.005,
                    max_generations=300, max_hours=None)
    settings.update(values)
    return main.HypervolumeTermination(LOWER, UPPER, **settings)


# a design with coverage gaps, one with escaped satellites and one with
# both (the reasons of evaluation.measured)
def gaps(t=20):
    return ok(3.0, 2.0, 0.5, t, outcome=Outcome.PARTIAL,
              reason="coverage_gap", gap_fraction=0.1)


def escapes(n=2, t=20):
    return ok(3.0, 2.0, 0.5, t, outcome=Outcome.PARTIAL, reason="nan_dv",
              n_nan_dv=n)


def gaps_and_escapes(n=1, t=20):
    return ok(3.0, 2.0, 0.5, t, outcome=Outcome.PARTIAL,
              reason="coverage_gap+nan_dv", gap_fraction=0.2, n_nan_dv=n)


def record(**fields):
    """A progress.jsonl record of generation 42 of a run that goes on."""
    values = {
        "session": "s1", "generation": 42, "hv": 0.41234, "gain": 0.008,
        "n_feasible": 45, "reason": None, "gen_seconds": 185.0,
        "mean_gen_seconds": 182.0, "n_evaluated": 200,
        "n_feasible_evaluated": 31,
        "outcomes": {"ok": 37, "gaps": 62, "escapes": 35, "failed": 66,
                     "bug": 0},
        "escaped_satellites": 41, "escapes_with_gaps": 3,
        "failed_reasons": {"orekit_error": 60, "surface_impact": 6},
        "best": {"gdop": 1.312, "hdop": 0.581, "dv": 0.2093, "t": 12},
        "n_nondominated": 9, "n_new_nondominated": 4,
        "limits": {"gdop": 10.0, "hdop": 4.0, "dv": 3.0, "t": 60.0},
        "window": 20, "hv_tol": 0.005, "min_generations": 30,
        "max_generations": 300, "max_hours": None,
        "stop_state": {"min_generations": True, "window_full": True,
                       "window_fills_at": 21, "hv_below_tol": False,
                       "max_generations": False, "max_hours": None,
                       "hours": 2.1}}
    values.update(fields)
    return values


# ---------------------------------------------------------------------------
# format_summary
# ---------------------------------------------------------------------------
def test_summary_of_a_running_generation(main):
    lines = main.format_summary(record()).splitlines()
    assert len(lines) == 6
    assert lines[0].startswith("── generation 42 ──")
    assert lines[0].endswith(" 3m05s (mean 3m02s) ──")
    assert len(lines[0]) == main.SUMMARY_WIDTH
    assert lines[1] == ("hypervolume  0.4123   +0.8 % over 20 gen  "
                        "(stops below 0.5 %)")
    assert lines[2] == ("feasible     31 / 200 evaluated   45 kept   "
                        "new non-dominated: 4 of 9")
    assert lines[3] == ("best         GDOP 1.31   HDOP 0.581   "
                        "dV 0.209 km/s/yr   T 12")
    assert lines[4] == ("outcomes     ok 37   gaps 62   escapes 35 "
                        "(41 sats)   failed 66")
    # (300 - 42) generations of 182 s are 13 hours
    assert lines[5] == ("stop         min 30 ✓   hv window 0.8 % > 0.5 %   "
                        "cap 42 / 300 (≈ 13 h)")


def test_summary_before_the_window_is_full(main):
    state = dict(record()["stop_state"], window_full=False,
                 min_generations=False, hv_below_tol=None)
    text = main.format_summary(record(generation=12, gain=None,
                                      stop_state=state))
    lines = text.splitlines()
    assert lines[1] == ("hypervolume  0.4123   gain n/a (window fills at "
                        "generation 21)")
    assert lines[5].startswith("stop         min 30 (in 18 gen)   "
                               "hv window n/a   cap 12 / 300 (≈ 15 h)")


def test_summary_of_a_stalled_run_that_stops(main):
    reason = ("hv_tol: the hypervolume gain over 20 generations is 0.001, "
              "less than 0.005")
    state = dict(record()["stop_state"], hv_below_tol=True)
    lines = main.format_summary(record(gain=0.001, reason=reason,
                                       stop_state=state)).splitlines()
    assert len(lines) == 7
    assert "+0.1 % over 20 gen" in lines[1]
    assert "hv window 0.1 % < 0.5 % ✓" in lines[5]
    assert lines[6] == "stopped      " + reason
    # a negative gain (a smaller hypervolume) also stops the run
    lines = main.format_summary(record(gain=-0.02, reason=reason))
    assert "-2.0 % over 20 gen" in lines
    assert "hv window -2.0 % < 0.5 % ✓" in lines


def test_summary_at_the_generation_cap(main):
    lines = main.format_summary(record(
        generation=300, reason="max_generations: 300 generations"))
    assert "cap 300 / 300 ✓" in lines
    assert "≈" not in lines
    assert lines.splitlines()[-1] == ("stopped      max_generations: 300 "
                                      "generations")


def test_summary_with_none_feasible(main):
    state = dict(record()["stop_state"], hv_below_tol=None)
    lines = main.format_summary(record(
        hv=0.0, gain=None, n_feasible=0, n_feasible_evaluated=0, best=None,
        n_nondominated=0, n_new_nondominated=0,
        stop_state=state)).splitlines()
    assert lines[1] == ("hypervolume  0   gain n/a (no feasible design "
                        "yet)")
    assert lines[2] == ("feasible     0 / 200 evaluated   0 kept   "
                        "new non-dominated: 0 of 0")
    assert lines[3] == "best         none feasible"


def test_summary_with_max_hours(main):
    state = dict(record()["stop_state"], max_hours=False, hours=2.1)
    lines = main.format_summary(record(max_hours=6.0, stop_state=state))
    assert lines.splitlines()[5].endswith("   time 2.1 / 6 h")
    state = dict(state, max_hours=True, hours=6.01)
    lines = main.format_summary(record(
        max_hours=6.0, stop_state=state,
        reason="max_hours: 6 hours (6.01 hours in this process)"))
    assert "time 6.0 / 6 h ✓" in lines
    assert "stopped      max_hours: 6 hours" in lines


def test_summary_of_an_old_record_and_of_a_resume(main):
    old = {"session": "s0", "generation": 7, "hv": 0.2, "gain": None,
           "n_feasible": 5, "reason": None}
    lines = main.format_summary(old).splitlines()
    assert lines[0] == "── generation 7 " + "─" * (main.SUMMARY_WIDTH - 16)
    assert lines[1] == "hypervolume  0.2   gain n/a"
    assert lines[2] == "feasible     5 kept"
    assert lines[3] == "best         n/a"
    assert lines[4] == "outcomes     n/a (no design evaluated)"
    assert lines[5] == "stop         hv window n/a"
    # a bug and the escapes are shown when there are some
    text = main.format_summary(record(
        outcomes={"ok": 1, "gaps": 0, "escapes": 0, "failed": 0, "bug": 2},
        escaped_satellites=0))
    assert "outcomes     ok 1   gaps 0   escapes 0   failed 0   bug 2" in text


def test_the_time_formats(main):
    assert main.format_duration(42.4) == "42s"
    assert main.format_duration(185) == "3m05s"
    assert main.format_duration(7620) == "2h07m"
    assert main.format_eta(600) == "≈ 10 min"
    assert main.format_eta(4.5 * 3600) == "≈ 4.5 h"
    assert main.format_eta(30 * 3600) == "≈ 30 h"
    assert main.format_eta(96 * 3600) == "≈ 4.0 d"
    assert main.format_percent(0.008, sign=True) == "+0.8"
    assert main.format_percent(0.0004) == "0.04"
    assert main.format_percent(0.0) == "0.0"


def test_a_terminal_without_utf8_gets_ascii(main, monkeypatch):
    written = []

    class Ascii(object):
        def write(self, text):
            text.encode("ascii")
            written.append(text)

        def flush(self):
            pass

    monkeypatch.setattr(sys, "stdout", Ascii())
    main._print_summary("── generation 1 ── min 30 ✓ (≈ 2 h)")
    assert "".join(written) == "-- generation 1 -- min 30 ok (~ 2 h)\n"


# ---------------------------------------------------------------------------
# outcome buckets
# ---------------------------------------------------------------------------
def test_each_design_is_in_one_bucket():
    results = ([ok(3.0, 2.0, 0.5, 20)] * 3 + [gaps()] * 2 +
               [escapes(n=2), escapes(n=1)] + [gaps_and_escapes(n=3)] +
               [failed(20), failed(20, reason="surface_impact"),
                failed(20, reason="surface_impact")] + [bug(20)])
    counts, details = evaluation.outcome_counts(results)
    assert counts == {"ok": 3, "gaps": 2, "escapes": 3, "failed": 3,
                      "bug": 1}
    # the buckets add up to the number of designs
    assert sum(counts.values()) == len(results)
    # a design with gaps and escapes counts as an escape
    assert details["escapes_with_gaps"] == 1
    assert details["escaped_satellites"] == 6
    assert details["failed_reasons"] == {"orekit_error": 1,
                                         "surface_impact": 2}
    assert evaluation.outcome_counts([]) == (
        dict.fromkeys(evaluation.BUCKETS, 0),
        {"escaped_satellites": 0, "escapes_with_gaps": 0,
         "failed_reasons": {}})


def test_the_bucket_of_an_evaluation_record():
    # the fields of a line of evaluations.jsonl give the same bucket
    for result, bucket in ((ok(1, 1, 1, 9), "ok"), (gaps(), "gaps"),
                           (escapes(), "escapes"),
                           (gaps_and_escapes(), "escapes"),
                           (failed(9), "failed"), (bug(9), "bug")):
        line = json.loads(json.dumps(evaluation.record(result, [0.0] * 7)))
        assert evaluation.outcome_bucket(line["outcome"], line["reason"],
                                         line["n_nan_dv"]) == bucket
    assert evaluation.outcome_bucket(Outcome.PARTIAL, "", 1) == "escapes"
    assert evaluation.outcome_bucket(1, None, None) == "gaps"


# ---------------------------------------------------------------------------
# new non-dominated designs
# ---------------------------------------------------------------------------
def test_nondominated_and_new(main):
    F = np.array([[1.0, 2.0, 1.0, 20.0], [2.0, 1.0, 1.0, 20.0],
                  [2.0, 2.0, 1.0, 20.0], [1.0, 2.0, 1.0, 20.0]])
    front = main.nondominated(F)
    # the dominated row goes, and the equal rows are given once
    assert front.tolist() == [[1.0, 2.0, 1.0, 20.0], [2.0, 1.0, 1.0, 20.0]]
    assert main.nondominated(np.zeros((0, 4))).shape == (0, 4)
    assert main.count_new(front, None) is None
    assert main.count_new(front, np.zeros((0, 4))) == 2
    assert main.count_new(front, front[:1]) == 1
    assert main.count_new(np.zeros((0, 4)), front) == 0


def test_new_nondominated_over_the_generations(main, tmp_path):
    path = tmp_path / "progress.jsonl"
    main.set_progress_log(str(path))
    a = [5.0, 2.0, 1.5, 30.0]
    b = [4.0, 2.5, 1.5, 30.0]
    c = [3.0, 1.0, 1.0, 20.0]  # dominates a and b
    term = termination(main)
    term.update(algorithm(1, [a]))
    term.update(algorithm(2, [a, b]))
    term.update(algorithm(3, [a, b]))
    term.update(algorithm(4, [a, b, c], feasible=[True, True, True]))
    term.update(algorithm(5, [a, c], feasible=[True, False]))
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert [line["n_nondominated"] for line in lines] == [1, 2, 2, 1, 1]
    assert [line["n_new_nondominated"] for line in lines] == [1, 1, 0, 1, 1]
    # only plain data is kept for the next generation
    assert term.front.tolist() == [a] and term.front_generation == 5


def test_new_nondominated_after_resume(main, capsys):
    a = [5.0, 2.0, 1.5, 30.0]
    b = [4.0, 2.5, 1.5, 30.0]
    term = termination(main)
    term.update(algorithm(1, [a]))
    term.update(algorithm(2, [a]))
    # --resume from generation 2: the front of generation 2 is made again
    # from the loaded pop and da
    run = algorithm(3, [a])
    run.termination = term
    resumed = main.replace_termination(run)
    assert resumed.front.tolist() == [a] and resumed.front_generation == 2
    assert resumed.new_nondominated(3, np.array([a, b])) == 1
    assert resumed.front_generation == 3
    # a termination saved before the front was kept has no front. The
    # front of the loaded generation comes from pop and da, so the count
    # of the first generation after the resume is known too
    old = termination(main)
    old.history = list(term.history)
    del old.front, old.front_generation
    run = algorithm(3, [a])
    run.termination = old
    resumed = main.replace_termination(run)
    assert resumed.front.tolist() == [a] and resumed.front_generation == 2
    assert resumed.new_nondominated(3, np.array([a, b])) == 1
    # an old run with another termination (no history) gives it too
    run = algorithm(3, [a])
    run.termination = object()
    resumed = main.replace_termination(run)
    assert resumed.front.tolist() == [a] and resumed.front_generation == 2
    capsys.readouterr()


# ---------------------------------------------------------------------------
# progress.jsonl
# ---------------------------------------------------------------------------
def test_progress_line_has_the_generation_data(main, tmp_path, monkeypatch,
                                               capsys):
    path = tmp_path / "progress.jsonl"
    main.set_progress_log(str(path))
    clock = [1000.0]
    monkeypatch.setattr(main, "_clock", lambda: clock[0])
    term = termination(main, max_hours=6.0)
    G = np.array([[-1.0, -1.0], [1.0, -1.0], [-1.0, 0.0], [2.0, 2.0],
                  [-1.0, -1.0]])
    main._note_evaluated([ok(3.0, 2.0, 0.5, 20), gaps(), escapes(3),
                          failed(20), gaps_and_escapes(1)], G)
    main._generationStart = 1000.0
    clock[0] = 1000.0 + 185.0
    term.update(algorithm(1, [[5.0, 2.0, 1.5, 30.0], [4.0, 2.5, 0.9, 24.0]]))
    main._generationStart = clock[0]
    clock[0] += 175.0
    term.update(algorithm(2, [[5.0, 2.0, 1.5, 30.0]], feasible=[False]))
    first, second = [json.loads(line)
                     for line in path.read_text().splitlines()]
    assert first["gen_seconds"] == 185.0 and first["mean_gen_seconds"] == 185
    assert second["gen_seconds"] == 175.0
    assert second["mean_gen_seconds"] == 180.0
    assert first["n_evaluated"] == 5 and first["n_feasible_evaluated"] == 3
    assert first["outcomes"] == {"ok": 1, "gaps": 1, "escapes": 2,
                                 "failed": 1, "bug": 0}
    assert first["escaped_satellites"] == 4
    assert first["escapes_with_gaps"] == 1
    assert first["failed_reasons"] == {"orekit_error": 1}
    # the best of each objective on its own
    assert first["best"] == {"gdop": 4.0, "hdop": 2.0, "dv": 0.9, "t": 24}
    assert first["limits"] == {"gdop": 10.0, "hdop": 4.0, "dv": 3.0,
                               "t": 60.0}
    assert (first["window"], first["hv_tol"], first["min_generations"],
            first["max_generations"], first["max_hours"]) == (
                20, 0.005, 30, 300, 6.0)
    assert first["stop_state"] == {
        "min_generations": False, "window_full": False,
        "window_fills_at": 21, "hv_below_tol": None,
        "max_generations": False, "max_hours": False,
        "hours": pytest.approx(185.0 / 3600.0)}
    # the results are taken once: the second generation evaluated nothing
    assert second["n_evaluated"] == 0 and second["outcomes"] is None
    assert second["best"] is None and second["n_feasible"] == 0
    out = capsys.readouterr().out
    assert "── 3m05s (mean 3m05s) ──" in out
    assert "outcomes     ok 1   gaps 1   escapes 2 (4 sats)   failed 1" in out
    assert "best         none feasible" in out


def test_run_optimisation_times_each_generation(main, tmp_path, monkeypatch,
                                                capsys):
    clock = [0.0]
    monkeypatch.setattr(main, "_clock", lambda: clock[0])
    times = iter([60.0, 120.0])
    seen = []

    class Run(object):
        n_gen = None
        steps = 0

        def has_next(self):
            return self.steps < 2

        def next(self):
            seen.append(main._generationStart)
            clock[0] += next(times)
            self.steps += 1
            seen.append(main._take_generation_time())

    monkeypatch.setattr(main, "save_generation", lambda run, folder: None)
    main.run_optimisation(Run(), str(tmp_path))
    assert seen == [0.0, (60.0, 60.0), 60.0, (120.0, 90.0)]
    assert main._generationStart is None
    # nothing is printed by the loop itself
    assert capsys.readouterr().out == ""


# ---------------------------------------------------------------------------
# the counts after the progress bar
# ---------------------------------------------------------------------------
class FakeBar(object):
    """Stands in for tqdm: iterates and records each set_postfix."""

    made = []

    def __init__(self, iterable, total=None, **kwargs):
        self.iterable = iterable
        self.total = total
        self.postfixes = []
        FakeBar.made.append(self)

    def __iter__(self):
        return iter(self.iterable)

    def set_postfix(self, ordered_dict=None, refresh=True, **kwargs):
        self.postfixes.append(dict(ordered_dict or {}, **kwargs))


class ListPool(object):
    def imap(self, function, items, chunksize=1, labels=None):
        return (function(item) for item in items)


def _pool_with(main, monkeypatch, results):
    by_a = {float(r[0]): r[1] for r in results}
    monkeypatch.setattr(main, "get_pool", lambda: ListPool())
    monkeypatch.setattr(main, "analyses", lambda x: by_a[float(x[0])])
    # the same number of satellites, so the order stays as given
    return np.array([[r[0], 0.1, 50.0, 0.0, 4, 5, 0.5] for r in results])


def test_the_bar_shows_live_counts(main, monkeypatch):
    designs = _pool_with(main, monkeypatch, [
        (8000.0, ok(3, 2, 0.5, 20)), (8100.0, failed(20)),
        (8200.0, escapes(2)), (8300.0, gaps_and_escapes(1)),
        (8400.0, gaps())])
    FakeBar.made = []
    monkeypatch.setattr(main, "tqdm", FakeBar)
    results = main.poolHandler(designs)
    assert len(results) == 5
    bar, = FakeBar.made
    assert bar.total == 5
    assert bar.postfixes == [
        {"failed": 0, "gaps": 0, "escapes": 0, "lost_sats": 0},
        {"failed": 1, "gaps": 0, "escapes": 0, "lost_sats": 0},
        {"failed": 1, "gaps": 0, "escapes": 1, "lost_sats": 2},
        {"failed": 1, "gaps": 0, "escapes": 2, "lost_sats": 3},
        {"failed": 1, "gaps": 1, "escapes": 2, "lost_sats": 3}]
    # a bug is shown when there is one
    main.show_counts(bar, [bug(9)])
    assert bar.postfixes[-1]["bug"] == 1


def test_the_fallback_tqdm_still_works(main, monkeypatch):
    designs = _pool_with(main, monkeypatch, [
        (8000.0, ok(3, 2, 0.5, 20)), (8100.0, failed(20))])
    # the fallback of main.py when tqdm is not installed
    monkeypatch.setattr(main, "tqdm", lambda iterable, **kwargs: iterable)
    results = main.poolHandler(designs)
    assert [r.outcome for r in results] == [Outcome.OK,
                                            Outcome.PROPAGATION_FAILED]


def test_the_real_tqdm_accepts_the_postfix(main, monkeypatch, capsys):
    tqdm = pytest.importorskip("tqdm")
    designs = _pool_with(main, monkeypatch, [(8000.0, escapes(2))])
    monkeypatch.setattr(main, "tqdm", tqdm.tqdm)
    main.poolHandler(designs)
    assert "lost_sats=2" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# the worker processes
# ---------------------------------------------------------------------------
def test_main_does_not_import_matplotlib():
    # each worker imports main (pool.imap of main.analyses), so main must
    # not need matplotlib or pandas
    code = (
        "import sys\n"
        "sys.path[:0] = [%r, %r]\n"
        "from fakes import fake_pymoo\n"
        "sys.modules.update(fake_pymoo.build_optimiser_modules())\n"
        "import main\n"
        "print(sorted(m for m in ('matplotlib', 'pandas') "
        "if m in sys.modules))\n" % (REPO, TESTS))
    output = subprocess.check_output([sys.executable, "-c", code], cwd=REPO)
    assert output.decode().strip() == "[]"
    with open(os.path.join(REPO, "main.py"), encoding="utf-8") as handle:
        source = handle.read()
    assert not re.search(r"^\s*(import|from)\s+matplotlib", source,
                         re.MULTILINE)
