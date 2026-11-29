"""The record of the evaluation of one design, and its encoding for pymoo.

This module is pure: it imports only numpy and the standard library (no
Orekit, no settings), so its tests need no simulation.

Each worker (main.analyses) returns one EvalResult for each design. It
holds an outcome code, a short reason, the four legacy objectives and the
raw measurements that they come from. encode() turns a list of EvalResults
into the F and G arrays of pymoo, with the same numbers bit for bit as the
code before EvalResult when constraints.max_coverage_gap is null
(tests/test_golden.py), so the raw measurements
change nothing in the search. They are written to a JSON Lines file
(append_jsonl), so that a later failure scheme can be tried offline on
stored runs.

A BUG result (a Python exception that is not a failure of the design) is
never encoded: encode() raises EvaluationBugError, so the generation is not
saved and --resume repeats it.
"""
import dataclasses
import json
import math
from enum import IntEnum

import numpy as np


class Outcome(IntEnum):
    # the propagation completed and nothing was missing
    OK = 0
    # the propagation completed, but some DOP samples had no DOP value
    # (coverage gaps, see covered_mask) or some satellites had no closed
    # orbit at the end (NaN delta v)
    PARTIAL = 1
    # the propagation stopped: a crash into the Moon, an Orekit error or a
    # failed frame transform
    PROPAGATION_FAILED = 20
    # a Python exception: a bug in the program, not a property of the
    # design
    BUG = 40


class EvaluationBugError(RuntimeError):
    """One or more designs of a generation gave a BUG result.

    It is raised before pymoo stores the results, so the generation is not
    saved, and --resume repeats it from the last saved generation."""

    def __init__(self, results):
        self.results = list(results)
        text = ["%d design(s) of this generation failed with a Python "
                "error. The generation was not saved; fix the error and "
                "continue with --resume from the last saved generation."
                % len(self.results)]
        for result in self.results:
            text.append(result.message)
        RuntimeError.__init__(self, "\n".join(text))


# statistics of the DOP over the covered samples only (the samples with a
# DOP value). Each value is NaN if no sample is covered
@dataclasses.dataclass(frozen=True)
class CoveredStats:
    mean: float = math.nan
    std: float = math.nan  # population standard deviation (ddof=0)
    mean_3std: float = math.nan
    p99: float = math.nan
    max: float = math.nan


NO_STATS = CoveredStats()


@dataclasses.dataclass(frozen=True)
class EvalResult:
    outcome: Outcome
    # short code: "ok", "coverage_gap", "nan_dv" (both joined with "+"),
    # "surface_impact", "orekit_error", "frame_error", "worker_crash" or
    # "bug"
    reason: str
    # number of satellites of the design
    t: int
    # the exception class and the start of its text, or the traceback of
    # a BUG; "" if there was no failure
    message: str = ""
    # the legacy objectives, exactly as before: the 3 sigma GDoP and HDoP
    # with each gap counted as the penalty, and the mean delta v (km/s
    # per year) with each NaN counted as the penalty. NaN if the design was not
    # measured (encode() gives such designs the penalty)
    gdop_3sigma: float = math.nan
    hdop_3sigma: float = math.nan
    mean_dv: float = math.nan
    # fraction of the (time, point) DOP samples without a DOP value (see
    # covered_mask)
    gap_fraction: float = math.nan
    gdop: CoveredStats = NO_STATS
    hdop: CoveredStats = NO_STATS
    # delta v rate of each satellite (km/s per year), NaN kept
    dv: tuple = ()
    n_nan_dv: int = 0
    # the failure of the propagation (see simulation.PropagationResult)
    failed_sat: int = -1
    fail_index: int = -1
    completed_fraction: float = math.nan
    # smallest and largest distance from the centre of the Moon (m) of
    # each satellite, over the samples that were propagated (NaN if none)
    min_radius: tuple = ()
    max_radius: tuple = ()


# the mask of the covered (time, point) samples: the samples where both
# the GDoP and the HDoP have a value. A sample without a value has fewer
# than four visible satellites, or a singular geometry (dop.py gives NaN
# for both cases; rounding can make only one of the two NaN). The gap
# fraction and the covered statistics of both DOPs use this one mask, so
# they count the same samples
def covered_mask(gdop, hdop):
    return (np.isfinite(np.asarray(gdop, dtype=float)) &
            np.isfinite(np.asarray(hdop, dtype=float)))


# the DOP statistics over the covered samples of `values`: the samples of
# the mask `covered` (the shape of values), or the finite samples if no
# mask is given
def covered_stats(values, covered=None):
    values = np.asarray(values, dtype=float)
    if covered is None:
        covered = np.isfinite(values)
    covered = values[np.asarray(covered, dtype=bool)].reshape(-1)
    if covered.size == 0:
        return NO_STATS
    mean = float(np.mean(covered))
    std = float(np.std(covered))
    return CoveredStats(mean, std, mean + 3.0 * std,
                        float(np.percentile(covered, 99.0)),
                        float(np.max(covered)))


# the fraction of the (time, point) samples without a DOP value: the
# samples outside covered_mask(gdop, hdop), or the samples where gdop is
# not finite if no hdop is given. NaN if there is no sample
def gap_fraction(gdop, hdop=None):
    gdop = np.asarray(gdop, dtype=float)
    covered = (np.isfinite(gdop) if hdop is None
               else covered_mask(gdop, hdop))
    if covered.size == 0:
        return math.nan
    return float(np.count_nonzero(~covered) / covered.size)


# (min radius, max radius) of each satellite over the finite samples of
# inertialPos (T, S, 3), as two tuples of S floats
def radius_range(inertialPos):
    pos = np.asarray(inertialPos, dtype=float)
    if pos.ndim != 3 or pos.shape[1] == 0:
        return (), ()
    radius = np.linalg.norm(pos, axis=2)
    finite = np.isfinite(radius)
    seen = finite.any(axis=0)
    low = np.where(finite, radius, np.inf).min(axis=0, initial=np.inf)
    high = np.where(finite, radius, -np.inf).max(axis=0, initial=-np.inf)
    low = np.where(seen, low, np.nan)
    high = np.where(seen, high, np.nan)
    return tuple(float(v) for v in low), tuple(float(v) for v in high)


# the record of a completed propagation: m is a simulation.Measurements
# and states the simulation.PropagationResult it was measured from
def measured(m, states):
    dvs = np.asarray(m.dv, dtype=float).reshape(-1)
    nNan = int(np.count_nonzero(np.isnan(dvs)))
    covered = covered_mask(m.gdop, m.hdop)
    gaps = gap_fraction(m.gdop, m.hdop)
    reasons = []
    if gaps > 0.0:
        reasons.append("coverage_gap")
    if nNan > 0:
        reasons.append("nan_dv")
    low, high = radius_range(states.inertialPos)
    return EvalResult(
        Outcome.PARTIAL if reasons else Outcome.OK,
        "+".join(reasons) or "ok", int(m.t),
        gdop_3sigma=float(m.gdop_3sigma), hdop_3sigma=float(m.hdop_3sigma),
        mean_dv=float(m.mean_dv), gap_fraction=gaps,
        gdop=covered_stats(m.gdop, covered),
        hdop=covered_stats(m.hdop, covered),
        dv=tuple(float(v) for v in dvs), n_nan_dv=nNan,
        completed_fraction=1.0, min_radius=low, max_radius=high)


# the record of a propagation that failed (states.failed is True)
def propagation_failed(states, t):
    low, high = radius_range(states.inertialPos)
    return EvalResult(
        Outcome.PROPAGATION_FAILED, states.code, int(t),
        message=states.message or states.reason,
        failed_sat=int(states.failed_sat), fail_index=int(states.fail_index),
        completed_fraction=float(states.completed_fraction),
        min_radius=low, max_radius=high)


# the record of a design whose simulation raised a Java exception outside
# the propagation loop (for example while the propagators were built)
def java_failure(t, message):
    return EvalResult(Outcome.PROPAGATION_FAILED, "orekit_error", int(t),
                      message=message)


# the record of a design whose worker process stopped (for example a
# SIGSEGV of its JVM) on each try, or took too long; message gives why
def worker_crash(t, message):
    return EvalResult(Outcome.PROPAGATION_FAILED, "worker_crash", int(t),
                      message=message)


# the record of a design whose simulation raised a Python exception;
# message is the traceback
def bug(t, message):
    return EvalResult(Outcome.BUG, "bug", int(t), message=message)


# the four values that analysis.constellationAnalysis has always given:
#   [3 sigma GDoP, 3 sigma HDoP, mean delta v, t] (t an int) for a
#   measured design, and the penalty four times for a failed design
def legacy_values(result, penalty):
    if result.outcome in (Outcome.OK, Outcome.PARTIAL):
        return [result.gdop_3sigma, result.hdop_3sigma, result.mean_dv,
                int(result.t)]
    if result.outcome == Outcome.PROPAGATION_FAILED:
        return [float(penalty)] * 4
    raise ValueError("a %s result has no legacy values" %
                     (result.outcome.name, ))


# the number of inequality constraints of the problem for the limits
# settings.constraints: 3 (GDoP, HDoP, delta v), plus 1 if the number of
# satellites is limited (max_satellites is not None), plus 1 if coverage
# gaps are permitted (max_coverage_gap is not None)
def constraint_count(limits):
    return (3 + (limits.max_satellites is not None)
            + (limits.max_apoapsis is not None)
            + (limits.max_coverage_gap is not None))


# the apoapsis radius a (1 + e) of each design x (N, 7), in km (a is in km)
def apoapsis_radius(x):
    x = np.atleast_2d(np.asarray(x, dtype=float))
    return x[:, 0] * (1.0 + x[:, 1])


# the GDoP or HDoP objective of a measured design when coverage gaps are
# permitted: mean + 3 std over the covered samples only (CoveredStats),
# and at most the penalty. Near the edge of the coverage, the geometry at
# some covered samples is nearly singular, so the covered mean + 3 std can
# be much larger than the penalty. Without the limit, CTAEA would then
# rank a measured design with gaps below a design whose propagation failed
# (which gets the penalty). The penalty is also the value if no sample is
# covered
def _covered_objective(stats, penalty):
    value = stats.mean_3std
    if math.isnan(value) or value > penalty:
        return float(penalty)
    return value


# the F and G arrays of pymoo for the designs x (N, 7) and their results,
# with the limits `limits` (settings.constraints).
#
# With constraints.max_coverage_gap None (the default), the numbers are
# those of the old iterationProblem._evaluate bit for bit:
#   F = [3 sigma GDoP, 3 sigma HDoP, mean delta v, t]; the delta v is a
#       rate in km/s per year (dv.station_keeping_dv); a failed design
#       gets the penalty for all four (also for t). A DOP sample without a
#       value counts as the penalty
#   G = [t - max_satellites, gdop - max_gdop, hdop - max_hdop,
#        dv - max_dv_per_year], with t from x
#
# With max_satellites None, there is no first column t - max_satellites:
# a design with any number of satellites can be feasible. The number of
# satellites is still the objective t, so CTAEA prefers fewer satellites.
#
# With max_apoapsis a radius in km, a column apoapsis / max_apoapsis - 1
# follows the delta v column (before the gap column). It comes from x
# only: the design is simulated all the same. Above about half of the Hill
# sphere of the Moon (about 60,000 km), the pull of the Earth makes most
# orbits fail or escape. The column is a fraction, so that its size is
# comparable with the other constraints of a measured design.
#
# With max_coverage_gap a fraction (coverage gaps permitted):
#   F   the GDoP and HDoP of a measured design are mean + 3 std over the
#       covered samples only, at most the penalty (the penalty if no
#       sample is covered); the other values are as above
#   G   a last column g5 = gap fraction - max_coverage_gap. A design that
#       was not measured (a failed propagation) counts as a gap fraction
#       of 1, so it violates g5 too
# The raw measurements are in each EvalResult, so this needs no new
# simulation.
# Raises EvaluationBugError if any result is a BUG
def encode(results, x, limits):
    results = list(results)
    bugs = [r for r in results if r.outcome == Outcome.BUG]
    if bugs:
        raise EvaluationBugError(bugs)
    penalty = limits.penalty
    x = np.atleast_2d(np.asarray(x, dtype=float))
    # s and p are rounded as in constellation.py
    nSats = np.round(x[:, 4]) * np.round(x[:, 5])
    values = np.array([legacy_values(r, penalty) for r in results],
                      dtype=float).reshape(-1, 4)
    gapLimit = limits.max_coverage_gap
    if gapLimit is not None:
        # the covered-sample DOP replaces the 3 sigma DOP with gaps as the
        # penalty, for the measured designs only
        for k, r in enumerate(results):
            if r.outcome in (Outcome.OK, Outcome.PARTIAL):
                values[k, 0] = _covered_objective(r.gdop, penalty)
                values[k, 1] = _covered_objective(r.hdop, penalty)

    gdop = values[:, 0]
    hdop = values[:, 1]
    deltav = values[:, 2]
    t = values[:, 3]
    # a design with a positive value violates the constraint and is
    # discarded by CTAEA
    columns = []
    if limits.max_satellites is not None:
        columns.append(nSats - limits.max_satellites)
    columns.append(gdop - limits.max_gdop)
    columns.append(hdop - limits.max_hdop)
    columns.append(deltav - limits.max_dv_per_year)
    if limits.max_apoapsis is not None:
        columns.append(apoapsis_radius(x) / limits.max_apoapsis - 1.0)
    F = np.column_stack([gdop, hdop, deltav, t])
    if gapLimit is None:
        G = np.column_stack(columns)
        return F, G

    # the gap fraction of each design: 1 (all gaps) if the design was not
    # measured or has no DOP sample
    gaps = np.array([
        r.gap_fraction if r.outcome in (Outcome.OK, Outcome.PARTIAL)
        and not math.isnan(r.gap_fraction) else 1.0 for r in results],
        dtype=float).reshape(-1)
    columns.append(gaps - gapLimit)
    G = np.column_stack(columns)
    return F, G


# numeric values of each design for the out dictionary of pymoo, which
# copies each key to the individuals (and so to the saved generations).
# The keys are not used by the optimisation
def extras(results):
    results = list(results)
    return {
        "outcome": np.array([int(r.outcome) for r in results], dtype=float),
        "gap_fraction": np.array([r.gap_fraction for r in results],
                                 dtype=float),
        "n_nan_dv": np.array([r.n_nan_dv for r in results], dtype=float),
    }


# NaN and infinite values become None (null in JSON), which strict JSON
# readers accept
def _json_value(value):
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    return value


# the JSON record of one evaluated design: x is its design vector,
# generation the number of the generation (None if unknown) and session
# the session of main.py that evaluated it (None if unknown). A generation
# can be evaluated more than once (after --resume from an earlier
# generation, or after a BUG stop), so a reader keeps the records of the
# last session of each generation
def record(result, x, generation=None, session=None):
    fields = dataclasses.asdict(result)
    fields["outcome"] = result.outcome.name
    data = {"session": session, "generation": generation,
            "x": [float(v) for v in np.asarray(x, dtype=float).reshape(-1)]}
    data.update(fields)
    return _json_value(data)


# appends one JSON line for each design to the file at path (made if it
# does not exist). Each line is written whole, so a run that is stopped
# leaves complete lines
def append_jsonl(path, results, X, generation=None, session=None):
    lines = [json.dumps(record(r, x, generation, session), allow_nan=False)
             for r, x in zip(results, np.asarray(X, dtype=float))]
    with open(path, "a", encoding="utf-8") as handle:
        for line in lines:
            handle.write(line + "\n")


# the outcome buckets of the progress display (main.format_summary,
# progress.jsonl and progress.py). Each design goes in one bucket only,
# so the buckets add up to the number of evaluated designs:
#   ok       OK: the propagation completed and nothing was missing
#   gaps     PARTIAL with coverage gaps only (reason "coverage_gap")
#   escapes  PARTIAL with one or more satellites without a closed orbit at
#            the end (reason "nan_dv" or "coverage_gap+nan_dv", or
#            n_nan_dv > 0). A design with gaps AND escapes is an escape:
#            the lost satellite is the larger problem
#   failed   PROPAGATION_FAILED, for each reason ("surface_impact",
#            "orekit_error", "frame_error", ...)
#   bug      BUG (a Python error; the run stops after the generation)
BUCKETS = ("ok", "gaps", "escapes", "failed", "bug")


# the bucket of one design from its outcome (an Outcome, its name or its
# number), its reason and its number of NaN delta v values. A reader of
# evaluations.jsonl can use it with the fields of a record
def outcome_bucket(outcome, reason="", n_nan_dv=0):
    if isinstance(outcome, str):
        outcome = Outcome[outcome]
    outcome = Outcome(outcome)
    if outcome == Outcome.OK:
        return "ok"
    if outcome == Outcome.PROPAGATION_FAILED:
        return "failed"
    if outcome == Outcome.BUG:
        return "bug"
    parts = (reason or "").split("+")
    if "nan_dv" in parts or (n_nan_dv or 0) > 0:
        return "escapes"
    return "gaps"


# the counts of the outcome buckets of the results (see BUCKETS), as a
# dict with one int for each bucket, and the details:
#   escaped_satellites  the sum of n_nan_dv over all the designs
#   escapes_with_gaps   the escapes that also have coverage gaps
#   failed_reasons      {reason: count} of the failed designs
def outcome_counts(results):
    counts = dict.fromkeys(BUCKETS, 0)
    details = {"escaped_satellites": 0, "escapes_with_gaps": 0,
               "failed_reasons": {}}
    for r in results:
        bucket = outcome_bucket(r.outcome, r.reason, r.n_nan_dv)
        counts[bucket] += 1
        details["escaped_satellites"] += int(r.n_nan_dv or 0)
        if bucket == "escapes" and (
                "coverage_gap" in (r.reason or "").split("+")):
            details["escapes_with_gaps"] += 1
        if bucket == "failed":
            reasons = details["failed_reasons"]
            reasons[r.reason] = reasons.get(r.reason, 0) + 1
    return counts, details
