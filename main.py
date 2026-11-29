# Runs the CTAEA optimisation of the lunar GNSS constellation with pymoo 0.6.
#
# Usage (from the repository folder):
#   python main.py [--config FILE] [--resume FILE] [--generations-dir DIR]
#                  [--cpus N]
#
# All the settings are in config.yaml (see config.py). A new run stores
# its settings in <generations dir>/settings.yaml, and --resume continues
# with the settings stored with the run, not with config.yaml (see
# store_settings and resume_settings).
#
# Each design is simulated by analysis.designEvaluation() in a pool of
# worker processes. Each worker returns an evaluation.EvalResult (an
# outcome, a reason and the raw measurements), and evaluation.encode()
# makes the objectives and constraints of pymoo from them in this process.
# One JSON line for each design is appended to
# <generations dir>/evaluations.jsonl. Each worker starts its own JVM ONCE, in the pool
# initializer (orekit_setup.init_orekit), and keeps it for every design it
# simulates. One pool is used for the whole run. If a worker crashes, a new
# worker is started and the design is sent again (workers.SupervisedPool).
#
# The run stops when the hypervolume of the feasible designs does not
# increase enough over some generations, or at a limit of generations or
# hours (HypervolumeTermination, optimiser.termination of the settings).
# One JSON line for each generation is appended to
# <generations dir>/progress.jsonl, and a summary of the generation is
# printed (see _report_progress and format_summary). progress.py draws the
# lines as a PNG file; this module does not import matplotlib.
#
# Importing this module does NOT start the JVM, so other scripts (and
# pickle, when it loads a saved generation) can import it safely.
#
# The saved generation files refer to the classes iterationProblem,
# IntegerRepair and HypervolumeTermination and to the function
# compare_parents, and pymoo calls poolHandler, so none of these names may
# change.
#
# Generation files written by the old pymoo 0.4 version (for example the
# files in generationsOld/) cannot be loaded with pymoo 0.6: load_run()
# raises dataPrep.Pymoo04FileError for them.
import argparse
import atexit
import copy
import datetime
import glob
import json
import multiprocessing
import os
import sys
import time
import traceback
from multiprocessing import get_context

import numpy as np

import config
from config import settings
import analysis
import evaluation
import simulation
import orekit_setup
import workers

# raised by iterationProblem._evaluate when a design gave a Python error
# (see evaluation.EvaluationBugError)
EvaluationBugError = evaluation.EvaluationBugError

from pymoo.core.problem import Problem
from pymoo.core.repair import Repair
from pymoo.core.termination import Termination

# tqdm only displays the progress through each generation; the
# optimisation runs without it
try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - depends on the environment

    def tqdm(iterable, **kwargs):
        return iterable


# the pool of worker processes, created by get_pool() when it is first
# needed and then reused for every generation
_pool = None
# True once close_pool() has been registered to run when Python exits
_closeRegistered = False
# the JSON Lines file to which _evaluate appends one record for each
# evaluated design, or None for no records. main() sets it (see
# set_evaluations_log). It is a module variable and not an attribute of
# iterationProblem, so it is not saved in the generation files
_evaluationsLog = None
# the session written in each evaluation record (see new_session), or None
_evaluationsSession = None
# the JSON Lines file to which HypervolumeTermination appends one line for
# each generation, or None. It has the session of the evaluation records.
# main() sets it to <generations dir>/PROGRESS_FILE
_progressLog = None
PROGRESS_FILE = "progress.jsonl"
# the data of the generation that runs now, for the progress report of
# _report_progress. These are module variables, so nothing new is saved in
# the generation files:
#   _generationResults   the EvalResults of the designs that _evaluate has
#                        evaluated since the last report
#   _generationFeasible  how many of these designs are feasible (G <= 0)
#   _generationStart     the clock (_clock) when run_optimisation started
#                        the generation, or None
#   _generationSeconds   the wall time of each generation of this session
_generationResults = []
_generationFeasible = 0
_generationStart = None
_generationSeconds = []


# sets the file for the evaluation records (None: no records) and the
# session written in each record, and returns the previous (path, session)
def set_evaluations_log(path, session=None):
    global _evaluationsLog, _evaluationsSession
    previous = (_evaluationsLog, _evaluationsSession)
    _evaluationsLog, _evaluationsSession = path, session
    return previous


# sets the file for the progress lines of HypervolumeTermination (None: no
# lines) and returns the previous file
def set_progress_log(path):
    global _progressLog
    previous = _progressLog
    _progressLog = path
    return previous


# a new session name for the evaluation records: the UTC start time and
# the process number, for example "20261124T101500.123456Z-4242". Each
# call of main() has its own session, so the records of a generation that
# is evaluated again (--resume) can be told apart from the earlier ones
def new_session():
    now = datetime.datetime.now(datetime.timezone.utc)
    return "%s-%d" % (now.strftime("%Y%m%dT%H%M%S.%fZ"), os.getpid())


# indices of the integer design variables s and p in each design vector
INTEGER_VARIABLES = [4, 5]


# the allowed whole numbers of s and p: (lower, upper) arrays from
# optimiser.bounds of the settings file
def integer_bounds():
    bounds = settings.optimiser.bounds
    lower = np.array([bounds.s[0], bounds.p[0]], dtype=float)
    upper = np.array([bounds.s[1], bounds.p[1]], dtype=float)
    return lower, upper


# define a class to handle the optimisation within Pymoo
class iterationProblem(Problem):
    def __init__(self):
        # defines the bounds for each of the variables under consideration
        # a (km), e, i (deg), aop (deg), s, p, f_fraction, from
        # optimiser.bounds of the settings file
        bounds = settings.optimiser.bounds
        lowerBounds = np.array(bounds.lower())
        upperBounds = np.array(bounds.upper())
        # the float operators see the integer variables in bounds that are
        # optimiser.integer_margin (0.5) wider at each end, as pymoo 0.4
        # did, so that after rounding (see IntegerRepair) every whole number
        # in the range is equally likely. With the exact bounds, the end
        # values would only get half the chance of the other values
        margin = settings.optimiser.integer_margin
        integerLower, integerUpper = integer_bounds()
        lowerBounds[INTEGER_VARIABLES] = integerLower - margin
        upperBounds[INTEGER_VARIABLES] = integerUpper + margin

        super().__init__(
            n_var=7,  # a, e, i, aop, s, p, f
            n_obj=4,  # gdop, hdop, deltav, t
            # GDoP, HDoP and delta v, plus the number of satellites, the
            # apoapsis and the coverage gaps if constraints.max_satellites,
            # max_apoapsis and max_coverage_gap are set (see
            # evaluation.encode and evaluation.constraint_count).
            # n_ieq_constr is an attribute of every pymoo Problem, so it is
            # saved with the generations, and a resumed run uses the
            # settings stored with the run (see resume_settings)
            n_ieq_constr=evaluation.constraint_count(settings.constraints),
            xl=lowerBounds,
            xu=upperBounds,
            # pymoo then passes the algorithm to _evaluate, which writes
            # the number of the generation in the evaluation records.
            # requires_kwargs is an attribute of every pymoo 0.6 Problem,
            # so the saved generations of older runs have it too (False:
            # their records have no generation number, see main())
            requires_kwargs=True)

    def _evaluate(self, x, out, *args, **kwargs):
        x = np.asarray(x, dtype=float)
        # the number of constraints is fixed when the problem is made. A
        # run that was started with another max_coverage_gap setting would
        # give G with the wrong number of columns. It is checked before any
        # design is simulated
        check_constraint_count(self)

        # every design is simulated, whatever its number of satellites
        # (before, a design with more than 60 was not simulated and got the
        # penalty). With constraints.max_satellites a number, a larger
        # design violates constraint g1, but its measured objectives tell
        # CTAEA how far it is from a good design
        results = list(poolHandler(x)) if len(x) else []

        # the records are written before encode(), so that the record of
        # a BUG is kept too. pymoo passes the algorithm, whose n_iter is the
        # number of the generation that is evaluated
        if _evaluationsLog is not None:
            algorithm = kwargs.get("algorithm")
            evaluation.append_jsonl(_evaluationsLog, results, x,
                                    getattr(algorithm, "n_iter", None),
                                    _evaluationsSession)

        # the objectives and constraints (all limits are in config.yaml).
        # A BUG result raises EvaluationBugError here, before pymoo stores
        # anything, so run_optimisation() stops before save_generation()
        # and --resume repeats this generation
        F, G = evaluation.encode(results, x, settings.constraints)
        # kept for the progress report of the generation (see
        # _report_progress)
        _note_evaluated(results, G)
        # returns the results of the current iteration back to CTAEA
        out["F"] = F
        out["G"] = G
        # pymoo copies these keys to each individual; the optimisation
        # does not use them (see evaluation.extras)
        out.update(evaluation.extras(results))


# raised when the settings give another number of constraints than the
# problem of the run has
class ConstraintCountError(ValueError):
    pass


# raises ConstraintCountError if constraints.max_satellites, max_apoapsis
# and max_coverage_gap of the current settings give another number
# of constraints than the problem (of a new or a saved run) has
def check_constraint_count(problem):
    expected = evaluation.constraint_count(settings.constraints)
    if problem.n_ieq_constr != expected:
        raise ConstraintCountError(
            "constraints.max_satellites (%s), "
            "constraints.max_apoapsis (%s) and "
            "constraints.max_coverage_gap (%s) give %d constraints, but "
            "this run was started with %d. Use the settings of the run "
            "(see resume_settings): a run from before the settings were "
            "stored needs max_satellites: 60, max_apoapsis: null and "
            "max_coverage_gap: null" %
            (settings.constraints.max_satellites,
             settings.constraints.max_apoapsis,
             settings.constraints.max_coverage_gap, expected,
             problem.n_ieq_constr))


# the number of satellites of a design vector (s and p rounded as in
# constellation.py)
def design_size(config):
    return int(np.round(float(config[4])) * np.round(float(config[5])))


# True for a Java exception (JPype raises each one as a jpype.JException).
# jpype is imported here, so that importing main does not need it
def _is_java_error(error):
    try:
        from jpype import JException
    except ImportError:  # pragma: no cover - depends on the environment
        return False
    return isinstance(error, JException)


# setup up and runs the simulation for the given constellation configuration
# and returns its evaluation.EvalResult
# The time between DOP samples and the number of surface points are set in
# config.yaml (simulation.step_size and simulation.points)
def analyses(config):
    try:
        # performs the simulation for the given constellation design
        return analysis.designEvaluation(config,
                                         settings.simulation.step_size,
                                         settings.simulation.points)
    except Exception as error:
        # the exception is caught here, in the worker, so that the pool
        # survives. A Java exception is a failure of the design. Any other
        # exception is a bug in the program: its record is a BUG, and
        # iterationProblem._evaluate stops the run with the traceback
        print("\nsimulation failed for design %s:" % (list(config), ),
              file=sys.stderr)
        traceback.print_exc()
        if _is_java_error(error):
            return evaluation.java_failure(
                design_size(config),
                simulation.error_message(error))
        return evaluation.bug(design_size(config), traceback.format_exc())


# returns the multiprocessing context for the worker pool. 'forkserver'
# starts each worker from a small clean process, which keeps the memory of
# each worker low; it does not exist on Windows, where 'spawn' is used
def _pool_context():
    if "forkserver" in multiprocessing.get_all_start_methods():
        return get_context("forkserver")
    return get_context("spawn")


# the record of a design whose worker stopped (for example a SIGSEGV of
# its JVM) more than settings.parallel.retries times, or took more than
# settings.parallel.timeout_minutes: a PROPAGATION_FAILED with the reason
# "worker_crash", so the design is infeasible and the run continues
def worker_failure(config, message):
    return evaluation.worker_crash(design_size(config), message)


# writes one line of the pool (a crash or a retry) above the progress bar
def pool_log(message):
    write = getattr(tqdm, "write", None)
    if write is not None:
        write(message, file=sys.stderr)
    else:
        print(message, file=sys.stderr)


# returns the pool of worker processes, and creates it on the first call
# cpus is the number of worker processes (default settings.parallel.cpus)
# BE CAREFUL WITH RAM USAGE!!! Each worker runs its own JVM, whose heap is
# limited by settings.orekit.jvm_max_heap
def get_pool(cpus=None):
    global _pool, _closeRegistered
    if _pool is None:
        if cpus is None:
            cpus = settings.parallel.cpus
        # a worker whose initializer fails is replaced by a new worker that
        # fails again, without end. So the data files are checked here,
        # in this process, before any worker starts
        orekit_setup.check_data_files(source=settings.source,
                                      **orekit_setup.data_paths(settings))
        # a worker whose JVM crashes is replaced, and its design is sent
        # again (see workers.py and settings.parallel)
        minutes = settings.parallel.timeout_minutes
        _pool = workers.SupervisedPool(
            _pool_context(), int(cpus),
            initializer=orekit_setup.init_orekit,
            maxtasksperchild=settings.parallel.max_tasks_per_child,
            retries=settings.parallel.retries,
            timeout=None if minutes is None else 60.0 * minutes,
            on_failure=worker_failure, log=pool_log)
        if not _closeRegistered:
            atexit.register(close_pool)
            _closeRegistered = True
    return _pool


# stops the worker processes. Every generation waits for all its results,
# so no work is lost when the workers are stopped. terminate() is used and
# not close(), because close() waits for the workers, which can hang after
# Ctrl+C
def close_pool():
    global _pool
    if _pool is not None:
        pool, _pool = _pool, None
        pool.terminate()
        pool.join()


# returns the order in which the designs are sent to the workers: the
# designs with the most satellites first (a stable sort, so designs with
# the same number keep their order). The time of a design grows with its
# number of satellites (correlation 0.75), so the long designs start
# first and the short designs fill the gaps at the end of the generation.
# With the measured times of 156 designs on 8 workers, this order gave
# 112.9 s in place of 116 s, and the best possible order 112.3 s
def simulation_order(configs):
    configs = np.asarray(configs, dtype=float)
    if configs.size == 0:
        return np.zeros(0, dtype=int)
    configs = configs.reshape(len(configs), -1)
    nSats = np.round(configs[:, 4]) * np.round(configs[:, 5])
    return np.argsort(-nSats, kind="stable")


# function to handle the multiprocessing of the simulation by using a pool
# The designs go to the workers in simulation_order(), and the results come
# back in the order of configs
def poolHandler(configs):
    pool = get_pool()
    order = simulation_order(configs)
    ordered = [configs[k] for k in order]
    # maps the current list of configurations onto the multiprocessing pool
    # tqdm is used to display the current progress through the current
    # iteration. After each result, the bar also shows the failed designs,
    # the designs with gaps and escapes, and the lost satellites so far
    # (see show_counts)
    # the log lines of the pool name each design by its row in configs
    labels = ["%d (%d satellites)" % (k, design_size(configs[k]))
              for k in order]
    bar = tqdm(pool.imap(analyses, ordered, chunksize=1, labels=labels),
               total=len(ordered))
    simulated = []
    for result in bar:
        simulated.append(result)
        show_counts(bar, simulated)
    results = [None] * len(simulated)
    for position, k in enumerate(order):
        results[k] = simulated[position]
    return results


# shows the outcome counts of the results so far after the progress bar
# (tqdm set_postfix), for example "failed=3, gaps=7, escapes=2,
# lost_sats=5". lost_sats is the number of escaped satellites (the sum of
# n_nan_dv). bug is shown only when there is one. The bar keeps its ETA.
# The fallback tqdm (without the package) has no set_postfix: then
# nothing is shown
def show_counts(bar, results):
    setter = getattr(bar, "set_postfix", None)
    if setter is None:
        return
    counts, details = evaluation.outcome_counts(results)
    postfix = {"failed": counts["failed"], "gaps": counts["gaps"],
               "escapes": counts["escapes"],
               "lost_sats": details["escaped_satellites"]}
    if counts["bug"]:
        postfix["bug"] = counts["bug"]
    setter(postfix)


# keeps the results of a call of _evaluate and the number of its feasible
# designs (each constraint of G is 0 or less, as pymoo calculates it) for
# the progress report of the generation
def _note_evaluated(results, G):
    global _generationFeasible
    _generationResults.extend(results)
    if not len(results):
        return
    G = np.asarray(G, dtype=float).reshape(len(results), -1)
    _generationFeasible += int(np.count_nonzero(np.all(G <= 0.0, axis=1)))


# takes the data of the generation that _note_evaluated kept: (results,
# number of feasible designs), and starts again for the next generation
def _take_evaluated():
    global _generationFeasible
    results = list(_generationResults)
    feasible = _generationFeasible
    del _generationResults[:]
    _generationFeasible = 0
    return results, feasible


# takes the wall time of the generation that runs now (from
# _generationStart) and keeps it for the mean of this session. Returns
# (seconds, mean seconds of this session); (None, mean) if no generation
# was started (for example in the report of a resume)
def _take_generation_time():
    global _generationStart
    seconds = None
    if _generationStart is not None:
        seconds = max(0.0, _clock() - _generationStart)
        _generationSeconds.append(seconds)
        _generationStart = None
    mean = (sum(_generationSeconds) / len(_generationSeconds)
            if _generationSeconds else None)
    return seconds, mean


# rounds the integer variables s and p of each design to whole numbers
# pymoo 0.6 has no mixed-variable operators for an array problem, so the
# float operators are applied to all seven variables and this repair rounds
# s and p after the sampling and after each mating (CTAEA gives it to the
# Initialization and to the Mating, see pymoo/algorithms/base/genetic.py).
# This is what the IntegerFromFloat operators of pymoo 0.4 did (float
# operator on bounds 0.5 wider, then rounding). Each value is rounded half
# up and then limited to [3, 10], so 2.5 gives 3 and 10.5 gives 10 (np.round
# would give 2 for 2.5). The array stays float: pymoo's RoundingRepair is
# not used, because it changes the whole array to int
class IntegerRepair(Repair):
    def _do(self, problem, X, **kwargs):
        X = np.array(X, dtype=float)
        rounded = np.floor(X[:, INTEGER_VARIABLES] + 0.5)
        lower, upper = integer_bounds()
        X[:, INTEGER_VARIABLES] = np.clip(rounded, lower, upper)
        return X


# the binary tournament of CTAEA (pymoo.algorithms.moo.ctaea
# comp_by_cv_dom_then_random), unchanged. In pymoo 0.6.2 that function is
# wrapped by pymoo.util.default_random_state, which gives a local function
# that pickle cannot save. The default selection of CTAEA keeps it, so a
# saved generation file could not be written. This module-level function
# can be pickled and only calls the pymoo function
def compare_parents(pop, P, **kwargs):
    from pymoo.algorithms.moo.ctaea import comp_by_cv_dom_then_random
    return comp_by_cv_dom_then_random(pop, P, **kwargs)


# creates the CTAEA algorithm with the same settings as the original runs
# (pymoo 0.4.2.2 with mixed-variable operators). The differences from
# pymoo 0.4 are:
#   - the integer variables s and p use the float operators followed by
#     IntegerRepair. As in pymoo 0.4, the float operators see their bounds
#     0.5 wider at each end (optimiser.integer_margin), so every value from
#     3 to 10 is equally likely
#   - the mutation probability of each variable is now 1/7 for all seven
#     variables. pymoo 0.4 applied PM to each type of variable separately:
#     1/5 for each of the five reals and 1/2 for each of the two integers
#   - none for the crossover probability: it is 0.9, the value that the
#     original runs used. The old main.py asked for prob=0.75, but pymoo 0.4
#     ignored it: MixedVariableCrossover made one decision for each mating
#     with the default probability 0.9 of its base class Crossover, and used
#     only the _do of its sub-operators, so their prob=0.75 had no effect
def build_algorithm():
    from pymoo.algorithms.moo.ctaea import CTAEA, RestrictedMating
    from pymoo.operators.crossover.sbx import SBX
    from pymoo.operators.mutation.pm import PM
    from pymoo.operators.sampling.rnd import FloatRandomSampling
    from pymoo.util.ref_dirs import get_reference_directions

    # all the values below come from the optimiser section of the
    # settings file
    opt = settings.optimiser
    # defines the directions within the objective space through which
    # the CTAEA algorithm will search, one for each design of a
    # generation. pymoo 0.6 always calculates the energy directions with
    # the random seed 1 (ReferenceDirectionFactory.do in
    # pymoo/util/reference_direction.py), and the seed given here is
    # ignored, so the directions are the same in each run
    ref_dirs = get_reference_directions(opt.reference_directions.method, 4,
                                        opt.population_size,
                                        seed=opt.reference_directions.seed)
    # defines the random sampling used for the selection of configurations
    sampling = FloatRandomSampling()
    # defines the crossover model used. n_offsprings=2 is the SBX default
    # that the original runs used (the default crossover of CTAEA has 1)
    crossover = SBX(prob=opt.crossover.prob, eta=opt.crossover.eta,
                    n_offsprings=opt.crossover.n_offsprings)
    # defines the mutation model used. prob=1.0 mutates every offspring, as
    # pymoo 0.4 did (the pymoo 0.6 default is 0.9)
    mutation = PM(prob=opt.mutation.prob, eta=opt.mutation.eta)
    # creates a object containing the CTAEA algorithm with the
    # given directions, sampling, crossover, and mutation defined
    # above
    return CTAEA(
        ref_dirs=ref_dirs,
        sampling=sampling,
        selection=RestrictedMating(func_comp=compare_parents),
        crossover=crossover,
        mutation=mutation,
        repair=IntegerRepair(),
        eliminate_duplicates=True)


# the clock of HypervolumeTermination, in seconds. A module function, so
# that a test can replace it
def _clock():
    return time.monotonic()


# the box in which the hypervolume is calculated, as two arrays (lower,
# upper) in the order of F (GDoP, HDoP, delta v, T). The box is fixed by
# the settings and does not move with the front:
#   lower: 0, 0, 0 and the smallest number of satellites s_lo * p_lo
#   upper: constraints.max_gdop, max_hdop, max_dv_per_year and
#          max_satellites (or s_hi * p_hi when max_satellites is null)
# A feasible design satisfies the limits, so its GDoP, HDoP and delta v are
# in the box
def hypervolume_box():
    limits = settings.constraints
    bounds = settings.optimiser.bounds
    smallest = bounds.s[0] * bounds.p[0]
    largest = bounds.s[1] * bounds.p[1]
    tUpper = (largest if limits.max_satellites is None
              else limits.max_satellites)
    lower = np.array([0.0, 0.0, 0.0, smallest], dtype=float)
    upper = np.array([limits.max_gdop, limits.max_hdop,
                      limits.max_dv_per_year, tUpper], dtype=float)
    return lower, upper


# the hypervolume of the objective vectors F (N, 4) in the box (lower,
# upper), normalised so that the box has the volume 1. Each objective is
# scaled to (F - lower) / (upper - lower), and the reference point is 1 in
# each objective. A point with a value at or above the upper end of the box
# (or with a value that is not finite) does not dominate the reference
# point, so it adds no volume and is removed here. A value below the lower
# end is set to the lower end, so the result is never more than 1. With no
# point left, or a box with no volume, the result is 0. pymoo calculates
# the volume with moocore
def normalised_hypervolume(F, lower, upper):
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    F = np.asarray(F, dtype=float).reshape(-1, len(lower))
    F = F[np.all(np.isfinite(F), axis=1) & np.all(F < upper, axis=1)]
    if len(F) == 0 or np.any(upper <= lower):
        return 0.0
    scaled = np.maximum((F - lower) / (upper - lower), 0.0)
    from pymoo.indicators.hv import Hypervolume
    indicator = Hypervolume(ref_point=np.ones(len(lower)),
                            norm_ref_point=False)
    return float(indicator.do(scaled))


# the objectives F of the feasible designs that the algorithm keeps: the
# feasible designs of algorithm.pop and of algorithm.da, as one array
# (N, 4). algorithm.opt is not used. In pymoo 0.6.2, CTAEA sets opt to
# the first non-dominated front of its convergence archive (pop). When
# the archive has fewer feasible designs than the population size, it is
# filled with infeasible designs, and the front is sorted on F only: so
# opt then has infeasible designs, and a feasible design that an
# infeasible design dominates is not in it. With no feasible design, opt
# is the one design with the smallest violation. The feasible designs of
# pop are all the feasible designs of the archive, and the diversity
# archive (da) can keep some more. A dominated design adds no volume, so
# the whole set can be given to the hypervolume. A design can be in pop
# and in da, so each objective vector is given only once
def feasible_objectives(algorithm, n_obj=4):
    parts = []
    for name in ("pop", "da"):
        population = getattr(algorithm, name, None)
        if population is None or len(population) == 0:
            continue
        F, feasible = population.get("F", "feas")
        F = np.asarray(F, dtype=float).reshape(len(population), -1)
        feasible = np.asarray(feasible, dtype=bool).reshape(-1)
        parts.append(F[feasible])
    if not parts:
        return np.zeros((0, n_obj))
    return np.unique(np.vstack(parts), axis=0)


# the non-dominated rows of F (N, n_obj), all objectives minimised: the
# rows that no other row dominates (no larger in each objective and
# smaller in one). Equal rows are given once
def nondominated(F, n_obj=4):
    F = np.unique(np.asarray(F, dtype=float).reshape(-1, n_obj), axis=0)
    keep = np.ones(len(F), dtype=bool)
    for k in range(len(F)):
        dominates = (np.all(F <= F[k], axis=1) & np.any(F < F[k], axis=1))
        keep[k] = not dominates.any()
    return F[keep]


# the number of rows of front that are not rows of previous (the same
# objective vector, value for value). None if previous is None
def count_new(front, previous):
    if previous is None:
        return None
    front = np.asarray(front, dtype=float)
    known = {tuple(row) for row in np.asarray(previous, float).tolist()}
    return int(sum(tuple(row) not in known for row in front.tolist()))


# stops the run when the front of the feasible designs stops improving
# (optimiser.termination of the settings file). After each generation it
# calculates the hypervolume of the feasible designs in the fixed box of
# hypervolume_box (see normalised_hypervolume), keeps it in history (a
# list of (generation, hypervolume)) and stops when:
#   - the generation is max_generations or later, or
#   - max_hours is set and the time since this object was made (or loaded)
#     in this process is max_hours or more, or
#   - the generation is min_generations or later, the history has the
#     hypervolume of the generation `window` generations before, the
#     hypervolume now is more than 0 and the relative gain
#     (now - then) / now is less than hv_tol. A hypervolume that becomes
#     smaller gives a negative gain, which also stops the run.
# With no feasible design the hypervolume is 0 and only max_generations or
# max_hours stops the run.
#
# pymoo 0.6 calls update(algorithm) at the end of each generation, before
# it increments n_gen, so n_gen is then the number of the generation that
# has just completed. has_next() stops the loop only when the value of
# _update is 1.0 or more (Termination.has_terminated: perc >= 1.0), so
# the value n_gen / max_generations (less than 1) never stops a run.
#
# The object is saved with each generation (pickle), so it holds only
# numbers and lists: no file and no clock. The time is measured from
# _start, which is set again when the object is loaded, so the clock of
# max_hours starts again after --resume. Each generation adds a line to
# the progress file of set_progress_log (with the session of the
# evaluation records) and prints a summary (see _report_progress).
#
# For the count of new non-dominated designs, the object also keeps the
# non-dominated feasible objective vectors of the last generation (front,
# an array (K, 4)) and the number of that generation (front_generation).
# They are plain data. An object saved before these attributes has none
# of them, so each reader uses getattr with None. On --resume, resume()
# makes the front of the loaded generation again from its pop and da
class HypervolumeTermination(Termination):
    def __init__(self, lower, upper, min_generations, window, hv_tol,
                 max_generations, max_hours=None):
        super().__init__()
        self.lower = np.asarray(lower, dtype=float)
        self.upper = np.asarray(upper, dtype=float)
        self.min_generations = int(min_generations)
        self.window = int(window)
        self.hv_tol = float(hv_tol)
        self.max_generations = int(max_generations)
        self.max_hours = None if max_hours is None else float(max_hours)
        # (generation, hypervolume) of each generation, in order
        self.history = []
        # why the run stopped, or None
        self.reason = None
        # the non-dominated feasible objectives of generation
        # front_generation (see new_nondominated), or None
        self.front = None
        self.front_generation = None
        self._start = _clock()

    # a loaded object measures the time from when it was loaded
    def __setstate__(self, state):
        self.__dict__.update(state)
        self._start = _clock()

    # the hypervolume of the generation, or None if the history does not
    # have it
    def hypervolume_at(self, generation):
        for number, value in self.history:
            if number == generation:
                return value
        return None

    # the relative gain of the hypervolume over the last `window`
    # generations, or None if it is not defined yet
    def gain(self, generation, hypervolume):
        then = self.hypervolume_at(generation - self.window)
        if then is None or hypervolume <= 0.0:
            return None
        return (hypervolume - then) / hypervolume

    # the reason to stop after the generation, or None to continue
    def stop_reason(self, generation, gain):
        if generation >= self.max_generations:
            return ("max_generations: %d generations" %
                    self.max_generations)
        if self.max_hours is not None:
            hours = (_clock() - self._start) / 3600.0
            if hours >= self.max_hours:
                return ("max_hours: %g hours (%.3g hours in this process)"
                        % (self.max_hours, hours))
        if (generation >= self.min_generations and gain is not None
                and gain < self.hv_tol):
            return ("hv_tol: the hypervolume gain over %d generations is "
                    "%.3g, less than %g" % (self.window, gain, self.hv_tol))
        return None

    # the state of each check of the stop rule after the generation, as
    # plain data for progress.jsonl:
    #   min_generations  the generation is min_generations or later
    #   window_full      the history has the generation `window` before
    #   window_fills_at  the first generation with a full window
    #   hv_below_tol     the gain is less than hv_tol (None: no gain)
    #   max_generations  the generation is max_generations or later
    #   max_hours        the time is max_hours or more (None: no limit)
    #   hours            the hours since the object was made or loaded
    def stop_state(self, generation, gain):
        hours = (_clock() - self._start) / 3600.0
        first = self.history[0][0] if self.history else generation
        return {
            "min_generations": generation >= self.min_generations,
            "window_full": (self.hypervolume_at(generation - self.window)
                            is not None),
            "window_fills_at": int(first + self.window),
            "hv_below_tol": None if gain is None else bool(gain <
                                                           self.hv_tol),
            "max_generations": generation >= self.max_generations,
            "max_hours": (None if self.max_hours is None
                          else hours >= self.max_hours),
            "hours": hours}

    # the number of non-dominated feasible objective vectors of this
    # generation (front) that are not in the front of the generation
    # before, and keeps front for the next generation. In generation 1
    # each vector is new. None if the front of the generation before is
    # not known (for example after --resume of an older file)
    def new_nondominated(self, generation, front):
        previous = getattr(self, "front", None)
        if getattr(self, "front_generation", None) != generation - 1:
            previous = np.zeros((0, len(self.lower))) if generation == 1 \
                else None
        count = count_new(front, previous)
        self.front = np.asarray(front, dtype=float)
        self.front_generation = int(generation)
        return count

    def _record(self, generation, hypervolume):
        self.history = [entry for entry in self.history
                        if entry[0] < generation]
        self.history.append((int(generation), float(hypervolume)))

    def _progress(self, generation):
        if self.reason is not None:
            return 1.0
        return min(generation / self.max_generations, 0.999)

    def _update(self, algorithm):
        generation = int(algorithm.n_gen)
        F = feasible_objectives(algorithm, len(self.lower))
        hypervolume = normalised_hypervolume(F, self.lower, self.upper)
        self._record(generation, hypervolume)
        gain = self.gain(generation, hypervolume)
        self.reason = self.stop_reason(generation, gain)
        front = nondominated(F, len(self.lower))
        _report_progress(self, generation, hypervolume, gain, F,
                         len(front), self.new_nondominated(generation, front))
        return self._progress(generation)

    # prepares this new object to continue the run `algorithm`, loaded
    # from a generation file, whose termination was `previous`. If
    # `previous` is a HypervolumeTermination with the same box, its
    # history (up to the loaded generation) is copied, so the window does
    # not start again. Otherwise (a run from before this rule) the
    # history starts with the hypervolume of the loaded generation, and
    # the window fills again in the next generations. Then the stop rule
    # is checked for the loaded generation, without a new generation: a
    # run that has already stopped stops at once, before it simulates a
    # design. max_hours does not stop it here, because its clock starts
    # again. Returns the progress (1.0: stop)
    def resume(self, algorithm, previous=None):
        generation = completed_generations(algorithm)
        if generation < 1:
            return self.perc
        if (isinstance(previous, HypervolumeTermination)
                and np.array_equal(previous.lower, self.lower)
                and np.array_equal(previous.upper, self.upper)):
            self.history = [(int(n), float(value))
                            for n, value in previous.history
                            if n <= generation]
        F = feasible_objectives(algorithm, len(self.lower))
        # the front of the loaded generation, for the count of new
        # non-dominated designs in the next generation. It is made again
        # from pop and da of the loaded generation (as _update made it), so
        # a file saved without the front gives the count too
        front = nondominated(F, len(self.lower))
        self.front = front
        self.front_generation = int(generation)
        hypervolume = self.hypervolume_at(generation)
        if hypervolume is None:
            hypervolume = normalised_hypervolume(F, self.lower, self.upper)
            self._record(generation, hypervolume)
        gain = self.gain(generation, hypervolume)
        self.reason = self.stop_reason(generation, gain)
        if self.reason is not None:
            _report_progress(self, generation, hypervolume, gain, F,
                             len(front), None)
        else:
            print("resumed after generation %d: hypervolume %.6g, %d "
                  "generations in the history" %
                  (generation, hypervolume, len(self.history)))
        self.perc = self._progress(generation)
        return self.perc


# the termination of a new run, from optimiser.termination of the settings
# file (see HypervolumeTermination)
def build_termination():
    term = settings.optimiser.termination
    lower, upper = hypervolume_box()
    return HypervolumeTermination(lower, upper,
                                  min_generations=term.min_generations,
                                  window=term.window, hv_tol=term.hv_tol,
                                  max_generations=term.max_generations,
                                  max_hours=term.max_hours)


# on --resume: the loaded generation has the termination that it was saved
# with (an old run has the RobustTermination of the old rule). It is
# replaced with a new HypervolumeTermination from the current settings
# (the settings stored with the run), so every run continues with the
# rule of optimiser.termination. pymoo reads algorithm.termination in
# has_next() and after each generation, so the new object is used from
# here on. Returns the new termination
def replace_termination(run):
    termination = build_termination()
    termination.resume(run, previous=getattr(run, "termination", None))
    run.termination = termination
    return termination


# writes one JSON line for the generation to the progress file (if one is
# set) and prints the summary of format_summary. term is the
# HypervolumeTermination, F the feasible objective vectors of pop and da
# (see feasible_objectives), nFront the number of non-dominated vectors of
# F and nNew the number of these that are new (see new_nondominated, None
# if not known). The outcome counts and the time come from the module
# variables of the generation (see _note_evaluated and run_optimisation),
# so nothing new is saved in the generation files. The file is opened and
# closed for each line, so no object holds it.
#
# The fields of a line. The first six were there before:
#   session, generation, hv, gain, n_feasible, reason
#   gen_seconds          wall time of the generation (null: not measured)
#   mean_gen_seconds     mean wall time of the generations of this session
#   n_evaluated          designs evaluated in this generation
#   n_feasible_evaluated how many of these are feasible (null if none)
#   outcomes             {ok, gaps, escapes, failed, bug} of the evaluated
#                        designs (evaluation.BUCKETS; null if none)
#   escaped_satellites, escapes_with_gaps, failed_reasons
#                        the details of evaluation.outcome_counts
#   best                 {gdop, hdop, dv, t}: the smallest value of each
#                        objective over the feasible designs of pop and da,
#                        each objective on its own (null if none feasible)
#   n_nondominated       non-dominated vectors of F
#   n_new_nondominated   of these, the vectors that were not in the front
#                        of the generation before (null if not known)
#   limits               {gdop, hdop, dv, t}: the upper end of the
#                        hypervolume box (the constraint limits)
#   window, hv_tol, min_generations, max_generations, max_hours
#                        the stop rule
#   stop_state           the state of each check (see stop_state)
def _report_progress(term, generation, hypervolume, gain, F, nFront, nNew):
    F = np.asarray(F, dtype=float).reshape(-1, len(term.lower))
    results, nFeasible = _take_evaluated()
    seconds, mean = _take_generation_time()
    if results:
        outcomes, details = evaluation.outcome_counts(results)
    else:
        outcomes, details = None, {"escaped_satellites": None,
                                   "escapes_with_gaps": None,
                                   "failed_reasons": None}
    best = None
    if len(F):
        low = F.min(axis=0)
        best = {"gdop": float(low[0]), "hdop": float(low[1]),
                "dv": float(low[2]), "t": int(round(low[3]))}
    record = {"session": _evaluationsSession, "generation": int(generation),
              "hv": float(hypervolume),
              "gain": None if gain is None else float(gain),
              "n_feasible": int(len(F)), "reason": term.reason,
              "gen_seconds": seconds, "mean_gen_seconds": mean,
              "n_evaluated": len(results),
              "n_feasible_evaluated": nFeasible if results else None,
              "outcomes": outcomes}
    record.update(details)
    record.update({
        "best": best, "n_nondominated": int(nFront),
        "n_new_nondominated": nNew,
        "limits": dict(zip(("gdop", "hdop", "dv", "t"),
                           (float(v) for v in term.upper))),
        "window": term.window, "hv_tol": term.hv_tol,
        "min_generations": term.min_generations,
        "max_generations": term.max_generations,
        "max_hours": term.max_hours,
        "stop_state": term.stop_state(generation, gain)})
    if _progressLog is not None:
        with open(_progressLog, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
    _print_summary(format_summary(record))


# the characters of the summary that a terminal without UTF-8 cannot show,
# and their replacements
_ASCII = str.maketrans({"─": "-", "✓": "ok", "≈": "~"})


# prints the summary. A terminal that cannot show the line characters gets
# them as ASCII
def _print_summary(text):
    try:
        print(text, flush=True)
    except UnicodeEncodeError:
        print(text.translate(_ASCII), flush=True)


# a time in seconds as "42s", "3m05s" or "2h07m"
def format_duration(seconds):
    seconds = int(round(seconds))
    if seconds < 60:
        return "%ds" % seconds
    if seconds < 3600:
        return "%dm%02ds" % divmod(seconds, 60)
    return "%dh%02dm" % divmod(seconds // 60, 60)


# an estimated time as "≈ 40 s", "≈ 25 min", "≈ 4.5 h", "≈ 13 h" or "≈ 3.2 d"
def format_eta(seconds):
    hours = seconds / 3600.0
    if seconds < 60.0:
        return "≈ %d s" % max(1, int(round(seconds)))
    if hours < 1.0:
        return "≈ %d min" % max(1, int(round(seconds / 60.0)))
    if hours < 10.0:
        return "≈ %.1f h" % hours
    if hours < 72.0:
        return "≈ %.0f h" % hours
    return "≈ %.1f d" % (hours / 24.0)


# a fraction as a percentage: "0.8", "12", "0.04" (sign only if negative,
# or always with sign=True)
def format_percent(fraction, sign=False):
    value = 100.0 * fraction
    if value == 0.0 or abs(value) >= 0.095:
        text = ("%+.1f" if sign else "%.1f") % value
    else:
        text = ("%+.1g" if sign else "%.1g") % value
    return text


# the width of the first line of the summary
SUMMARY_WIDTH = 64


# the summary of one generation for the terminal, from one record of
# progress.jsonl (see _report_progress). It is a pure function: the same
# record gives the same text. A record of an older version without the
# new fields gives "n/a" for them. For example:
#
#   ── generation 42 ──────────────────────── 3m05s (mean 3m02s) ──
#   hypervolume  0.4123   +0.8 % over 20 gen  (stops below 0.5 %)
#   feasible     31 / 200 evaluated   45 kept   new non-dominated: 4 of 9
#   best         GDOP 1.31   HDOP 0.58   dV 0.21 km/s/yr   T 12
#   outcomes     ok 37   gaps 62   escapes 35 (41 sats)   failed 66
#   stop         min 30 ✓   hv window 0.8 % > 0.5 %   cap 42 / 300 (≈ 13 h)
#
# The last line "stopped" with the reason follows when the run stops
def format_summary(record):
    get = record.get
    generation = get("generation")
    state = get("stop_state") or {}
    label = "%-13s"
    lines = []

    head = "── generation %s " % generation
    tail = ""
    if get("gen_seconds") is not None:
        tail = " " + format_duration(get("gen_seconds"))
        if get("mean_gen_seconds") is not None:
            tail += " (mean %s)" % format_duration(get("mean_gen_seconds"))
        tail += " ──"
    fill = max(2, SUMMARY_WIDTH - len(head) - len(tail))
    lines.append(head + "─" * fill + tail)

    window, tol, gain = get("window"), get("hv_tol"), get("gain")
    text = label % "hypervolume" + "%.4g" % get("hv", 0.0)
    if gain is not None:
        text += "   %s %% over %s gen" % (format_percent(gain, sign=True),
                                         window if window else "?")
        if tol is not None:
            text += "  (stops below %g %%)" % (100.0 * tol)
    elif state.get("window_full") is False:
        text += "   gain n/a (window fills at generation %s)" % (
            state.get("window_fills_at"))
    elif state.get("window_full"):
        text += "   gain n/a (no feasible design yet)"
    else:
        text += "   gain n/a"
    lines.append(text)

    parts = []
    nEval = get("n_evaluated")
    if nEval:
        parts.append("%s / %d evaluated" % (get("n_feasible_evaluated"),
                                            nEval))
    parts.append("%s kept" % get("n_feasible"))
    if get("n_nondominated") is not None:
        new = get("n_new_nondominated")
        parts.append("new non-dominated: %s of %d" % (
            "n/a" if new is None else new, get("n_nondominated")))
    lines.append(label % "feasible" + "   ".join(parts))

    best = get("best")
    if best:
        text = ("GDOP %.3g   HDOP %.3g   dV %.3g km/s/yr   T %d" %
                (best["gdop"], best["hdop"], best["dv"], best["t"]))
    elif "best" in record or get("n_feasible") == 0:
        text = "none feasible"
    else:
        text = "n/a"
    lines.append(label % "best" + text)

    outcomes = get("outcomes")
    if outcomes:
        text = "ok %d   gaps %d   escapes %d" % (
            outcomes.get("ok", 0), outcomes.get("gaps", 0),
            outcomes.get("escapes", 0))
        if get("escaped_satellites"):
            text += " (%d sats)" % get("escaped_satellites")
        text += "   failed %d" % outcomes.get("failed", 0)
        if outcomes.get("bug"):
            text += "   bug %d" % outcomes["bug"]
    else:
        text = "n/a (no design evaluated)"
    lines.append(label % "outcomes" + text)

    parts = []
    minimum = get("min_generations")
    if minimum is not None:
        if state.get("min_generations") or (generation or 0) >= minimum:
            parts.append("min %d ✓" % minimum)
        else:
            parts.append("min %d (in %d gen)" % (minimum,
                                                 minimum - generation))
    if gain is None or tol is None:
        parts.append("hv window n/a")
    else:
        sign = "<" if gain < tol else ("=" if gain == tol else ">")
        parts.append("hv window %s %% %s %g %%%s" % (
            format_percent(gain), sign, 100.0 * tol,
            " ✓" if gain < tol else ""))
    cap = get("max_generations")
    if cap is not None:
        text = "cap %s / %d" % (generation, cap)
        mean = get("mean_gen_seconds")
        if generation >= cap:
            text += " ✓"
        elif mean:
            text += " (%s)" % format_eta((cap - generation) * mean)
        parts.append(text)
    if get("max_hours") is not None:
        hours = state.get("hours")
        text = "time %s / %g h" % ("?" if hours is None else "%.1f" % hours,
                                   get("max_hours"))
        if state.get("max_hours"):
            text += " ✓"
        parts.append(text)
    lines.append(label % "stop" + "   ".join(parts))
    if get("reason"):
        lines.append(label % "stopped" + get("reason"))
    return "\n".join(lines)


# creates a fresh optimisation with the given variables, objectives, and
# constraints
def new_run():
    problem = iterationProblem()
    run = copy.deepcopy(build_algorithm())
    run.setup(problem, termination=build_termination(),
              seed=settings.optimiser.seed)
    return run


# loads a saved generation to continue from it
# A file written by pymoo 0.4 (for example in generationsOld/) cannot be
# loaded: dataPrep.Pymoo04FileError tells the user to make it again
def load_run(path):
    # imported here, so that the worker processes do not load pandas
    import dataPrep
    return dataPrep.load_run(path)


# returns the number of generations that the run has completed
# pymoo 0.6 increments n_gen at the END of each generation (after the
# termination check, see Algorithm._post_advance in pymoo/core/algorithm.py),
# so between generations n_gen is the number of the NEXT generation (it is
# None before the first generation). pymoo 0.4 gave the number of the last
# completed generation
def completed_generations(run):
    if run.n_gen is None:
        return 0
    return run.n_gen - 1


# saves the state of the optimiser after a generation, as
# <generationsDir>/evolution_<n>.npy, where n is the number of completed
# generations (the same numbers as the files of pymoo 0.4)
# this allows one to restart from any generation, or load each generation
# for analysis at the end (see dataPrep.py)
def save_generation(run, generationsDir):
    path = os.path.join(generationsDir,
                        "evolution_%d.npy" % completed_generations(run))
    np.save(path, run)
    return path


# runs the optimisation process until the termination is met
# when you want to finish the current simulation simply press Ctrl+C (or
# close the cmd prompt running the script) and continue later with --resume
#
# The wall time of each generation (run.next(), from the first design to
# the termination check) is measured here for the summary and
# progress.jsonl (see _take_generation_time). The mean is over the
# generations of this call. The summary of each generation is printed by
# the termination, so nothing else is printed here
def run_optimisation(run, generationsDir):
    global _generationStart
    del _generationSeconds[:]
    _take_evaluated()
    while run.has_next():
        _generationStart = _clock()
        run.next()
        save_generation(run, generationsDir)
    _generationStart = None
    return run


def _positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return value


# reads the command line. If it gives --config FILE, that settings file is
# loaded first (config.load), so that the defaults of the other options
# (generations folder, number of workers) come from that file, and the
# worker processes read it too
def parse_args(argv=None):
    first = argparse.ArgumentParser(add_help=False)
    first.add_argument("--config", metavar="FILE", default=None)
    known, _ = first.parse_known_args(argv)
    if known.config:
        config.load(known.config)

    parser = argparse.ArgumentParser(
        description="Optimise a lunar GNSS Walker constellation with CTAEA.")
    parser.add_argument(
        "--config",
        metavar="FILE",
        default=None,
        help="settings file (default: %s, or the file in the environment "
        "variable %s)" % (os.path.basename(config.DEFAULT_CONFIG_FILE),
                          config.CONFIG_ENV))
    parser.add_argument(
        "--resume",
        metavar="FILE",
        default=None,
        help="continue from a saved generation file, for example "
        "generations/evolution_120.npy")
    # the defaults of --generations-dir and --cpus are set after the
    # parse, so that main() knows which options the command line gave: on
    # --resume, the others come from the settings stored with the run
    parser.add_argument(
        "--generations-dir",
        metavar="DIR",
        default=None,
        help="folder for the saved generations (made if it does not "
        "exist; default: %s, or with --resume the folder of FILE if it "
        "has %s)" % (settings.optimiser.generations_dir,
                     config.RUN_SETTINGS_FILE))
    parser.add_argument(
        "--cpus",
        metavar="N",
        type=_positive_int,
        default=None,
        help="number of worker processes (default: %s, or with --resume "
        "the value stored with the run)" % settings.parallel.cpus)
    args = parser.parse_args(argv)
    args.given = {name for name in ("generations_dir", "cpus")
                  if getattr(args, name) is not None}
    if args.generations_dir is None:
        args.generations_dir = settings.optimiser.generations_dir
    if args.cpus is None:
        args.cpus = settings.parallel.cpus
    return args


# raised when a folder already has the settings of another run
class SettingsMismatchError(RuntimeError):
    pass


# raised when a new run would write to a folder that already has saved
# generations (it would overwrite evolution_1.npy and the later files)
class RunExistsError(RuntimeError):
    pass


# raises RunExistsError if the folder has saved generations
# (evolution_<n>.npy)
def check_new_run_folder(folder):
    saved = sorted(glob.glob(os.path.join(glob.escape(folder),
                                          "evolution_*.npy")))
    if saved:
        raise RunExistsError(
            "%s already has the saved generations of a run (%d files, for "
            "example %s). A new run would overwrite them. Use --resume FILE "
            "to continue that run, or another --generations-dir." %
            (folder, len(saved), os.path.basename(saved[0])))


# the file with the settings stored with the run in the folder `folder`
def run_settings_file(folder):
    return os.path.join(folder, config.RUN_SETTINGS_FILE)


# the settings of a new run that writes its generations to generationsDir:
# the current settings, with the folder that the run really uses (the
# --generations-dir option can differ from the settings file)
def new_run_settings(generationsDir):
    values = settings.model_copy(deep=True)
    values.optimiser.generations_dir = os.path.abspath(generationsDir)
    return values


# stores the settings `values` of a run in <folder>/settings.yaml (with
# config.dump_settings) and returns its path. If the folder already has a settings file, it is kept when it has the
# same values; with other values, the folder has the generations of
# another run, and SettingsMismatchError stops the program before it
# mixes the two runs
def store_settings(values, folder):
    path = run_settings_file(folder)
    if os.path.exists(path):
        differences = config.diff_settings(config.read_settings(path),
                                           values)
        if differences:
            raise SettingsMismatchError(
                "%s has the settings of another run. Use another "
                "--generations-dir, or remove the old run from that "
                "folder. The differences are:\n  %s" %
                (path, "\n  ".join(config.format_differences(
                    differences, "in the folder", "in this run"))))
        return path
    return config.dump_settings(values, path)


# the settings of the worker pool that a resumed run takes from the
# settings file of the session and not from the stored run
RUNTIME_PARALLEL = ("retries", "timeout_minutes")


# on --resume FILE: loads the settings stored with the run (settings.yaml
# in the folder of FILE) with config.load, so that the worker processes
# read them too, and prints how they differ from the settings file given
# by --config (or config.yaml). The options that the command line did not
# give come from the stored run: the generations folder is the folder of
# FILE, and the number of workers is parallel.cpus of the run. Returns the
# path of the stored file, or None for a run from before the settings were
# stored: then the current settings are used, as before
def resume_settings(args):
    folder = os.path.dirname(os.path.abspath(args.resume))
    path = run_settings_file(folder)
    if not os.path.exists(path):
        print("WARNING: %s does not exist (a run from before the settings "
              "were stored with the run). The run continues with the "
              "settings of %s." % (path, settings.source), file=sys.stderr)
        return None
    live = settings.model_copy(deep=True)
    config.load(path)
    # the limits of the worker pool do not change the results, so they
    # come from the settings file of this session (config.yaml), as --cpus
    # can come from the command line
    for name in RUNTIME_PARALLEL:
        setattr(settings.parallel, name, getattr(live.parallel, name))
    differences = config.diff_settings(settings, live)
    if differences:
        print("The run continues with the settings in %s. These differ "
              "from %s:\n  %s" %
              (path, live.source, "\n  ".join(config.format_differences(
                  differences, "in the run", "in the settings file"))),
              file=sys.stderr)
    if "generations_dir" not in args.given:
        args.generations_dir = folder
    if "cpus" not in args.given:
        args.cpus = settings.parallel.cpus
    return path


def main(argv=None):
    args = parse_args(argv)
    # the stored settings are loaded first, because the defaults of the
    # options come from them
    stored = resume_settings(args) if args.resume else None

    # np.save does not create folders, so the folder for the generation
    # files is made here
    os.makedirs(args.generations_dir, exist_ok=True)

    if args.resume:
        run = load_run(args.resume)
        # stops before the pool is made and before any design is
        # simulated, if the settings give another number of constraints
        # (for example a run from before the settings were stored, resumed
        # with max_coverage_gap set in config.yaml)
        check_constraint_count(run.problem)
        # a run saved before the evaluation records has
        # requires_kwargs=False; with True, the records of the next
        # generations get their generation number
        run.problem.requires_kwargs = True
        # a run that continues in another folder takes its settings with
        # it, so that the next --resume from that folder finds them. The
        # copy names the new folder in optimiser.generations_dir, as the
        # settings of a new run do, so that a run made later from it does
        # not write to the old folder
        if stored is not None and (os.path.abspath(args.generations_dir)
                                   != os.path.dirname(stored)):
            config.load(store_settings(
                new_run_settings(args.generations_dir),
                args.generations_dir))
    else:
        # a new run would overwrite the generations of an earlier run in
        # the same folder
        check_new_run_folder(args.generations_dir)
        # the settings of the run are stored before the first generation,
        # and loaded again from the stored file, so that the worker
        # processes read that file and not config.yaml (which can change
        # while the run goes on)
        config.load(store_settings(new_run_settings(args.generations_dir),
                                   args.generations_dir))
        run = new_run()

    # one JSON line for each evaluated design (see evaluation.record),
    # with the session of this call, and one JSON line for each generation
    # (see HypervolumeTermination), with the same session
    previousLog = set_evaluations_log(
        os.path.join(args.generations_dir, "evaluations.jsonl"),
        new_session())
    previousProgress = set_progress_log(
        os.path.join(args.generations_dir, PROGRESS_FILE))
    try:
        if args.resume:
            # the run continues with the termination of the settings, not
            # with the one saved in the file (see replace_termination)
            replace_termination(run)
        if not run.has_next():
            # a run that has already stopped: no pool and no simulation
            print("The run has stopped: %s" %
                  getattr(run.termination, "reason", None))
            return run
        # creates the pool now, so that its size comes from --cpus
        get_pool(args.cpus)
        run_optimisation(run, args.generations_dir)
    finally:
        close_pool()
        set_evaluations_log(*previousLog)
        set_progress_log(previousProgress)
    return run


if __name__ == '__main__':
    # runs main() of this file imported as the module "main", and not of
    # "__main__". The saved generation files then refer to
    # main.iterationProblem, which dataPrep.py (and pickle) can import
    import main as _main
    _main.main()
