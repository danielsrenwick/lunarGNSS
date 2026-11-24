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
# simulates. One pool is used for the whole run.
#
# Importing this module does NOT start the JVM, so other scripts (and
# pickle, when it loads a saved generation) can import it safely.
#
# The saved generation files refer to the classes iterationProblem and
# IntegerRepair and to the function compare_parents, and pymoo calls
# poolHandler, so none of these names may change.
#
# Generation files written by the old pymoo 0.4 version (for example the
# files in generationsOld/) cannot be loaded with pymoo 0.6: load_run()
# raises dataPrep.Pymoo04FileError for them.
import argparse
import atexit
import copy
import datetime
import glob
import multiprocessing
import os
import sys
import traceback
from multiprocessing import get_context

import numpy as np

import config
from config import settings
import analysis
import evaluation
import simulation
import orekit_setup

# raised by iterationProblem._evaluate when a design gave a Python error
# (see evaluation.EvaluationBugError)
EvaluationBugError = evaluation.EvaluationBugError

from pymoo.core.problem import Problem
from pymoo.core.repair import Repair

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


# sets the file for the evaluation records (None: no records) and the
# session written in each record, and returns the previous (path, session)
def set_evaluations_log(path, session=None):
    global _evaluationsLog, _evaluationsSession
    previous = (_evaluationsLog, _evaluationsSession)
    _evaluationsLog, _evaluationsSession = path, session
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
        _pool = _pool_context().Pool(
            int(cpus),
            initializer=orekit_setup.init_orekit,
            maxtasksperchild=settings.parallel.max_tasks_per_child)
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
    # iteration
    simulated = list(
        tqdm(pool.imap(analyses, ordered, chunksize=1), total=len(ordered)))
    results = [None] * len(simulated)
    for position, k in enumerate(order):
        results[k] = simulated[position]
    return results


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


# sets the tolerance at which the algorithm will terminate
# (optimiser.termination of the settings file: tol 1e-3, n_skip 4,
# period 30). The tolerance of 1e-3 makes it continue more or less
# indefinitely
#
# pymoo 0.4 used MultiObjectiveSpaceToleranceTermination(tol=1e-3,
# n_last=30, nth_gen=5): in each generation it calculated the change of the
# optimum from the previous generation (ideal point, nadir point and IGD,
# normalised), and in each 5th generation it stopped if the last 30 changes
# were all 1e-3 or less.
#
# pymoo 0.6 (pymoo/termination/ftol.py, delta.py and robust.py):
#   - MultiObjectiveSpaceTermination(tol=1e-3) calculates the same change
#     from the previous generation. n_skip=4 calculates it only in each 5th
#     generation and repeats the last result in the generations between.
#     When the change is 1e-3 or less, the result is 1.0 and the check is
#     then done in each generation, against the same earlier optimum, until
#     a change is more than 1e-3
#   - RobustTermination(period=30) stops when the last 30 results are all
#     1.0
# So, as before, the run cannot stop before about 30 generations and it
# stops after 30 generations in sequence with a change of 1e-3 or less. The
# differences are: each generation of the sequence is compared with the
# optimum from before the sequence (not with the previous generation), so
# a slow drift of less than 1e-3 in each generation does not stop the run;
# the stop can occur in any generation (not only in each 5th); and only
# the feasible designs of the optimum are used (with no feasible design the
# change is infinite). tests/test_main.py checks this with the real pymoo
def build_termination():
    from pymoo.termination.ftol import MultiObjectiveSpaceTermination
    from pymoo.termination.robust import RobustTermination
    term = settings.optimiser.termination
    return RobustTermination(
        MultiObjectiveSpaceTermination(tol=term.tol, n_skip=term.n_skip),
        period=term.period)


# creates a fresh optimisation with the given variables, objectives, and
# constraints
def new_run():
    problem = iterationProblem()
    run = copy.deepcopy(build_algorithm())
    run.setup(problem, termination=build_termination(), seed=1)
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
def run_optimisation(run, generationsDir):
    while run.has_next():
        run.next()
        save_generation(run, generationsDir)
        print("\n\n", completed_generations(run))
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
    # with the session of this call
    previousLog = set_evaluations_log(
        os.path.join(args.generations_dir, "evaluations.jsonl"),
        new_session())
    # creates the pool now, so that its size comes from --cpus
    get_pool(args.cpus)
    try:
        run_optimisation(run, args.generations_dir)
    finally:
        close_pool()
        set_evaluations_log(*previousLog)
    return run


if __name__ == '__main__':
    # runs main() of this file imported as the module "main", and not of
    # "__main__". The saved generation files then refer to
    # main.iterationProblem, which dataPrep.py (and pickle) can import
    import main as _main
    _main.main()
