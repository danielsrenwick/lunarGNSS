# Runs the CTAEA optimisation of the lunar GNSS constellation with pymoo 0.6.
#
# Usage (from the repository folder):
#   python main.py [--resume FILE] [--generations-dir DIR] [--cpus N]
#
# Each design is simulated by analysis.constellationAnalysis() in a pool of
# worker processes. Each worker starts its own JVM ONCE, in the pool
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
import multiprocessing
import os
import sys
import traceback
from multiprocessing import get_context

import numpy as np

import config as settings
import analysis
import orekit_setup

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


# indices of the integer design variables s and p, and their allowed values
INTEGER_VARIABLES = [4, 5]
INTEGER_LOWER = np.array([3.0, 3.0])
INTEGER_UPPER = np.array([10.0, 10.0])
# the float operators see the integer variables in bounds that are 0.5
# wider at each end, as pymoo 0.4 did, so that after rounding (see
# IntegerRepair) every whole number from 3 to 10 is equally likely. With the
# exact bounds [3, 10], the end values 3 and 10 would only get half the
# chance of the other values
INTEGER_MARGIN = 0.5


# define a class to handle the optimisation within Pymoo
class iterationProblem(Problem):
    def __init__(self):
        # defines the bounds for each of the variables under consideration
        # a (km), e, i (deg), aop (deg), s, p, f_fraction
        lowerBounds = np.array([5000.0, 0.0, 0.0, 0.0, 3, 3, 0])
        upperBounds = np.array([50000.0, 0.5, 90.0, 360.0, 10, 10, 1])
        # the integer variables get the wider bounds (see INTEGER_MARGIN);
        # IntegerRepair brings each value back to a whole number in [3, 10]
        lowerBounds[INTEGER_VARIABLES] = INTEGER_LOWER - INTEGER_MARGIN
        upperBounds[INTEGER_VARIABLES] = INTEGER_UPPER + INTEGER_MARGIN

        super().__init__(
            n_var=7,  # a, e, i, aop, s, p, f
            n_obj=4,  # gdop, hdop, deltav, t
            n_ieq_constr=4,  # g1 to g4
            xl=lowerBounds,
            xu=upperBounds)

    def _evaluate(self, x, out, *args, **kwargs):
        x = np.asarray(x, dtype=float)
        # s and p are rounded as in constellation.py
        nSats = np.round(x[:, 4]) * np.round(x[:, 5])

        # a design with more than config.MAX_SATELLITES satellites violates
        # constraint g1 whatever its simulation gives, so it is not
        # simulated. These designs took a quarter of the time of a
        # generation, and they are the slowest designs to simulate. Each
        # gets the penalty for GDoP, HDoP and delta v, and its true number
        # of satellites (see skipped_result)
        simulate = nSats <= settings.MAX_SATELLITES
        results = np.array([skipped_result(t) for t in nSats],
                           dtype=float).reshape(-1, 4)
        if np.any(simulate):
            # initialises the simulation for the designs to simulate
            simulated = np.asarray(poolHandler(x[simulate]), dtype=float)
            results[simulate] = simulated.reshape(-1, 4)

        # split data from results into seperate variables
        gdop = results[:, 0]  # gdop
        hdop = results[:, 1]  # hdop
        deltav = results[:, 2]  # delta v (km/s)
        t = results[:, 3]  # number of satellites in the constellation
        # define constraints for the results of each variable (all limits
        # are in config.py). A design with a positive value violates the
        # constraint and is discarded by CTAEA
        g1 = nSats - settings.MAX_SATELLITES  # t <= MAX_SATELLITES
        g2 = gdop - settings.MAX_GDOP  # gdop <= MAX_GDOP
        g3 = hdop - settings.MAX_HDOP  # hdop <= MAX_HDOP
        g4 = deltav - settings.MAX_DV_OPTIMISER  # dv <= MAX_DV_OPTIMISER
        # the simulation of a skipped design did not calculate its GDoP,
        # HDoP and delta v, so those constraints are 0 (not violated) and
        # only g1 counts. Its constraint violation is then the number of
        # extra satellites, which is close to what a simulated design with
        # too many satellites usually got: such designs have many
        # satellites, so their DOP and delta v are usually within the limits
        for g in (g2, g3, g4):
            g[~simulate] = 0.0
        # returns the results of the current iteration back to CTAEA
        out["F"] = np.column_stack([gdop, hdop, deltav, t])
        out["G"] = np.column_stack([g1, g2, g3, g4])


# the result of a design that is not simulated because it has more than
# config.MAX_SATELLITES satellites: the penalty for GDoP, HDoP and delta v,
# and its true number of satellites t
def skipped_result(t):
    return [float(settings.PENALTY)] * 3 + [float(t)]


# setup up and runs the simulation for the given constellation configuration
# The time between DOP samples and the number of surface points are set in
# config.py (STEP_SIZE and POINTS)
def analyses(config):
    try:
        # performs the simulation for the given constellation design
        return analysis.constellationAnalysis(config, settings.STEP_SIZE,
                                              settings.POINTS)
    except Exception:
        # an unexpected error in one design must not stop a run of many
        # days: the error is printed and the design gets the penalty
        print("\nsimulation failed for design %s:" % (list(config), ),
              file=sys.stderr)
        traceback.print_exc()
        return analysis.penalty_result()


# returns the multiprocessing context for the worker pool. 'forkserver'
# starts each worker from a small clean process, which keeps the memory of
# each worker low; it does not exist on Windows, where 'spawn' is used
def _pool_context():
    if "forkserver" in multiprocessing.get_all_start_methods():
        return get_context("forkserver")
    return get_context("spawn")


# returns the pool of worker processes, and creates it on the first call
# cpus is the number of worker processes (default config.CPUS)
# BE CAREFUL WITH RAM USAGE!!! Each worker runs its own JVM, whose heap is
# limited by config.JVM_MAX_HEAP
def get_pool(cpus=None):
    global _pool, _closeRegistered
    if _pool is None:
        if cpus is None:
            cpus = settings.CPUS
        # a worker whose initializer fails is replaced by a new worker that
        # fails again, without end. So the data files are checked here,
        # in this process, before any worker starts
        orekit_setup.check_data_files()
        _pool = _pool_context().Pool(
            int(cpus),
            initializer=orekit_setup.init_orekit,
            maxtasksperchild=settings.MAX_TASKS_PER_CHILD)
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
        X[:, INTEGER_VARIABLES] = np.clip(rounded, INTEGER_LOWER,
                                          INTEGER_UPPER)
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
#     0.5 wider at each end (INTEGER_MARGIN), so every value from 3 to 10 is
#     equally likely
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

    # defines the number of constellations to be generated for each
    # iteration
    iterationSize = 200
    # defines the directions within the objective space through which
    # the CTAEA algorithm will search. pymoo 0.6 always calculates the
    # energy directions with the random seed 1 (ReferenceDirectionFactory.do
    # in pymoo/util/reference_direction.py), and the seed given here is
    # ignored, so the directions are the same in each run
    ref_dirs = get_reference_directions("energy", 4, iterationSize, seed=1)
    # defines the random sampling used for the selection of configurations
    sampling = FloatRandomSampling()
    # defines the crossover model used. n_offsprings=2 is the SBX default
    # that the original runs used (the default crossover of CTAEA has 1)
    crossover = SBX(prob=0.9, eta=5.0, n_offsprings=2)
    # defines the mutation model used. prob=1.0 mutates every offspring, as
    # pymoo 0.4 did (the pymoo 0.6 default is 0.9)
    mutation = PM(prob=1.0, eta=10.0)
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
# the current value of 1e-3 makes it continue more or less indefinitely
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
    return RobustTermination(
        MultiObjectiveSpaceTermination(tol=1e-3, n_skip=4), period=30)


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


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Optimise a lunar GNSS Walker constellation with CTAEA.")
    parser.add_argument(
        "--resume",
        metavar="FILE",
        default=None,
        help="continue from a saved generation file, for example "
        "generations/evolution_120.npy")
    parser.add_argument(
        "--generations-dir",
        metavar="DIR",
        default=settings.GENERATIONS_DIR,
        help="folder for the saved generations (made if it does not "
        "exist; default: %(default)s)")
    parser.add_argument(
        "--cpus",
        metavar="N",
        type=_positive_int,
        default=settings.CPUS,
        help="number of worker processes (default: %(default)s)")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    # np.save does not create folders, so the folder for the generation
    # files is made here
    os.makedirs(args.generations_dir, exist_ok=True)

    if args.resume:
        run = load_run(args.resume)
    else:
        run = new_run()

    # creates the pool now, so that its size comes from --cpus
    get_pool(args.cpus)
    try:
        run_optimisation(run, args.generations_dir)
    finally:
        close_pool()
    return run


if __name__ == '__main__':
    # runs main() of this file imported as the module "main", and not of
    # "__main__". The saved generation files then refer to
    # main.iterationProblem, which dataPrep.py (and pickle) can import
    import main as _main
    _main.main()
