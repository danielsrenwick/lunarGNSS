# Runs the CTAEA optimisation of the lunar GNSS constellation with pymoo.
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
# The saved generation files refer to the class iterationProblem and pymoo
# calls poolHandler, so neither name may change.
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

from pymoo.model.problem import Problem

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


# define a class to handle the optimisation within Pymoo
class iterationProblem(Problem):
    def __init__(self):
        # defines the bounds for each of the variables under consideration
        # a (km), e, i (deg), aop (deg), s, p, f_fraction
        lowerBounds = np.array([5000.0, 0.0, 0.0, 0.0, 3, 3, 0])
        upperBounds = np.array([50000.0, 0.5, 90.0, 360.0, 10, 10, 1])

        super().__init__(
            n_var=7,  # a, e, i, aop, s, p, f
            n_obj=4,  # gdop, hdop, deltav, t
            n_constr=4,
            xl=lowerBounds,
            xu=upperBounds)

    def _evaluate(self, x, out, *args, **kwargs):
        x = np.asarray(x, dtype=float)
        # initialises the simulation for the current set of configurations
        results = np.asarray(poolHandler(x), dtype=float).reshape(-1, 4)
        # split data from results into seperate variables
        gdop = results[:, 0]  # gdop
        hdop = results[:, 1]  # hdop
        deltav = results[:, 2]  # delta v (km/s)
        t = results[:, 3]  # number of satellites in the constellation
        # define constraints for the results of each variable (all limits
        # are in config.py). A design with a positive value violates the
        # constraint and is discarded by CTAEA
        # s and p are rounded as in constellation.py
        nSats = np.round(x[:, 4]) * np.round(x[:, 5])
        g1 = nSats - settings.MAX_SATELLITES  # t <= MAX_SATELLITES
        g2 = gdop - settings.MAX_GDOP  # gdop <= MAX_GDOP
        g3 = hdop - settings.MAX_HDOP  # hdop <= MAX_HDOP
        g4 = deltav - settings.MAX_DV_OPTIMISER  # dv <= MAX_DV_OPTIMISER
        # returns the results of the current iteration back to CTAEA
        out["F"] = np.column_stack([gdop, hdop, deltav, t])
        out["G"] = np.column_stack([g1, g2, g3, g4])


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


# function to handle the multiprocessing of the simulation by using a pool
def poolHandler(configs):
    pool = get_pool()
    # maps the current list of configurations onto the multiprocessing pool
    # tqdm is used to display the current progress through the current
    # iteration
    results = list(
        tqdm(pool.imap(analyses, configs, chunksize=1), total=len(configs)))
    return results


# creates the CTAEA algorithm with the same settings as the original runs
def build_algorithm():
    from pymoo.algorithms.ctaea import CTAEA
    from pymoo.factory import (
        get_reference_directions,
        get_sampling,
        get_mutation,
        get_crossover, )
    from pymoo.operators.mixed_variable_operator import (
        MixedVariableCrossover,
        MixedVariableMutation,
        MixedVariableSampling, )

    # defines the number of constellations to be generated for each
    # iteration
    iterationSize = 200
    # defines the directions within the objective space through which
    # the CTAEA algorithm will search
    ref_dirs = get_reference_directions("energy", 4, iterationSize)
    # defines the type used for each of the seven input variables
    mask = ["real", "real", "real", "real", "int", "int", "real"]
    # defines the random sampling used for the selection of configurations
    sampling = MixedVariableSampling(mask, {
        "real": get_sampling("real_random"),
        "int": get_sampling("int_random")
    })
    # defines the crossover model used
    crossover = MixedVariableCrossover(
        mask, {
            "real": get_crossover("real_sbx", prob=0.75, eta=5.0),
            "int": get_crossover("int_sbx", prob=0.75, eta=5.0)
        })
    # defines the mutation model used
    mutation = MixedVariableMutation(
        mask, {
            "real": get_mutation("real_pm", eta=10.0),
            "int": get_mutation("int_pm", eta=10.0)
        })
    # creates a object containing the CTAEA algorithm with the
    # given directions, sampling, crossover, and mutation defined
    # above
    return CTAEA(
        ref_dirs=ref_dirs,
        sampling=sampling,
        crossover=crossover,
        mutation=mutation,
        eliminate_duplicates=True)


# sets the tolerance at which the algorithm will terminate
# the current value of 1e-3 makes it continue more or less indefinitely
def build_termination():
    from pymoo.util.termination.f_tol import (
        MultiObjectiveSpaceToleranceTermination, )
    return MultiObjectiveSpaceToleranceTermination(
        tol=1e-3, n_last=30, nth_gen=5)


# creates a fresh optimisation with the given variables, objectives, and
# constraints
def new_run():
    problem = iterationProblem()
    run = copy.deepcopy(build_algorithm())
    run.setup(problem, termination=build_termination(), seed=1)
    return run


# loads a saved generation to continue from it
# Generation files written before this version was run as a script refer
# to "__main__.iterationProblem". Their problem is switched to the class of
# this module, so that it uses the pool of this module
def load_run(path):
    run, = np.load(path, allow_pickle=True).flatten()
    problem = getattr(run, "problem", None)
    if (problem is not None
            and type(problem).__name__ == "iterationProblem"
            and not isinstance(problem, iterationProblem)):
        problem.__class__ = iterationProblem
    return run


# saves the state of the optimiser after a generation, as
# <generationsDir>/evolution_<n>.npy
# this allows one to restart from any generation, or load each generation
# for analysis at the end (see dataPrep.py)
def save_generation(run, generationsDir):
    path = os.path.join(generationsDir, "evolution_%d.npy" % run.n_gen)
    np.save(path, run)
    return path


# runs the optimisation process until the termination is met
# when you want to finish the current simulation simply press Ctrl+C (or
# close the cmd prompt running the script) and continue later with --resume
def run_optimisation(run, generationsDir):
    while run.has_next():
        run.next()
        save_generation(run, generationsDir)
        print("\n\n", run.n_gen)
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
