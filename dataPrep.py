# after the end of the analysis, run this script to clean the raw data
# and save the useful data to "results/results.csv"
#
#   python dataPrep.py [--generations-dir DIR] [--first N] [--last N]
#                      [--output FILE]
#
# The script works in three steps:
#   1. load_generations() reads the saved optimiser state of each generation
#      and puts every constellation design into one table
#   2. build_results() keeps only the designs within the limits in config.py,
#      removes duplicates, normalises the objectives ONCE over all the kept
#      designs, and then calculates the decomposition value of each design
#   3. main() writes the table to a csv file
#
# This script does not import main.py at import time. When numpy unpickles
# a generation file, pickle imports main.py (for the iterationProblem class)
# and pymoo by itself. main.py does not start a JVM when it is imported.
# Generation files made by older versions of main.py (for example the files
# in generationsOld/) refer to __main__.iterationProblem instead. For those
# files, load_run() puts main.iterationProblem into __main__ and tries again
# (see _alias_old_problem_class). Remember that the results in those old
# files are not valid (see the README).

import argparse
import glob
import os
import re

import numpy as np
import pandas as pd

import config

try:
    from tqdm import tqdm
except ImportError:  # tqdm only draws a progress bar, so it is optional
    def tqdm(iterable, **kwargs):
        return iterable

# names of the design variables and of the objectives, in the order that
# main.py gives them to pymoo
X_COLUMNS = ['a', 'e', 'i', 'aop', 's', 'p', 'f']
F_COLUMNS = ['GDoP', 'HDoP', 'dV', 'T']

# Sets the weights for the relative impact of each objective
# (GDoP, HDoP, dV, T). This is largely up to intuition, and I have assumed
# that the delta v cost is the least important in deciding the
# constellation performance
WEIGHTS = np.array([0.3, 0.3, 0.1, 0.3])
# penalty factor of the PBI decomposition for the distance away from the
# weight vector
THETA = 0.5

# ignore the first five generations, as the population is still mostly
# random at that point
FIRST_GENERATION = 6

# name of each saved generation file, as written by main.py
GENERATION_FILE = re.compile(r"^evolution_(\d+)\.npy$")

DEFAULT_OUTPUT = os.path.join(config.REPO_DIR, "results", "results.csv")


def find_generation_files(generations_dir):
    """Returns a dict {generation number: file path} of the saved generations."""
    files = {}
    for path in glob.glob(os.path.join(generations_dir, "evolution_*.npy")):
        match = GENERATION_FILE.match(os.path.basename(path))
        if match:
            files[int(match.group(1))] = path
    return files


def _alias_old_problem_class():
    """Makes __main__.iterationProblem refer to main.iterationProblem.

    The old main.py ran the optimisation with the problem class defined in
    the script itself, so its generation files refer to the class as
    __main__.iterationProblem. The old dataPrep.py found it because it ran
    "from main import iterationProblem" as a script. Returns True if the
    name was added, and False if __main__ already had it.
    """
    import __main__
    if hasattr(__main__, "iterationProblem"):
        return False
    # imported here, and only when an old file needs it: main.py needs
    # pymoo, which unpickling a generation file needs anyway
    from main import iterationProblem
    __main__.iterationProblem = iterationProblem
    return True


def load_run(path):
    """Loads the pymoo algorithm object saved in one generation file."""
    try:
        run, = np.load(path, allow_pickle=True).flatten()
    except AttributeError as error:
        # an old file that refers to __main__.iterationProblem
        if "iterationProblem" not in str(error):
            raise
        try:
            added = _alias_old_problem_class()
        except ImportError as import_error:
            raise RuntimeError(
                "%s refers to __main__.iterationProblem (a file from an older "
                "main.py), and main.py could not be imported to load it: %s" %
                (path, import_error))
        if not added:
            raise
        run, = np.load(path, allow_pickle=True).flatten()
    return run


def load_generations(generations_dir, first=FIRST_GENERATION, last=None):
    """Loads generations first to last (both included) into one DataFrame.

    Each row is one constellation design: the design variables (X_COLUMNS)
    followed by the objectives (F_COLUMNS). If last is None, every saved
    generation from first onwards is loaded. Generation numbers that have no
    file are skipped.
    """
    files = find_generation_files(generations_dir)
    if last is None:
        last = max(files) if files else first
    # sort numerically, so that generation 10 comes after generation 9
    gens = [n for n in sorted(files) if first <= n <= last]
    if not gens:
        raise FileNotFoundError(
            "no generation files evolution_N.npy with %d <= N <= %d in %s" %
            (first, last, generations_dir))

    missing = (last - first + 1) - len(gens)
    if missing > 0:
        print("Note: %d generation(s) between %d and %d have no file" %
              (missing, first, last))

    # each generation is put in its own DataFrame, and the list is joined
    # with a single pd.concat at the end (DataFrame.append in a loop was
    # slow, and was removed in pandas 2.0)
    frames = []
    for n in tqdm(gens, desc="Loading generations"):
        # loads the appropriate generation
        run = load_run(files[n])
        ress = run.result()
        # pymoo gives None when no feasible design was found
        if ress.X is None or ress.F is None:
            continue
        X = np.atleast_2d(np.asarray(ress.X, dtype=float))
        F = np.atleast_2d(np.asarray(ress.F, dtype=float))
        frames.append(
            pd.DataFrame(np.hstack([X, F]), columns=X_COLUMNS + F_COLUMNS))

    if not frames:
        return pd.DataFrame(columns=X_COLUMNS + F_COLUMNS, dtype=float)
    return pd.concat(frames, ignore_index=True)


def pbi_decomposition(theta):
    """Returns pymoo's PBI decomposition with the utopian point at the origin."""
    # pymoo is imported here, so that importing this module does not need it
    from pymoo.factory import get_decomposition
    return get_decomposition("pbi", theta=theta, eps=0)


def filter_designs(df):
    """Keeps only the designs within the limits set in config.py.

    The limits include both ends. Designs whose simulation failed (penalty
    values or NaN) are removed here. The dV limit (config.MAX_DV_REPORT) is
    deliberately tighter than the optimiser constraint
    (config.MAX_DV_OPTIMISER).
    """
    keep = (df['GDoP'].between(0, config.MAX_GDOP)
            & df['HDoP'].between(0, config.MAX_HDOP)
            & df['dV'].between(0, config.MAX_DV_REPORT)
            & df['T'].between(0, config.MAX_SATELLITES))
    return df[keep]


def normalise(F):
    """Divides each objective (column) by its maximum over all the rows.

    This is so that the decomposition can consider each objective without
    being altered by the differences in magnitude. A column whose maximum
    is zero is left as it is.
    """
    F = np.asarray(F, dtype=float)
    scale = F.max(axis=0)
    scale = np.where(scale > 0, scale, 1.0)
    return F / scale


def build_results(df, weights=WEIGHTS, theta=THETA):
    """Filters the designs, removes duplicates and adds the 'Decomp' column.

    The objectives are normalised ONCE over all the designs that are kept,
    from every generation together. Before, each generation was normalised
    by its own maximum (which also included the failed designs), so the
    Decomp values of different generations could not be compared.

    A lower Decomp value is better. Note: with theta > 0 the PBI value is
    not guaranteed to follow Pareto dominance, because it also penalises
    the distance away from the weight vector.
    """
    # keeps only the constellation designs within the desired ranges
    results = filter_designs(df)
    # removes any duplicates from the data (the same design is often kept
    # by the optimiser for many generations)
    results = results.drop_duplicates(subset=X_COLUMNS + F_COLUMNS)
    results = results[X_COLUMNS + F_COLUMNS].reset_index(drop=True)

    # calculates a decomposition value for each constellation design to
    # determine the relative performance of each according to the given
    # weights above
    if len(results) > 0:
        F_norm = normalise(results[F_COLUMNS].to_numpy())
        decomp = pbi_decomposition(theta)
        results['Decomp'] = np.ravel(decomp.do(F_norm, np.asarray(weights)))
    else:
        results['Decomp'] = pd.Series(dtype=float)
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Collects the saved generations into one results table.")
    parser.add_argument(
        "--generations-dir", default=config.GENERATIONS_DIR,
        help="folder with the evolution_N.npy files (default: %(default)s)")
    parser.add_argument(
        "--first", type=int, default=FIRST_GENERATION,
        help="first generation to load (default: %(default)s)")
    parser.add_argument(
        "--last", type=int, default=None,
        help="last generation to load (default: the last saved generation)")
    parser.add_argument(
        "--output", default=DEFAULT_OUTPUT,
        help="csv file to write (default: %(default)s)")
    args = parser.parse_args(argv)

    designs = load_generations(args.generations_dir, args.first, args.last)
    results = build_results(designs)

    # saves the results table to a csv file
    out_dir = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(out_dir, exist_ok=True)
    results.to_csv(args.output, index=False)
    print("Loaded %d designs, kept %d unique designs within the limits, "
          "saved to %s" % (len(designs), len(results), args.output))
    return results


if __name__ == '__main__':
    main()
