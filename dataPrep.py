# after the end of the analysis, run this script to clean the raw data
# and save the useful data to "results/results.csv"
#
#   python dataPrep.py [--config FILE] [--generations-dir DIR] [--first N] [--last N]
#                      [--output FILE]
#
# The script works in three steps:
#   1. load_generations() reads the saved optimiser state of each generation
#      and puts every constellation design into one table
#   2. build_results() keeps only the designs within the limits in config.yaml,
#      removes duplicates, normalises the objectives ONCE over all the kept
#      designs, and then calculates the decomposition value of each design
#   3. main() writes the table to a csv file
#
# The constraints section (constraints.max_gdop, max_hdop and
# max_satellites) used in step 2 comes from the settings stored with the
# run (settings.yaml in the generations folder, written by main.py), so
# that these are the limits that the optimiser used. --config FILE, or a
# folder without settings.yaml, gives the limits of that settings file
# instead. The whole results section (results.max_dv_per_year,
# results.weights and results.theta) always comes from the current
# settings file (config.yaml or --config FILE): these are choices of the
# post-processing, not of the run, so a change to them in config.yaml
# takes effect.
# A run whose settings.yaml has a schema_version before 3 has the delta v
# in km/s for the run, not in km/s per year. main() stops for it with
# config.OldDeltaVError, also with --config. A run of version 3 has the
# delta v in km/s per year, but without the common node turn and the phase
# drift of version 4 (dv.py). read_settings() refuses it as another
# version; with --config only the unit is checked, so it is read.
#
# This script does not import main.py at import time. When numpy unpickles
# a generation file, pickle imports main.py (for the iterationProblem class)
# and pymoo by itself. main.py does not start a JVM when it is imported.
# The generation files must be written by main.py with pymoo 0.6. Files
# written with pymoo 0.4 (for example the files in generationsOld/) refer
# to pymoo modules that pymoo 0.6 does not have, so they cannot be loaded:
# load_run() raises Pymoo04FileError for them. Make them again with
# main.py. (The results in generationsOld/ are not valid anyway, see the
# README.)

import argparse
import glob
import os
import re
import types

import numpy as np
import pandas as pd

import config
from config import settings

try:
    from tqdm import tqdm
except ImportError:  # tqdm only draws a progress bar, so it is optional
    def tqdm(iterable, **kwargs):
        return iterable

# names of the design variables and of the objectives, in the order that
# main.py gives them to pymoo
X_COLUMNS = ['a', 'e', 'i', 'aop', 's', 'p', 'f']
# dV is the mean station-keeping delta v rate in km/s per year
F_COLUMNS = ['GDoP', 'HDoP', 'dV', 'T']

# The weights of the objectives, the penalty factor (theta) of the PBI
# decomposition, the first generation to load, the delta v limit and the
# default output file are in the results section of the settings file
# (config.yaml)

# name of each saved generation file, as written by main.py
GENERATION_FILE = re.compile(r"^evolution_(\d+)\.npy$")


def find_generation_files(generations_dir):
    """Returns a dict {generation number: file path} of the saved generations."""
    files = {}
    for path in glob.glob(os.path.join(generations_dir, "evolution_*.npy")):
        match = GENERATION_FILE.match(os.path.basename(path))
        if match:
            files[int(match.group(1))] = path
    return files


class Pymoo04FileError(RuntimeError):
    """A generation file was written by pymoo 0.4 and cannot be loaded."""


def _is_pymoo04_error(error):
    """True if error shows that a pickle refers to a pymoo 0.4 name.

    pymoo 0.4 kept its classes in modules (pymoo.model.*,
    pymoo.algorithms.ctaea, pymoo.util.termination.*, ...) that pymoo 0.6
    does not have. A missing submodule of pymoo means that pymoo itself was
    found, so the file needs a pymoo version that is not installed. If
    pymoo itself is missing, the name is "pymoo" and the error is not
    changed. A class that moved out of a module that still exists gives an
    AttributeError that names that pymoo module.
    """
    if isinstance(error, ModuleNotFoundError):
        return bool(error.name) and error.name.startswith("pymoo.")
    if isinstance(error, AttributeError):
        # Python 3.10 and later give the module in error.obj
        module = getattr(error, "obj", None)
        if isinstance(module, types.ModuleType):
            return module.__name__.split(".")[0] == "pymoo"
        return re.search(r"module 'pymoo[.']", str(error)) is not None
    return False


def load_run(path):
    """Loads the pymoo algorithm object saved in one generation file.

    Raises Pymoo04FileError if the file was written by pymoo 0.4.
    """
    try:
        run, = np.load(path, allow_pickle=True).flatten()
    except (ModuleNotFoundError, AttributeError) as error:
        if not _is_pymoo04_error(error):
            raise
        raise Pymoo04FileError(
            "%s was written by pymoo 0.4 and cannot be loaded with pymoo "
            "0.6 (%s). Make the generation files again with main.py." %
            (path, error)) from error
    return run


def load_generations(generations_dir, first=None, last=None):
    """Loads generations first to last (both included) into one DataFrame.

    first defaults to results.first_generation of the settings file.

    Each row is one constellation design: the design variables (X_COLUMNS)
    followed by the objectives (F_COLUMNS). If last is None, every saved
    generation from first onwards is loaded. Generation numbers that have no
    file are skipped.
    """
    if first is None:
        first = settings.results.first_generation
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
    """Returns pymoo's PBI decomposition with the utopian point at the origin.

    Decomposition.do() of pymoo 0.6 (pymoo/core/decomposition.py) sets the
    ideal point to zeros when it is not given, as pymoo 0.4 did, and the
    utopian point to the ideal point minus eps. With eps=0 the utopian
    point is the origin, so the Decomp values have the same definition as
    with pymoo 0.4.
    """
    # pymoo is imported here, so that importing this module does not need it
    from pymoo.decomposition.pbi import PBI
    return PBI(theta=theta, eps=0.0)


def design_limits(source_settings, results_settings=None):
    """Returns the limits of filter_designs() from Settings objects.

    The keys are the keyword arguments of filter_designs(). The GDoP, HDoP
    and satellite limits come from the constraints section of
    source_settings (the settings of the run, see limit_settings()). The
    dV limit is results.max_dv_per_year of results_settings (default:
    source_settings), which is deliberately tighter than the optimiser
    constraint constraints.max_dv_per_year; main() passes the current
    settings, so that the whole results section comes from one file.
    """
    if results_settings is None:
        results_settings = source_settings
    return {
        "max_gdop": source_settings.constraints.max_gdop,
        "max_hdop": source_settings.constraints.max_hdop,
        "max_dv_per_year": results_settings.results.max_dv_per_year,
        "max_satellites": source_settings.constraints.max_satellites,
        "max_apoapsis": source_settings.constraints.max_apoapsis,
    }


# default of max_satellites in filter_designs(): read the limit from the
# settings file. None itself means "no limit"
FROM_SETTINGS = object()


def filter_designs(df, max_gdop=None, max_hdop=None,
                   max_dv_per_year=None, max_satellites=FROM_SETTINGS,
                   max_apoapsis=FROM_SETTINGS):
    """Keeps only the designs within the given limits.

    The limits include both ends. Designs whose simulation failed (penalty
    values or NaN) are removed here. The callers get the limits from
    design_limits(); each limit that is None is read from the settings file
    here, for old callers only. For max_satellites and max_apoapsis
    (a (1 + e) in km), None means no limit, and only the default
    FROM_SETTINGS reads the settings file.
    """
    if max_gdop is None:
        max_gdop = settings.constraints.max_gdop
    if max_hdop is None:
        max_hdop = settings.constraints.max_hdop
    if max_dv_per_year is None:
        max_dv_per_year = settings.results.max_dv_per_year
    if max_satellites is FROM_SETTINGS:
        max_satellites = settings.constraints.max_satellites
    keep = (df['GDoP'].between(0, max_gdop)
            & df['HDoP'].between(0, max_hdop)
            & df['dV'].between(0, max_dv_per_year))
    # max_satellites None: no limit on the number of satellites
    if max_satellites is not None:
        keep &= df['T'].between(0, max_satellites)
    if max_apoapsis is FROM_SETTINGS:
        max_apoapsis = settings.constraints.max_apoapsis
    if max_apoapsis is not None:
        keep &= (df['a'] * (1.0 + df['e'])) <= max_apoapsis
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


def build_results(df, weights=None, theta=None, limits=None):
    """Filters the designs, removes duplicates and adds the 'Decomp' column.

    weights and theta default to results.weights and results.theta of the
    settings file, and limits (the keyword arguments of filter_designs(),
    see design_limits()) to the limits of the settings file. main() passes
    all three.

    The objectives are normalised ONCE over all the designs that are kept,
    from every generation together. Before, each generation was normalised
    by its own maximum (which also included the failed designs), so the
    Decomp values of different generations could not be compared.

    A lower Decomp value is better. Note: with theta > 0 the PBI value is
    not guaranteed to follow Pareto dominance, because it also penalises
    the distance away from the weight vector.
    """
    if weights is None:
        weights = settings.results.weights
    if theta is None:
        theta = settings.results.theta
    # keeps only the constellation designs within the desired ranges
    results = filter_designs(df, **(limits or {}))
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


def limit_settings(generations_dir, config_option=None):
    """Returns the Settings object that gives the constraint limits of
    build_results() (see design_limits()).

    These are the settings stored with the run (settings.yaml in
    generations_dir, see main.store_settings), if the folder has them and
    config_option (the --config option) is None. Else they are the
    current settings.
    """
    path = os.path.join(generations_dir, config.RUN_SETTINGS_FILE)
    if config_option is None and os.path.exists(path):
        print("Constraint limits from the settings stored with the run: %s"
              % path)
        return config.read_settings(path)
    return settings


def main(argv=None):
    # --config FILE is read first, so that the defaults of the other options
    # come from that settings file
    first = argparse.ArgumentParser(add_help=False)
    first.add_argument("--config", metavar="FILE", default=None)
    known, _ = first.parse_known_args(argv)
    if known.config:
        config.load(known.config)

    parser = argparse.ArgumentParser(
        description="Collects the saved generations into one results table.")
    parser.add_argument(
        "--config", metavar="FILE", default=None,
        help="settings file (default: %s, or the file in the environment "
        "variable %s)" % (os.path.basename(config.DEFAULT_CONFIG_FILE),
                          config.CONFIG_ENV))
    parser.add_argument(
        "--generations-dir", default=settings.optimiser.generations_dir,
        help="folder with the evolution_N.npy files (default: %(default)s)")
    parser.add_argument(
        "--first", type=int, default=settings.results.first_generation,
        help="first generation to load (default: %(default)s)")
    parser.add_argument(
        "--last", type=int, default=None,
        help="last generation to load (default: the last saved generation)")
    parser.add_argument(
        "--output", default=settings.results.output,
        help="csv file to write (default: %(default)s)")
    args = parser.parse_args(argv)

    # a run stored with an older schema has the delta v in km/s for the
    # run, not in km/s per year, so the limits of this program do not apply
    # to it. This stops it before anything is loaded, also with --config
    # (which does not read the stored file otherwise)
    stored = os.path.join(args.generations_dir, config.RUN_SETTINGS_FILE)
    if os.path.exists(stored):
        config.check_run_dv_unit(stored)

    designs = load_generations(args.generations_dir, args.first, args.last)
    # the settings are read once here and passed down. The constraint
    # limits come from the settings stored with the run, unless --config
    # gives a file; the results section (max_dv_per_year, weights, theta)
    # comes from the current settings file
    results = build_results(designs, settings.results.weights,
                            settings.results.theta,
                            design_limits(limit_settings(
                                args.generations_dir, known.config),
                                settings))

    # saves the results table to a csv file
    out_dir = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(out_dir, exist_ok=True)
    results.to_csv(args.output, index=False)
    print("Loaded %d designs, kept %d unique designs within the limits, "
          "saved to %s" % (len(designs), len(results), args.output))
    return results


if __name__ == '__main__':
    main()
