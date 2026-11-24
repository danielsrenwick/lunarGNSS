"""Fake of the small part of pymoo 0.4.2.2 that dataPrep.py uses.

The tests must not need a real pymoo, so this module copies the PBI
(penalty-based boundary intersection) decomposition of pymoo 0.4.2.2
line for line. The original code is in these files of the pymoo 0.4.2.2
source distribution:

    pymoo/factory.py                 get_decomposition, get_decomposition_options
    pymoo/model/decomposition.py     Decomposition.do
    pymoo/decomposition/pbi.py       PBI._do
    pymoo/decomposition/util.py      calc_distance_to_weights
    pymoo/util/misc.py               at_least_2d_array, to_1d_array_if_possible

It also holds FakeRun and FakeResult, small picklable stand-ins for a
pymoo algorithm object and the Result that its result() method returns.
They are used to write synthetic generation files for load_generations.
"""
import sys
import types

import numpy as np


# ---------------------------------------------------------------------------
# pymoo/util/misc.py
# ---------------------------------------------------------------------------
def at_least_2d_array(x, extend_as="row"):
    if not isinstance(x, np.ndarray):
        x = np.array([x])

    if x.ndim == 1:
        if extend_as == "row":
            x = x[None, :]
        elif extend_as == "column":
            x = x[:, None]

    return x


def to_1d_array_if_possible(x):
    if not isinstance(x, np.ndarray):
        x = np.array([x])

    if x.ndim == 2:
        if x.shape[0] == 1 or x.shape[1] == 1:
            x = x.flatten()

    return x


# ---------------------------------------------------------------------------
# pymoo/decomposition/util.py (the pure Python version; the Cython version
# in pymoo/cython/decomposition.pyx gives the same values)
# ---------------------------------------------------------------------------
def calc_distance_to_weights(F, weights, utopian_point):
    norm = np.linalg.norm(weights, axis=1)
    F = F - utopian_point

    d1 = (F * weights).sum(axis=1) / norm
    d2 = np.linalg.norm(F - (d1[:, None] * weights / norm[:, None]), axis=1)

    return d1, d2


# ---------------------------------------------------------------------------
# pymoo/model/decomposition.py
# ---------------------------------------------------------------------------
class Decomposition:

    def __init__(self, eps=0.0, _type="auto", **kwargs):
        self.eps = eps
        self._type = _type
        self.ideal_point, self.utopian_point, self.nadir_point = None, None, None

    def do(self, F, weights, _type="auto", ideal_point=None,
           utopian_point=None, nadir_point=None, **kwargs):

        _F, _weights = to_1d_array_if_possible(F), to_1d_array_if_possible(weights)

        if _type == "auto":
            if _F.ndim == 1 and _weights.ndim > 1:
                _type = "one_to_many"
            elif _F.ndim > 1 and _weights.ndim == 1:
                _type = "many_to_one"
            elif _F.ndim == 2 and _weights.ndim == 2 and _F.shape[0] == _weights.shape[0]:
                _type = "one_to_one"
            else:
                _type = "many_to_many"

        # make both at least 2d arrays
        F, weights = at_least_2d_array(F), at_least_2d_array(weights)

        # get the number of points and weights
        n_points, n_weights = F.shape[0], weights.shape[0]

        self.ideal_point = ideal_point
        if self.ideal_point is None:
            self.ideal_point = np.zeros(F.shape[1])

        self.utopian_point = utopian_point
        if self.utopian_point is None:
            self.utopian_point = self.ideal_point - self.eps

        self.nadir_point = nadir_point
        if self.nadir_point is None:
            self.nadir_point = self.utopian_point + np.ones(F.shape[1])

        if _type == "one_to_one":
            D = self._do(F, weights=weights, **kwargs).flatten()

        elif _type == "one_to_many":
            F = np.repeat(F, n_weights, axis=0)
            D = self._do(F, weights=weights, **kwargs).flatten()

        elif _type == "many_to_one":
            weights = np.repeat(weights, n_points, axis=0)
            D = self._do(F, weights=weights, **kwargs).flatten()

        elif _type == "many_to_many":
            F = np.repeat(F, n_weights, axis=0)
            weights = np.tile(weights, (n_points, 1))
            D = self._do(F, weights=weights, **kwargs).reshape(n_points, n_weights)

        else:
            raise Exception("Unknown type for decomposition: %s" % _type)

        return D


# ---------------------------------------------------------------------------
# pymoo/decomposition/pbi.py
# ---------------------------------------------------------------------------
class PBI(Decomposition):

    def __init__(self, theta=5, **kwargs):
        super().__init__(**kwargs)
        self.theta = theta

    def _do(self, F, weights, **kwargs):
        d1, d2 = calc_distance_to_weights(F, weights, self.utopian_point)
        return d1 + self.theta * d2


# ---------------------------------------------------------------------------
# pymoo/factory.py (only the "pbi" entry is needed)
# ---------------------------------------------------------------------------
def get_decomposition(name, *args, **kwargs):
    if name != "pbi":
        raise Exception("fake_pymoo only provides the 'pbi' decomposition")
    return PBI(*args, **kwargs)


def install(monkeypatch):
    """Make "from pymoo.factory import get_decomposition" use this fake.

    monkeypatch is the pytest fixture, so the real sys.modules entries come
    back after the test.
    """
    package = types.ModuleType("pymoo")
    factory = types.ModuleType("pymoo.factory")
    factory.get_decomposition = get_decomposition
    package.factory = factory
    monkeypatch.setitem(sys.modules, "pymoo", package)
    monkeypatch.setitem(sys.modules, "pymoo.factory", factory)
    return factory


# ---------------------------------------------------------------------------
# stand-ins for a saved pymoo run (pymoo/model/algorithm.py, result())
# ---------------------------------------------------------------------------
class FakeResult:
    """Holds the optimum of one generation, as pymoo's Result does."""

    def __init__(self, X, F):
        self.X = X
        self.F = F


class FakeRun:
    """Stands in for the algorithm object that main.py saves each generation."""

    def __init__(self, X, F):
        self.X = X
        self.F = F

    def result(self):
        return FakeResult(self.X, self.F)


# ---------------------------------------------------------------------------
# Fakes of the optimiser classes that main.py uses (pymoo 0.4.2.2 names):
#
#   pymoo/model/problem.py                     Problem
#   pymoo/algorithms/ctaea.py                  CTAEA
#   pymoo/factory.py                           get_reference_directions,
#                                              get_sampling, get_crossover,
#                                              get_mutation
#   pymoo/operators/mixed_variable_operator.py MixedVariableCrossover,
#                                              MixedVariableMutation,
#                                              MixedVariableSampling
#   pymoo/util/termination/f_tol.py            MultiObjectiveSpaceToleranceTermination
#
# They only record their arguments. FakeCTAEA runs a few "generations":
# each one evaluates the problem on synthetic designs drawn between the
# bounds. All classes are at module level so the objects can be pickled.
# Use install_optimiser(monkeypatch) in a pytest test, or
# sys.modules.update(build_optimiser_modules()) in a subprocess.
# ---------------------------------------------------------------------------
class Problem:
    """pymoo.model.problem.Problem: stores the sizes and the bounds."""

    def __init__(self, n_var=-1, n_obj=-1, n_constr=0, xl=None, xu=None,
                 **kwargs):
        self.n_var = n_var
        self.n_obj = n_obj
        self.n_constr = n_constr
        self.xl = None if xl is None else np.asarray(xl, dtype=float)
        self.xu = None if xu is None else np.asarray(xu, dtype=float)
        self.kwargs = kwargs

    def evaluate(self, X, *args, **kwargs):
        out = {"F": None, "G": None}
        self._evaluate(X, out, *args, **kwargs)
        return out


class FakeOperator:
    """Returned by the get_* factory functions: records name and arguments."""

    def __init__(self, factory, name, args, kwargs):
        self.factory = factory
        self.name = name
        self.args = args
        self.kwargs = kwargs


def get_reference_directions(name, *args, **kwargs):
    return FakeOperator("get_reference_directions", name, args, kwargs)


def get_sampling(name, *args, **kwargs):
    return FakeOperator("get_sampling", name, args, kwargs)


def get_crossover(name, *args, **kwargs):
    return FakeOperator("get_crossover", name, args, kwargs)


def get_mutation(name, *args, **kwargs):
    return FakeOperator("get_mutation", name, args, kwargs)


class _MixedVariableOperator:
    def __init__(self, mask, operators):
        self.mask = list(mask)
        self.operators = dict(operators)


class MixedVariableSampling(_MixedVariableOperator):
    pass


class MixedVariableCrossover(_MixedVariableOperator):
    pass


class MixedVariableMutation(_MixedVariableOperator):
    pass


class MultiObjectiveSpaceToleranceTermination:
    def __init__(self, tol=0.0025, n_last=30, nth_gen=5, n_max_gen=None,
                 n_max_evals=None, **kwargs):
        self.tol = tol
        self.n_last = n_last
        self.nth_gen = nth_gen
        self.n_max_gen = n_max_gen
        self.n_max_evals = n_max_evals


class FakeCTAEA:
    """pymoo.algorithms.ctaea.CTAEA with the setup/has_next/next loop.

    It stops after max_gen generations (2 unless changed). Each generation
    evaluates the problem on pop_size synthetic designs; the integer
    variables (columns 4 and 5) are rounded, as pymoo's int operators do.
    """

    max_gen = 2
    pop_size = 3

    def __init__(self, ref_dirs=None, **kwargs):
        self.ref_dirs = ref_dirs
        self.kwargs = kwargs
        self.problem = None
        self.termination = None
        self.seed = None
        self.n_gen = None
        self.has_terminated = False
        self.F = None
        self.G = None
        self.X = None

    def setup(self, problem, termination=None, seed=None, **kwargs):
        self.problem = problem
        self.termination = termination
        self.seed = seed
        self.setup_kwargs = kwargs
        self.n_gen = 1
        self.is_initialized = False

    def has_next(self):
        return not self.has_terminated

    def next(self):
        if self.problem is None:
            raise Exception("You have to call the `setup(problem)` method "
                            "first before calling next().")
        if not self.is_initialized:
            self.is_initialized = True
        else:
            self.n_gen += 1

        rng = np.random.RandomState((self.seed or 0) + self.n_gen)
        xl, xu = self.problem.xl, self.problem.xu
        X = xl + rng.random_sample((self.pop_size, len(xl))) * (xu - xl)
        X[:, 4:6] = np.round(X[:, 4:6])
        out = self.problem.evaluate(X)
        self.X, self.F, self.G = X, out["F"], out["G"]

        self.has_terminated = self.n_gen >= self.max_gen

    def result(self):
        return FakeResult(self.X, self.F)


CTAEA = FakeCTAEA


def build_optimiser_modules():
    """Returns {module name: module} for every pymoo module main.py imports.

    pymoo.factory also keeps get_decomposition, so dataPrep.py works with
    the same modules.
    """
    def module(name, **attrs):
        mod = types.ModuleType(name)
        mod.__path__ = []
        for key, value in attrs.items():
            setattr(mod, key, value)
        return mod

    mods = {
        "pymoo": module("pymoo"),
        "pymoo.factory": module(
            "pymoo.factory",
            get_decomposition=get_decomposition,
            get_reference_directions=get_reference_directions,
            get_sampling=get_sampling,
            get_crossover=get_crossover,
            get_mutation=get_mutation),
        "pymoo.model": module("pymoo.model"),
        "pymoo.model.problem": module("pymoo.model.problem", Problem=Problem),
        "pymoo.algorithms": module("pymoo.algorithms"),
        "pymoo.algorithms.ctaea": module("pymoo.algorithms.ctaea",
                                         CTAEA=FakeCTAEA),
        "pymoo.operators": module("pymoo.operators"),
        "pymoo.operators.mixed_variable_operator": module(
            "pymoo.operators.mixed_variable_operator",
            MixedVariableCrossover=MixedVariableCrossover,
            MixedVariableMutation=MixedVariableMutation,
            MixedVariableSampling=MixedVariableSampling),
        "pymoo.util": module("pymoo.util"),
        "pymoo.util.termination": module("pymoo.util.termination"),
        "pymoo.util.termination.f_tol": module(
            "pymoo.util.termination.f_tol",
            MultiObjectiveSpaceToleranceTermination=(
                MultiObjectiveSpaceToleranceTermination)),
    }
    for name, mod in mods.items():
        if "." in name:
            parent, child = name.rsplit(".", 1)
            setattr(mods[parent], child, mod)
    return mods


def install_optimiser(monkeypatch):
    """Puts the fake optimiser modules into sys.modules for one test."""
    mods = build_optimiser_modules()
    for name, mod in mods.items():
        monkeypatch.setitem(sys.modules, name, mod)
    return mods
