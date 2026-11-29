"""Fake of the small part of pymoo 0.6.2 that main.py and dataPrep.py use.

The unit tests must not need a real pymoo, so this module copies or mirrors
the parts of pymoo 0.6.2 that the code uses. tests/test_main.py and
tests/test_dataprep.py also have tests that use the real pymoo 0.6 (when it
is installed) to check that this fake agrees with it.

1. The PBI (penalty-based boundary intersection) decomposition, copied line
   for line from these files of pymoo 0.6.2:

       pymoo/core/decomposition.py              Decomposition.do
       pymoo/decomposition/pbi.py               PBI._do
       pymoo/functions/standard/decomposition.py
                                                calc_distance_to_weights
       pymoo/util/misc.py                       at_least_2d_array,
                                                to_1d_array_if_possible

   (The Cython version in pymoo/functions/compiled/ gives the same values.)

2. Stand-ins for the optimiser classes that main.py uses. They record their
   arguments, with the same names and defaults as pymoo 0.6.2:

       pymoo/core/problem.py                    Problem
       pymoo/core/repair.py                     Repair
       pymoo/algorithms/moo/ctaea.py            CTAEA, RestrictedMating,
                                                comp_by_cv_dom_then_random
       pymoo/operators/sampling/rnd.py          FloatRandomSampling
       pymoo/operators/crossover/sbx.py         SBX
       pymoo/operators/mutation/pm.py           PM
       pymoo/util/ref_dirs/__init__.py          get_reference_directions
       pymoo/termination/ftol.py                MultiObjectiveSpaceTermination
       pymoo/termination/robust.py              RobustTermination

   pymoo/core/termination.py (Termination) is copied line for line.
   pymoo/indicators/hv/__init__.py (Hypervolume) has the same call; the
   fake calculates the exact volume by slices, in place of moocore.

   FakeCTAEA runs a few "generations" with the setup/has_next/next loop of
   pymoo/core/algorithm.py: each one draws synthetic designs between the
   bounds (as FloatRandomSampling does), applies the repair and evaluates
   the problem. It counts n_gen as pymoo 0.6 does: None before the first
   generation, and the number of the NEXT generation after each one. As
   Algorithm._post_advance does, it calls termination.update(self) after
   each generation, before n_gen is incremented, and has_next() is False
   when the termination has stopped (or after max_gen generations).

3. FakeRun and FakeResult, small picklable stand-ins for a pymoo algorithm
   object and the Result that its result() method returns. They are used to
   write synthetic generation files for dataPrep.load_generations.

All classes are at module level so the objects can be pickled. Use
install(monkeypatch) or install_optimiser(monkeypatch) in a pytest test, or
sys.modules.update(build_optimiser_modules()) in a subprocess.
"""
import sys
import types

import numpy as np


# ---------------------------------------------------------------------------
# pymoo/util/misc.py
# ---------------------------------------------------------------------------
def at_least_2d_array(x, extend_as="row", return_if_reshaped=False):
    if x is None:
        return x
    elif not isinstance(x, np.ndarray):
        x = np.array([x])

    has_been_reshaped = False

    if x.ndim == 1:
        if extend_as.startswith("r"):
            x = x[None, :]
        elif extend_as.startswith("c"):
            x = x[:, None]
        else:
            raise Exception(
                "The option `extend_as` should be either `row` or `column`."
            )

        has_been_reshaped = True

    if return_if_reshaped:
        return x, has_been_reshaped
    else:
        return x


def to_1d_array_if_possible(x):
    if not isinstance(x, np.ndarray):
        x = np.array([x])

    if x.ndim == 2:
        if x.shape[0] == 1 or x.shape[1] == 1:
            x = x.flatten()

    return x


# ---------------------------------------------------------------------------
# pymoo/functions/standard/decomposition.py
# ---------------------------------------------------------------------------
def calc_distance_to_weights(F, weights, utopian_point=None):
    norm = np.linalg.norm(weights, axis=1)

    if utopian_point is not None:
        F = F - utopian_point

    d1 = (F * weights).sum(axis=1) / norm
    d2 = np.linalg.norm(F - (d1[:, None] * weights / norm[:, None]), axis=1)

    return d1, d2


# ---------------------------------------------------------------------------
# pymoo/core/decomposition.py
# ---------------------------------------------------------------------------
class Decomposition:
    def __init__(self, eps=0.0, _type="auto", **kwargs) -> None:
        super().__init__()
        self.eps = eps
        self._type = _type
        self.ideal_point, self.utopian_point, self.nadir_point = None, None, None

    def __call__(self, *args, **kwargs):
        return self.do(*args, **kwargs)

    def do(
        self,
        F,
        weights,
        _type="auto",
        ideal_point=None,
        utopian_point=None,
        nadir_point=None,
        **kwargs,
    ):

        _F, _weights = to_1d_array_if_possible(F), to_1d_array_if_possible(weights)

        if _type == "auto":
            if _F.ndim == 1 and _weights.ndim > 1:
                _type = "one_to_many"
            elif _F.ndim > 1 and _weights.ndim == 1:
                _type = "many_to_one"
            elif (
                _F.ndim == 2 and _weights.ndim == 2 and _F.shape[0] == _weights.shape[0]
            ):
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

        # set the nadir point by default to value or default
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
    def __init__(self, theta=5, **kwargs) -> None:
        super().__init__(**kwargs)
        self.theta = theta

    def _do(self, F, weights, **kwargs):
        d1, d2 = calc_distance_to_weights(F, weights, self.utopian_point)
        return d1 + self.theta * d2


def install(monkeypatch):
    """Make "from pymoo.decomposition.pbi import PBI" use this fake.

    monkeypatch is the pytest fixture, so the real sys.modules entries come
    back after the test.
    """
    mods = build_optimiser_modules()
    for name, mod in mods.items():
        monkeypatch.setitem(sys.modules, name, mod)
    return mods["pymoo.decomposition.pbi"]


# ---------------------------------------------------------------------------
# stand-ins for a saved pymoo run (pymoo/core/algorithm.py, result())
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
# pymoo/core/problem.py
# ---------------------------------------------------------------------------
class Problem:
    """Stores the sizes and the bounds; evaluate() as in pymoo 0.6.2."""

    def __init__(self, n_var=-1, n_obj=1, n_ieq_constr=0, n_eq_constr=0,
                 xl=None, xu=None, vtype=None, **kwargs):
        self.n_var = n_var
        self.n_obj = n_obj
        # pymoo 0.6 still accepts the old keyword n_constr (in kwargs)
        self.n_ieq_constr = (n_ieq_constr if "n_constr" not in kwargs
                             else max(n_ieq_constr, kwargs["n_constr"]))
        self.n_eq_constr = n_eq_constr
        # pymoo 0.6 passes the keywords of evaluate() (for example the
        # algorithm) to _evaluate only when requires_kwargs is True
        self.requires_kwargs = kwargs.pop("requires_kwargs", False)
        self.data = dict(**kwargs)
        self.vtype = vtype
        self.xl = None if xl is None else np.asarray(xl).astype(float)
        self.xu = None if xu is None else np.asarray(xu).astype(float)

    @property
    def n_constr(self):
        return self.n_ieq_constr + self.n_eq_constr

    def has_bounds(self):
        return self.xl is not None and self.xu is not None

    def bounds(self):
        return self.xl, self.xu

    def evaluate(self, X, *args, return_values_of=None,
                 return_as_dictionary=False, **kwargs):
        if not self.requires_kwargs:
            kwargs = dict()
        if return_values_of is None:
            return_values_of = ["F"]
            if self.n_ieq_constr > 0:
                return_values_of.append("G")
            if self.n_eq_constr > 0:
                return_values_of.append("H")

        X = at_least_2d_array(np.asarray(X), extend_as="row")
        assert X.shape[1] == self.n_var, (
            f"Input dimension {X.shape[1]} are not equal to n_var {self.n_var}!"
        )

        # the user function (vectorized evaluation)
        out = {name: None for name in return_values_of}
        self._evaluate(X, out, *args, **kwargs)

        # the shapes of Problem._format_dict and default_shape
        shape = {"F": (len(X), self.n_obj), "G": (len(X), self.n_ieq_constr),
                 "H": (len(X), self.n_eq_constr)}
        ret = {}
        for name, v in out.items():
            if v is not None:
                # only F, G and H are reshaped; another key (for example
                # the extras of main.iterationProblem) is kept as it is
                if name in shape:
                    if isinstance(v, list):
                        v = np.column_stack(v)
                    v = np.array(v).reshape(shape[name])
                ret[name] = np.array(v).astype(np.float64)
        for name in return_values_of:
            if name not in ret:
                ret[name] = np.full(shape.get(name, len(X)), np.inf)

        if return_as_dictionary:
            return ret
        if len(return_values_of) == 1:
            return ret[return_values_of[0]]
        return tuple(ret[e] for e in return_values_of)

    def _evaluate(self, x, out, *args, **kwargs):
        pass


# ---------------------------------------------------------------------------
# pymoo/core/repair.py (with a minimal population of pymoo/core/population.py)
# ---------------------------------------------------------------------------
class FakeIndividual:
    def __init__(self, X):
        self.X = X
        self.F = None
        self.G = None
        self.feas = None


class FakePopulation(list):
    """A list of individuals with the get/set of pymoo's Population."""

    @classmethod
    def new(cls, X):
        return cls(FakeIndividual(x) for x in np.asarray(X))

    # as Population.get: one array for one name, a tuple for more names
    def get(self, *names):
        values = tuple(np.array([getattr(ind, name) for ind in self])
                       for name in names)
        return values[0] if len(names) == 1 else values

    def set(self, name, values):
        for ind, value in zip(self, values):
            setattr(ind, name, value)
        return self


class Repair:
    def __init__(self, name=None, vtype=None, repair=None):
        self.name = self.__class__.__name__ if name is None else name
        self.vtype = vtype
        self.repair = repair

    def __call__(self, problem, pop, *args, **kwargs):
        return self.do(problem, pop, *args, **kwargs)

    def do(self, problem, pop, **kwargs):
        X = np.array([ind.X for ind in pop])
        if self.vtype is not None:
            X = X.astype(self.vtype)

        Xp = self._do(problem, X, **kwargs)

        pop.set("X", Xp)
        return pop

    def _do(self, problem, X, **kwargs):
        return X


class NoRepair(Repair):
    pass


# ---------------------------------------------------------------------------
# operators: they only record their arguments (pymoo 0.6.2 defaults)
# ---------------------------------------------------------------------------
class FloatRandomSampling:
    """pymoo/operators/sampling/rnd.py: uniform values between the bounds."""

    def do(self, problem, n_samples, random_state):
        X = random_state.random((n_samples, problem.n_var))
        xl, xu = problem.bounds()
        return xl + (xu - xl) * X


class SBX:
    """pymoo/operators/crossover/sbx.py (SimulatedBinaryCrossover)."""

    def __init__(self, prob_var=0.5, eta=15, prob_exch=1.0, prob_bin=0.5,
                 n_offsprings=2, prob=0.9, **kwargs):
        self.n_parents = 2
        self.prob_var = prob_var
        self.eta = eta
        self.prob_exch = prob_exch
        self.prob_bin = prob_bin
        self.n_offsprings = n_offsprings
        self.prob = prob
        self.kwargs = kwargs


class PM:
    """pymoo/operators/mutation/pm.py (PolynomialMutation)."""

    def __init__(self, prob=0.9, eta=20, at_least_once=False, prob_var=None,
                 **kwargs):
        self.prob = prob
        self.eta = eta
        self.at_least_once = at_least_once
        self.prob_var = prob_var
        self.kwargs = kwargs


def comp_by_cv_dom_then_random(pop, P, random_state=None, **kwargs):
    """pymoo/algorithms/moo/ctaea.py; the fake records its calls."""
    comp_by_cv_dom_then_random.calls.append((pop, P, random_state, kwargs))
    return P[:, :1].astype(int)


comp_by_cv_dom_then_random.calls = []


class RestrictedMating:
    """pymoo/algorithms/moo/ctaea.py (a TournamentSelection)."""

    def __init__(self, func_comp=None, pressure=2, **kwargs):
        self.func_comp = func_comp
        self.pressure = pressure
        self.kwargs = kwargs


class FakeRefDirs(np.ndarray):
    """The array of reference directions, with the arguments of the call."""

    def __array_finalize__(self, obj):
        self.name = getattr(obj, "name", None)
        self.args = getattr(obj, "args", ())
        self.kwargs = getattr(obj, "kwargs", {})


def get_reference_directions(name, *args, **kwargs):
    """pymoo/util/ref_dirs/__init__.py: an array (n_points, n_dim).

    The fake gives n_points copies of the centre direction, with the call
    recorded. Only the "energy", "das-dennis" and "uniform" calls of the
    form (name, n_dim, n_points or n_partitions) are needed.
    """
    n_dim, n_points = args[0], args[1]
    ref_dirs = np.full((n_points, n_dim), 1.0 / n_dim).view(FakeRefDirs)
    ref_dirs.name, ref_dirs.args, ref_dirs.kwargs = name, args, kwargs
    return ref_dirs


class MultiObjectiveSpaceTermination:
    """pymoo/termination/ftol.py (a DeltaToleranceTermination)."""

    def __init__(self, tol=0.0025, only_feas=True, n_skip=0, **kwargs):
        assert tol >= 0
        self.tol = tol
        self.only_feas = only_feas
        self.n_skip = n_skip
        self.kwargs = kwargs


# ---------------------------------------------------------------------------
# pymoo/core/termination.py (copied from pymoo 0.6.2, without the docstrings)
# ---------------------------------------------------------------------------
class Termination:

    def __init__(self) -> None:
        super().__init__()
        self.force_termination = False
        self.perc = 0.0

    def update(self, algorithm: object) -> float:
        if self.force_termination:
            progress = 1.0
        else:
            progress = self._update(algorithm)
            assert progress >= 0.0, (
                "Invalid progress was set by the TerminationCriterion."
            )

        self.perc = progress
        return self.perc

    def has_terminated(self) -> bool:
        return self.perc >= 1.0

    def do_continue(self) -> bool:
        return not self.has_terminated()

    def terminate(self) -> None:
        self.force_termination = True

    def _update(self, algorithm: object) -> float:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# pymoo/indicators/hv/__init__.py
# ---------------------------------------------------------------------------
def _exact_hypervolume(F, ref):
    """The volume dominated by the rows of F and bounded by ref.

    Slices along the last objective: between two values of it, the volume
    is the (n - 1) dimensional volume of the points below the slice times
    its height. Exact, and fast enough for the small sets of the tests.
    """
    F = F[np.all(F < ref, axis=1)]
    if len(F) == 0:
        return 0.0
    if F.shape[1] == 1:
        return float(ref[0] - F[:, 0].min())
    F = F[np.argsort(F[:, -1], kind="stable")]
    volume = 0.0
    for k in range(len(F)):
        top = F[k + 1, -1] if k + 1 < len(F) else ref[-1]
        height = top - F[k, -1]
        if height > 0:
            volume += height * _exact_hypervolume(F[:k + 1, :-1], ref[:-1])
    return float(volume)


class Hypervolume:
    """pymoo.indicators.hv.Hypervolume with a given reference point.

    Only ref_point and norm_ref_point=False (no normalisation) are needed.
    """

    def __init__(self, ref_point=None, pf=None, nds=True,
                 norm_ref_point=True, ideal=None, nadir=None, **kwargs):
        assert ref_point is not None and not norm_ref_point
        self.ref_point = np.asarray(ref_point, dtype=float)

    def do(self, F):
        F = np.atleast_2d(np.asarray(F, dtype=float))
        return _exact_hypervolume(F, self.ref_point)


class RobustTermination:
    """pymoo/termination/robust.py."""

    def __init__(self, termination, period=30):
        self.termination = termination
        self.period = period


class FakeCTAEA:
    """pymoo.algorithms.moo.ctaea.CTAEA with the setup/has_next/next loop.

    It stops after max_gen completed generations (2 unless changed). Each
    generation evaluates the problem on pop_size = len(ref_dirs) synthetic
    designs. The designs go through the repair given to CTAEA, as pymoo
    0.6 applies it after the sampling and after each mating.
    """

    max_gen = 2

    def __init__(self, ref_dirs, sampling=None, selection=None, crossover=None,
                 mutation=None, eliminate_duplicates=True, output=None,
                 **kwargs):
        self.ref_dirs = ref_dirs
        self.pop_size = len(ref_dirs)
        self.sampling = sampling
        self.selection = selection
        self.crossover = crossover
        self.mutation = mutation
        self.eliminate_duplicates = eliminate_duplicates
        self.repair = kwargs.pop("repair", None)
        if self.repair is None:
            self.repair = NoRepair()
        self.kwargs = kwargs
        # pymoo/core/algorithm.py: Algorithm.__init__
        self.problem = None
        self.termination = None
        self.seed = None
        self.random_state = None
        self.n_iter = None
        self.is_initialized = False
        self.pop = None
        self.X = self.F = self.G = None

    # pymoo/core/algorithm.py: n_gen is a property for n_iter
    @property
    def n_gen(self):
        return self.n_iter

    @n_gen.setter
    def n_gen(self, value):
        self.n_iter = value

    def setup(self, problem, verbose=False, progress=False, **kwargs):
        self.problem = problem
        for key, value in kwargs.items():
            self.__dict__[key] = value
        self.random_state = np.random.default_rng(self.seed)
        return self

    def has_next(self):
        completed = 0 if self.n_iter is None else self.n_iter - 1
        stopped = getattr(self.termination, "has_terminated", None)
        if stopped is not None and stopped():
            return False
        return completed < self.max_gen

    def next(self):
        if self.problem is None:
            raise Exception("Please call `setup(problem)` before calling next().")
        if not self.is_initialized:
            self.n_iter = 1
        # stand-in for the sampling (first generation) or the mating (all
        # other generations): uniform values between the bounds
        X = FloatRandomSampling().do(self.problem, self.pop_size,
                                     self.random_state)
        pop = self.repair(self.problem, FakePopulation.new(X),
                          random_state=self.random_state)
        self.pop = pop
        self.X = pop.get("X")
        self.F, self.G = self.problem.evaluate(self.X)
        pop.set("F", self.F)
        pop.set("G", self.G)
        pop.set("feas", np.all(np.asarray(self.G) <= 0.0, axis=1))
        self.is_initialized = True
        # pymoo/core/algorithm.py: _post_advance updates the termination
        # and then increments n_iter
        if hasattr(self.termination, "update"):
            self.termination.update(self)
        self.n_iter += 1

    def result(self):
        return FakeResult(self.X, self.F)


CTAEA = FakeCTAEA


def build_optimiser_modules():
    """Returns {module name: module} for every pymoo module that main.py and
    dataPrep.py import, with the pymoo 0.6 layout."""
    def module(name, **attrs):
        mod = types.ModuleType(name)
        mod.__path__ = []
        for key, value in attrs.items():
            setattr(mod, key, value)
        return mod

    mods = {
        "pymoo": module("pymoo"),
        "pymoo.core": module("pymoo.core"),
        "pymoo.core.problem": module("pymoo.core.problem", Problem=Problem),
        "pymoo.core.termination": module("pymoo.core.termination",
                                         Termination=Termination),
        "pymoo.indicators": module("pymoo.indicators"),
        "pymoo.indicators.hv": module("pymoo.indicators.hv",
                                      Hypervolume=Hypervolume),
        "pymoo.core.repair": module("pymoo.core.repair", Repair=Repair,
                                    NoRepair=NoRepair),
        "pymoo.core.decomposition": module("pymoo.core.decomposition",
                                           Decomposition=Decomposition),
        "pymoo.decomposition": module("pymoo.decomposition"),
        "pymoo.decomposition.pbi": module("pymoo.decomposition.pbi", PBI=PBI),
        "pymoo.algorithms": module("pymoo.algorithms"),
        "pymoo.algorithms.moo": module("pymoo.algorithms.moo"),
        "pymoo.algorithms.moo.ctaea": module(
            "pymoo.algorithms.moo.ctaea",
            CTAEA=FakeCTAEA,
            RestrictedMating=RestrictedMating,
            comp_by_cv_dom_then_random=comp_by_cv_dom_then_random),
        "pymoo.operators": module("pymoo.operators"),
        "pymoo.operators.sampling": module("pymoo.operators.sampling"),
        "pymoo.operators.sampling.rnd": module(
            "pymoo.operators.sampling.rnd",
            FloatRandomSampling=FloatRandomSampling),
        "pymoo.operators.crossover": module("pymoo.operators.crossover"),
        "pymoo.operators.crossover.sbx": module(
            "pymoo.operators.crossover.sbx", SBX=SBX),
        "pymoo.operators.mutation": module("pymoo.operators.mutation"),
        "pymoo.operators.mutation.pm": module(
            "pymoo.operators.mutation.pm", PM=PM),
        "pymoo.util": module("pymoo.util"),
        "pymoo.util.ref_dirs": module(
            "pymoo.util.ref_dirs",
            get_reference_directions=get_reference_directions),
        "pymoo.termination": module("pymoo.termination"),
        "pymoo.termination.ftol": module(
            "pymoo.termination.ftol",
            MultiObjectiveSpaceTermination=MultiObjectiveSpaceTermination),
        "pymoo.termination.robust": module(
            "pymoo.termination.robust", RobustTermination=RobustTermination),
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
