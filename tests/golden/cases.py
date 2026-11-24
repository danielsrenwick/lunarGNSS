"""The synthetic designs and settings of the golden tests.

tests/test_golden.py and tests/golden/make_golden.py both use this module,
so the recorded values and the checks always run the same cases.

Each case is one synthetic Walker design with the fake Orekit
(tests/fakes/fake_orekit.py) and, where needed, a hook of the fake that
makes one failure path happen. The settings are pinned here and not read
from config.yaml, so a change to config.yaml does not change the golden
values. The run is 6 hours (24 samples of 900 s) in chunks of 8 samples,
so every case goes through more than one chunk and the suite stays fast.

The values are compared bit for bit (float.hex), so this module must not
change the designs, the hooks or the settings. If a change is on purpose,
make the golden file again (see make_golden.py).
"""
import datetime
import math
import os

import numpy as np

from fakes.fake_orekit import (
    JException,
    KeplerianOrbit,
    PVCoordinates,
    SpacecraftState,
    Vector3D,
    install_fake_orekit,
)

import config

GOLDEN_DIR = os.path.dirname(os.path.abspath(__file__))
GOLDEN_FILE = os.path.join(GOLDEN_DIR, "golden.json")

STEP = 900.0
POINTS = 60

# (section, key) -> value. These are the settings that the simulation with
# the fake Orekit and iterationProblem._evaluate read. The paths of the
# data files are set by install() to synthetic files
SETTINGS = {
    ("simulation", "step_size"): STEP,
    ("simulation", "duration_days"): 0.25,  # 6 h
    ("simulation", "initial_date"): datetime.datetime(
        2021, 1, 1, 23, 30, tzinfo=datetime.timezone.utc),
    ("simulation", "propagation_chunk_samples"): 8,
    ("simulation", "points"): POINTS,
    ("simulation", "min_elevation_deg"): 10.0,
    ("simulation", "station_altitude"): 0.0,
    ("moon", "flattening"): 0.0012,
    ("delta_v", "harmonics"): 2,
    ("satellite", "mass"): 250.0,
    ("constraints", "penalty"): 1.0e6,
    ("constraints", "max_satellites"): 60,
    # null: no apoapsis constraint, as in the original problem
    ("constraints", "max_apoapsis"): None,
    ("constraints", "max_gdop"): 10.0,
    ("constraints", "max_hdop"): 10.0,
    # km/s per year. It was max_dv = 1.0 km/s for the run; the value is
    # kept, so only the delta v changes in the golden file
    ("constraints", "max_dv_per_year"): 1.0,
    # null: the problem definition of the original runs (4 constraints)
    ("constraints", "max_coverage_gap"): None,
}

# the Moon turns once in 27.32 days. The fake frames are all the same, so
# the hook below turns the body frame to make the DOP depend on the
# rotation from the inertial frame to the body frame
MOON_RATE = 2.0 * math.pi / (27.321661 * 86400.0)


def install(monkeypatch, data_dir):
    """Pins the settings, writes synthetic data files to data_dir, installs
    the fake Orekit and returns its world."""
    archive = os.path.join(data_dir, "orekit-data.zip")
    with open(archive, "wb") as handle:
        handle.write(b"synthetic")
    gravity = os.path.join(data_dir, "gravity")
    os.makedirs(gravity, exist_ok=True)
    with open(os.path.join(gravity, "grgm1200a_deg10.gfc"), "w") as handle:
        handle.write("synthetic\n")
    settings = config.settings
    monkeypatch.setattr(settings.orekit, "data_file", archive)
    monkeypatch.setattr(settings.gravity, "data_dir", gravity)
    for (section, key), value in SETTINGS.items():
        monkeypatch.setattr(getattr(settings, section), key, value)
    return install_fake_orekit(monkeypatch)


def settings_record():
    """The pinned settings as text, for the golden file."""
    return {"%s.%s" % key: str(value) for key, value in SETTINGS.items()}


# ---------------------------------------------------------------------------
# hooks of the fake Orekit
# ---------------------------------------------------------------------------
def _satellite_index(seen, propagator):
    # the satellites are propagated in their order in the constellation, so
    # the order in which the hook first sees each propagator is the index
    if propagator not in seen:
        seen.append(propagator)
    return seen.index(propagator)


def _kepler(propagator, date):
    state = propagator.getInitialState()
    dt = date.durationFrom(state.getDate())
    return state.getOrbit().shiftedBy(dt), dt


def turning_body_frame(world):
    """The body frame turns about z at the Moon rate from the start date."""
    start = {}

    def rotate(pv, source, target, date):
        t = date.durationFrom(start.setdefault("date", date))
        a = MOON_RATE * t
        c, s = math.cos(a), math.sin(a)
        p = pv.getPosition()
        return PVCoordinates(Vector3D(c * p.x + s * p.y, -s * p.x + c * p.y,
                                      p.z), pv.getVelocity())

    # the first call is for the first sample date (bodyRotations goes
    # through the dates in order), so the start is the initial date
    world.frame_transform_hook = rotate


def raan_drift(world, rate=2.0e-7):
    """The RAAN of every satellite drifts at `rate` rad/s. Before schema
    version 4 this gave a delta v that was not zero. All the planes now turn
    together about the pole, which costs nothing (dv.best_common_turn),
    so the delta v of the "normal" case is about 0. The hook is kept
    because the positions, and so the DOP values, must stay the same."""
    def hook(propagator, date):
        orbit, dt = _kepler(propagator, date)
        orbit.raan = orbit.raan + rate * dt
        return SpacecraftState(orbit)

    world.propagate_hook = hook


class _EscapeOrbit(KeplerianOrbit):
    """A Kepler orbit whose velocity is 1.5 times too large: the osculating
    orbit is hyperbolic, so the delta v of the satellite is NaN. shiftedBy()
    gives a normal KeplerianOrbit, so the motion itself does not change."""

    def getPVCoordinates(self, frame=None, *rest):
        pv = KeplerianOrbit.getPVCoordinates(self, frame, *rest)
        v = pv.getVelocity()
        return PVCoordinates(pv.getPosition(),
                             Vector3D(1.5 * v.x, 1.5 * v.y, 1.5 * v.z))


def setup_normal(world):
    turning_body_frame(world)
    raan_drift(world)


def setup_kepler(world):
    turning_body_frame(world)


def setup_crash(world):
    # satellite 2 drops to a = 1000 km (inside the Moon) after 1 hour
    seen = []

    def hook(propagator, date):
        index = _satellite_index(seen, propagator)
        orbit, dt = _kepler(propagator, date)
        if index == 2 and dt > 3600.0:
            orbit.a = 1000.0e3
            orbit.e = 0.0
        return SpacecraftState(orbit)

    turning_body_frame(world)
    world.propagate_hook = hook


def setup_propagate_error(world):
    world.propagate_error = JException("integration failed")


def setup_detector_stop(world):
    # each propagation ends 60 s before its target, as a stop by the crash
    # detector does
    def hook(propagator, date):
        state = propagator.getInitialState()
        dt = date.durationFrom(state.getDate())
        return SpacecraftState(state.getOrbit().shiftedBy(dt - 60.0))

    world.propagate_hook = hook


def setup_frame_failure(world):
    def fail(pv, source, target, date):
        raise JException("no transform from %s to %s" % (source, target))

    world.frame_transform_hook = fail


def setup_coverage_gaps(world):
    turning_body_frame(world)


def setup_nan_dv(world):
    seen = []

    def hook(propagator, date):
        index = _satellite_index(seen, propagator)
        orbit, dt = _kepler(propagator, date)
        if index == 0:
            escape = _EscapeOrbit.__new__(_EscapeOrbit)
            escape.__dict__.update(orbit.__dict__)
            orbit = escape
        return SpacecraftState(orbit)

    turning_body_frame(world)
    world.propagate_hook = hook


# name -> (design, setup, path). design: a (km), e, i (deg), aop (deg), s,
# p, f_fraction. path is the failure reason that propagate_constellation
# must give (make_golden.py checks it), or "" for a completed propagation
CASES = {
    "normal": ([12000.0, 0.05, 55.0, 30.0, 4, 6, 0.5], setup_normal, ""),
    # 60 satellites: the largest design that is simulated
    "kepler_60": ([9000.0, 0.1, 60.0, 45.0, 6, 10, 0.3], setup_kepler, ""),
    "crash": ([12000.0, 0.05, 55.0, 30.0, 3, 4, 0.25], setup_crash,
              "satellite 2 is below the lunar surface"),
    "propagate_error": ([15000.0, 0.2, 45.0, 90.0, 3, 3, 0.0],
                        setup_propagate_error,
                        "propagation failed: integration failed"),
    "detector_stop": ([7000.0, 0.3, 80.0, 120.0, 3, 5, 0.6],
                      setup_detector_stop,
                      "satellite 0 went below the lunar surface"),
    "frame_failure": ([20000.0, 0.0, 30.0, 0.0, 4, 3, 1.0],
                      setup_frame_failure, "frame transform failed: "),
    # 8 satellites: about half of the samples have fewer than 4 visible
    # satellites, so the DOP statistic mixes the penalty with real values
    "coverage_gaps": ([20000.0, 0.0, 30.0, 0.0, 2, 4, 0.5],
                      setup_coverage_gaps, ""),
    "nan_dv": ([12000.0, 0.05, 55.0, 31.0, 4, 6, 0.5], setup_nan_dv, ""),
}

# designs with more than 60 satellites (8 x 8 = 64, 10 x 10 = 100, and
# 7.6 x 7.5 rounds to 8 x 8). Before, iterationProblem._evaluate did
# not simulate them; now it simulates them like any other design (with the
# Kepler setup), and they violate only g1. They are not in CASES, so the
# golden values of constellationAnalysis did not change
LARGE = {
    "large_64": ([10000.0, 0.1, 50.0, 10.0, 8, 8, 0.5], setup_kepler),
    "large_100": ([30000.0, 0.4, 85.0, 200.0, 10, 10, 0.9], setup_kepler),
    "large_rounded_64": ([5000.0, 0.0, 0.0, 0.0, 7.6, 7.5, 0.0],
                         setup_kepler),
}

# the batch for iterationProblem._evaluate: the cases and the large
# designs mixed
BATCH = [
    ("normal", CASES["normal"][0]),
    ("large_64", LARGE["large_64"][0]),
    ("crash", CASES["crash"][0]),
    ("kepler_60", CASES["kepler_60"][0]),
    ("propagate_error", CASES["propagate_error"][0]),
    ("large_100", LARGE["large_100"][0]),
    ("detector_stop", CASES["detector_stop"][0]),
    ("frame_failure", CASES["frame_failure"][0]),
    ("coverage_gaps", CASES["coverage_gaps"][0]),
    ("large_rounded_64", LARGE["large_rounded_64"][0]),
    ("nan_dv", CASES["nan_dv"][0]),
]

# the max_coverage_gap of the second evaluation of BATCH in the golden file
# (coverage gaps permitted, 5 constraints). The coverage_gaps case has about
# 56 % gaps, so it violates g5 with this limit
COVERAGE_GAP_LIMIT = 0.25


# the design and the setup of a case of CASES or LARGE
def _design_and_setup(name):
    if name in CASES:
        design, setup, _ = CASES[name]
    else:
        design, setup = LARGE[name]
    return design, setup


def reset(world):
    world.propagate_hook = None
    world.frame_transform_hook = None
    world.propagate_error = None


def prepare(world, name):
    """Sets the hooks of case `name` and returns its design."""
    design, setup = _design_and_setup(name)
    reset(world)
    setup(world)
    return list(design)


def run_case(world, name):
    """Runs analysis.constellationAnalysis for case `name`."""
    import analysis
    design = prepare(world, name)
    try:
        return analysis.constellationAnalysis(design, STEP, POINTS)
    finally:
        reset(world)


def case_for(design):
    """The name of the case with this design (a row of the batch)."""
    row = [float(v) for v in design]
    for name in list(CASES) + list(LARGE):
        case_design, _ = _design_and_setup(name)
        if [float(v) for v in case_design] == row:
            return name
    raise KeyError("no golden case for design %r" % (row, ))


def fake_pool_handler(world, main_module, calls):
    """A poolHandler that runs each design in this process, through
    main.analyses() and the fake Orekit, with the hooks of its case."""
    def handler(configs):
        results = []
        for row in configs:
            name = case_for(row)
            calls.append(name)
            prepare(world, name)
            try:
                results.append(main_module.analyses(row))
            finally:
                reset(world)
        return results

    return handler


def evaluate_batch(main_module):
    """Runs iterationProblem._evaluate on BATCH and returns (X, F, G)."""
    out = {}
    X = evaluate_batch_into(main_module, out)
    return X, out["F"], out["G"]


def evaluate_batch_with_gaps(main_module, monkeypatch):
    """Runs iterationProblem._evaluate on BATCH with coverage gaps permitted
    (constraints.max_coverage_gap = COVERAGE_GAP_LIMIT) and returns
    (X, F, G). The setting is set back afterwards."""
    with monkeypatch.context() as patch:
        patch.setattr(config.settings.constraints, "max_coverage_gap",
                      COVERAGE_GAP_LIMIT)
        return evaluate_batch(main_module)


def evaluate_batch_into(main_module, out):
    """Runs iterationProblem._evaluate on BATCH with the dictionary `out`
    and returns X."""
    X = np.array([design for _, design in BATCH], dtype=float)
    main_module.iterationProblem()._evaluate(X, out)
    return X


# ---------------------------------------------------------------------------
# float.hex encoding
# ---------------------------------------------------------------------------
def to_hex(values):
    """Nested lists or arrays of numbers -> nested lists of float.hex."""
    array = np.asarray(values, dtype=float)
    return np.vectorize(lambda v: float(v).hex(), otypes=[object])(
        array).tolist()


def type_names(values):
    return [type(v).__name__ for v in values]
