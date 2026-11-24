"""Tests of analysis.py with the fake Orekit 13 / orekit-jpype (no JVM).

The fake NumericalPropagator returns two-body Kepler states of the initial
orbit, so an unperturbed constellation keeps its orbits exactly. All the
designs are synthetic.
"""
import math

import numpy as np
import pytest

from fakes.fake_orekit import (
    install_fake_orekit,
    JException,
    PVCoordinates,
    SpacecraftState,
    Vector3D,
)

import config
import analysis
import dop
import dv

# a: 12000 km, e: 0.05, i: 55 deg, aop: 30 deg, s: 4, p: 6,
# f_fraction: 0.5. Every surface point sees 4 or more satellites
DESIGN = [12000.0, 0.05, 55.0, 30.0, 4, 6, 0.5]
N_SATS = 24
STEP = 900.0
POINTS = 60


@pytest.fixture
def world(monkeypatch, tmp_path):
    """Fake Orekit, synthetic data files and a short simulation."""
    archive = tmp_path / "orekit-data.zip"
    archive.write_bytes(b"synthetic")
    gravity = tmp_path / "gravity"
    gravity.mkdir()
    (gravity / "grgm1200a_deg10.gfc").write_text("synthetic\n")
    monkeypatch.setattr(config.settings.orekit, "data_file", str(archive))
    monkeypatch.setattr(config.settings.gravity, "data_dir", str(gravity))
    # 6 hours keeps the pure Python fake fast
    monkeypatch.setattr(config.settings.simulation, "duration", 6 * 3600.0)
    return install_fake_orekit(monkeypatch)


def record_compute_dop(monkeypatch):
    """Wraps dop.dop_series and returns one record for each sample date."""
    calls = []
    original = dop.dop_series

    def wrapper(series, station_pos, station_enu, min_elevation):
        result = original(series, station_pos, station_enu, min_elevation)
        for k in range(len(series)):
            calls.append({
                "sat_pos": np.array(series[k]),
                "station_pos": station_pos,
                "min_elevation": min_elevation,
                "n_visible": np.array(result[2][k]),
            })
        return result

    monkeypatch.setattr(analysis.dop, "dop_series", wrapper)
    return calls


def test_result_shape_and_types(world):
    result = analysis.constellationAnalysis(DESIGN, STEP, POINTS)

    assert len(result) == 4
    gdop, hdop, meanDv, t = result
    assert t == N_SATS
    assert isinstance(t, int)
    for value in (gdop, hdop, meanDv):
        assert isinstance(value, float)
        assert math.isfinite(value)
    # 3 sigma values of DOP are always positive, never 0 (F3)
    assert gdop > 0 and hdop > 0
    # full coverage: no penalty in the statistics
    assert gdop < config.settings.constraints.max_gdop
    # HDOP <= GDOP for each sample, so also for the statistic
    assert hdop <= gdop


def test_samples_at_step_size_from_initial_date(world, monkeypatch):
    calls = record_compute_dop(monkeypatch)
    analysis.constellationAnalysis(DESIGN, STEP, POINTS)

    expected = np.arange(0.0, config.settings.simulation.duration, STEP)
    # one DOP record per sample date, with every point at once: there is
    # no Python loop over the surface points (P1, P4)
    assert len(calls) == len(expected)
    for call in calls:
        assert call["station_pos"].shape == (POINTS, 3)
        assert call["sat_pos"].shape == (N_SATS, 3)

    # every satellite's ephemeris is read at the dates initialDate + k * step
    props = world.instances("NumericalPropagator")
    assert len(props) == N_SATS
    start = world.instances("KeplerianOrbit")[0].date.seconds
    reads = world.calls_to("Ephemeris.propagate")
    assert len(reads) == N_SATS * len(expected)
    seconds = sorted(set(round(c.args[0].seconds - start, 6) for c in reads))
    np.testing.assert_allclose(seconds, expected)
    # the run (6 h) is shorter than one chunk, so each propagator is
    # propagated once, to the last sample date, and the integrator does not
    # stop at each sample date
    targets = [round(c.args[0].seconds - start, 6)
               for c in world.calls_to("NumericalPropagator.propagate")]
    assert targets == [expected[-1]] * N_SATS


def chunk_targets(world):
    """(satellite index, target seconds) of every NumericalPropagator call."""
    props = world.instances("NumericalPropagator")
    start = world.instances("KeplerianOrbit")[0].date.seconds
    order = []
    for call in world.calls:
        if call.name == "NumericalPropagator.propagate":
            order.append(round(call.args[0].seconds - start, 6))
    return props, order


def test_propagation_is_date_major_in_chunks(world, monkeypatch):
    monkeypatch.setattr(config.settings.simulation, "propagation_chunk_samples", 8)
    record = []

    def hook(propagator, date):
        record.append(propagator)
        state = propagator.getInitialState()
        dt = date.durationFrom(state.getDate())
        return SpacecraftState(state.getOrbit().shiftedBy(dt))

    world.propagate_hook = hook
    result = analysis.constellationAnalysis(DESIGN, STEP, POINTS)
    assert result[3] == N_SATS
    props, targets = chunk_targets(world)
    # 24 samples in chunks of 8: every satellite goes to the last date of
    # chunk 1 before any satellite starts chunk 2
    ends = [7 * STEP, 15 * STEP, 23 * STEP]
    assert targets == [t for t in ends for _ in range(N_SATS)]
    reads = world.calls_to("Ephemeris.propagate")
    assert len(reads) == 24 * N_SATS


def test_chunked_states_equal_unchunked_states(world, monkeypatch):
    # the states at the sample dates do not depend on the chunk length
    def states(chunk):
        moon_ = analysis.moon()
        from org.orekit.time import AbsoluteDate, TimeScalesFactory
        from constellation import constellation
        from propagator import satellite
        date = AbsoluteDate(2021, 1, 1, 23, 30, 0.0,
                            TimeScalesFactory.getUTC())
        c = constellation(DESIGN, moon_, date)
        sats = [satellite(o, moon_, 250.0, object()) for o in c.initialOrbit]
        dates = [date.shiftedBy(t) for t in np.arange(0.0, 6 * 3600.0, STEP)]
        return analysis.propagateConstellation(
            sats, dates, moon_.inertialFrame, moon_.bodyFrame,
            moon_.eqRadius, chunk)

    analysis.orekit_setup.init_orekit()
    one = states(1000)
    small = states(5)
    assert not one.failed and not small.failed
    np.testing.assert_allclose(small.inertialPos, one.inertialPos, rtol=1e-12)
    np.testing.assert_allclose(small.inertialVel, one.inertialVel, rtol=1e-12)
    np.testing.assert_allclose(small.bodyPos, one.bodyPos, rtol=1e-12)


def test_crash_stops_the_design_early(world, monkeypatch):
    # satellite 2 goes below the surface in the first chunk: no satellite
    # after it in that chunk and no later chunk is propagated
    monkeypatch.setattr(config.settings.simulation, "propagation_chunk_samples", 8)
    props = []

    def hook(propagator, date):
        if propagator not in props:
            props.append(propagator)
        state = propagator.getInitialState()
        dt = date.durationFrom(state.getDate())
        orbit = state.getOrbit().shiftedBy(dt)
        if props.index(propagator) == 2 and dt > 3600.0:
            orbit.a = 1000.0e3
            orbit.e = 0.0
        return SpacecraftState(orbit)

    world.propagate_hook = hook
    result = analysis.constellationAnalysis(DESIGN, STEP, POINTS)
    assert result == [config.settings.constraints.penalty] * 4
    _, targets = chunk_targets(world)
    assert targets == [7 * STEP] * 3


def test_crash_detector_stop_gives_penalty(world, monkeypatch):
    # a propagation that ends before its target was stopped by the crash
    # detector (see orekit_setup.make_crash_detector)
    monkeypatch.setattr(config.settings.simulation, "propagation_chunk_samples", 8)

    def hook(propagator, date):
        state = propagator.getInitialState()
        dt = date.durationFrom(state.getDate())
        return SpacecraftState(state.getOrbit().shiftedBy(dt - 60.0))

    world.propagate_hook = hook
    result = analysis.constellationAnalysis(DESIGN, STEP, POINTS)
    assert result == [config.settings.constraints.penalty] * 4
    # the first satellite stopped, so nothing else was propagated
    _, targets = chunk_targets(world)
    assert targets == [7 * STEP]
    assert world.calls_to("Ephemeris.propagate") == []


def test_crash_detector_reason():
    class Date(object):
        def __init__(self, t):
            self.t = t

        def durationFrom(self, other):
            return self.t - other.t

    class State(object):
        def getDate(self):
            return Date(5.0)

    class Propagator(object):
        def propagate(self, date):
            return State()

    class Sat(object):
        propagator = Propagator()

    states = analysis.propagateConstellation([Sat()], [Date(0.0), Date(10.0)],
                                             None, None, 1.0)
    assert states.failed is True
    assert "satellite 0 went below the lunar surface" in states.reason


def test_body_rotations_from_static_transforms(world):
    analysis.orekit_setup.init_orekit()
    angle = {}

    def rotate(pv, source, target, date):
        a = 0.1 * angle.setdefault(date, len(angle) + 1)
        c, s = math.cos(a), math.sin(a)
        p = pv.getPosition()
        return PVCoordinates(Vector3D(c * p.x - s * p.y, s * p.x + c * p.y,
                                      p.z), pv.getVelocity())

    world.frame_transform_hook = rotate
    moon_ = analysis.moon()
    from org.orekit.time import AbsoluteDate
    dates = [AbsoluteDate(seconds=t) for t in (0.0, 900.0, 1800.0)]
    R = analysis.bodyRotations(moon_.inertialFrame, moon_.bodyFrame, dates)
    assert R.shape == (3, 3, 3)
    for k in range(3):
        a = 0.1 * (k + 1)
        expected = [[math.cos(a), -math.sin(a), 0.0],
                    [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]]
        np.testing.assert_allclose(R[k], expected, atol=1e-15)
    assert len(world.calls_to("Frame.getStaticTransformTo")) == 3


def test_elevation_mask_changes_visibility(world, monkeypatch):
    calls = record_compute_dop(monkeypatch)

    monkeypatch.setattr(config.settings.simulation, "min_elevation_deg", 0.0)
    result0 = analysis.constellationAnalysis(DESIGN, STEP, POINTS)
    visible0 = sum(int(c["n_visible"].sum()) for c in calls)
    assert all(c["min_elevation"] == 0.0 for c in calls)

    del calls[:]
    monkeypatch.setattr(config.settings.simulation, "min_elevation_deg", 10.0)
    result10 = analysis.constellationAnalysis(DESIGN, STEP, POINTS)
    visible10 = sum(int(c["n_visible"].sum()) for c in calls)
    assert all(c["min_elevation"] == pytest.approx(math.radians(10.0))
               for c in calls)

    # the mask is really applied (F2): fewer satellites are visible and
    # the DOP gets worse
    assert visible10 < visible0
    assert result10[0] > result0[0]
    assert result10[1] > result0[1]


def test_dop_uses_body_frame_positions(world, monkeypatch):
    # the fake body frame turns about z at the lunar rotation rate
    rate = 2.0 * math.pi / (27.321661 * 86400.0)
    start = {}

    def rotate(pv, source, target, date):
        t = date.seconds - start.setdefault("t0", date.seconds)
        c, s = math.cos(-rate * t), math.sin(-rate * t)
        p = pv.getPosition()
        return PVCoordinates(
            Vector3D(c * p.x - s * p.y, s * p.x + c * p.y, p.z),
            pv.getVelocity())

    world.frame_transform_hook = rotate
    # long enough for a visible rotation
    monkeypatch.setattr(config.settings.simulation, "duration", 2 * 86400.0)
    calls = record_compute_dop(monkeypatch)
    analysis.constellationAnalysis(DESIGN, 3600.0, POINTS)

    orbits = world.instances("KeplerianOrbit")
    for k in (0, len(calls) - 1):
        t = k * 3600.0
        c, s = math.cos(-rate * t), math.sin(-rate * t)
        for j, orbit in enumerate(orbits):
            p = orbit.shiftedBy(t).getPVCoordinates().getPosition()
            expected = (c * p.x - s * p.y, s * p.x + c * p.y, p.z)
            np.testing.assert_allclose(calls[k]["sat_pos"][j], expected,
                                       rtol=1e-12)


def test_penalty_on_propagation_error(world):
    world.propagate_error = JException("integration failed")
    result = analysis.constellationAnalysis(DESIGN, STEP, POINTS)
    assert result == [config.settings.constraints.penalty] * 4


def test_penalty_on_late_propagation_error_of_one_satellite(world):
    props = []

    def hook(propagator, date):
        if propagator not in props:
            props.append(propagator)
        state = propagator.getInitialState()
        dt = date.durationFrom(state.getDate())
        if props.index(propagator) == 5 and dt > 3 * 3600.0:
            raise JException("step size too small")
        return SpacecraftState(state.getOrbit().shiftedBy(dt))

    world.propagate_hook = hook
    result = analysis.constellationAnalysis(DESIGN, STEP, POINTS)
    assert result == [config.settings.constraints.penalty] * 4


def test_penalty_on_crash_below_surface(world):
    # semi-major axis 1500 km is inside the Moon (radius 1737.4 km)
    design = [1500.0, 0.0, 30.0, 0.0, 3, 3, 0.0]
    result = analysis.constellationAnalysis(design, STEP, POINTS)
    assert result == [config.settings.constraints.penalty] * 4


def test_penalty_on_crash_during_run(world):
    # periapsis 2000 km at the start; the fake drops the orbit after 3 h
    def hook(propagator, date):
        state = propagator.getInitialState()
        dt = date.durationFrom(state.getDate())
        orbit = state.getOrbit().shiftedBy(dt)
        if dt > 3 * 3600.0:
            orbit.a = 1000.0e3
            orbit.e = 0.0
        return SpacecraftState(orbit)

    world.propagate_hook = hook
    result = analysis.constellationAnalysis(
        [2000.0, 0.0, 30.0, 0.0, 3, 3, 0.0], STEP, POINTS)
    assert result == [config.settings.constraints.penalty] * 4


def test_failure_flag_is_explicit():
    """propagateConstellation() reports failure with a flag (M6)."""

    class BadPropagator:
        def propagate(self, date):
            raise RuntimeError("boom")

    class Sat:
        propagator = BadPropagator()

    states = analysis.propagateConstellation([Sat()], [0.0], None, None, 1.0)
    assert states.failed is True
    assert "boom" in states.reason


def test_dv_is_zero_for_unperturbed_two_body_orbits(world, monkeypatch):
    # four days: about three orbital periods (about 33 h at a = 12000 km),
    # so the start and end averaging windows do not overlap
    monkeypatch.setattr(config.settings.simulation, "duration", 4 * 86400.0)
    result = analysis.constellationAnalysis(DESIGN, STEP, POINTS)
    assert result[2] == pytest.approx(0.0, abs=1e-9)


def linear_raan_drift_hook(world, total_shift, span):
    """Fake propagation whose RAAN drifts at a constant rate.

    The RAAN changes by total_shift (rad) over span seconds. The other
    elements stay at their initial values (two-body motion).
    """
    def hook(propagator, date):
        state = propagator.getInitialState()
        dt = date.durationFrom(state.getDate())
        orbit = state.getOrbit().shiftedBy(dt)
        orbit.raan = orbit.raan + total_shift * dt / span
        return SpacecraftState(orbit)

    world.propagate_hook = hook


def expected_raan_drift_dv(mu, a, inc, shift):
    """Delta v (km/s) of a pure plane change after a RAAN change of shift,
    for a circular orbit of radius a and inclination inc."""
    angle = math.acos(
        math.cos(inc)**2 + math.sin(inc)**2 * math.cos(shift))
    v = math.sqrt(mu / a)
    return 2.0 * v * math.sin(angle / 2.0) / 1000.0


def test_dv_sees_a_raan_change(world, monkeypatch):
    """A pure RAAN drift costs delta v (the old |i2 - i1| model gave 0)."""
    monkeypatch.setattr(config.settings.simulation, "duration", 2 * 86400.0)
    shift = math.radians(1.0)
    # the last sample is one step before DURATION
    span = config.settings.simulation.duration - STEP
    linear_raan_drift_hook(world, shift, span)
    design = [6000.0, 0.0, 55.0, 0.0, 3, 3, 0.0]
    result = analysis.constellationAnalysis(design, STEP, POINTS)

    mu = world.instances("KeplerianOrbit")[0].mu
    expected = expected_raan_drift_dv(mu, 6000.0e3, math.radians(55.0), shift)
    # the whole drift from the first to the last sample is seen, although
    # the averaging windows (one period, about 11.6 h) are centred inside
    # the run
    assert result[2] == pytest.approx(expected, rel=1e-4)
    assert result[2] > 0.01


def test_dv_not_zero_when_period_longer_than_run(world):
    """R-dv-1: a period longer than the run gave two identical windows and
    a delta v of exactly 0. The default world runs for 6 hours, and the
    period of DESIGN (a = 12000 km) is about 33 hours."""
    shift = math.radians(0.2)
    span = config.settings.simulation.duration - STEP
    linear_raan_drift_hook(world, shift, span)
    design = [12000.0, 0.0, 55.0, 0.0, 3, 3, 0.0]
    result = analysis.constellationAnalysis(design, STEP, POINTS)

    mu = world.instances("KeplerianOrbit")[0].mu
    assert 2 * math.pi * math.sqrt((12000.0e3)**3 / mu) > config.settings.simulation.duration
    expected = expected_raan_drift_dv(mu, 12000.0e3, math.radians(55.0),
                                      shift)
    assert result[2] > 0.0
    assert result[2] == pytest.approx(expected, rel=1e-4)


# synthetic circular orbit whose plane is given by inclination inc(t) and
# RAAN raan(t), with radius radius(t); all are arrays over the times. The
# velocity is the circular velocity in the current plane, so the
# osculating elements are exactly a = radius, e = 0 and the given plane
def circular_states(times, radius, inc, raan, mu):
    radius = np.broadcast_to(radius, times.shape)
    inc = np.broadcast_to(inc, times.shape)
    raan = np.broadcast_to(raan, times.shape)
    n = np.sqrt(mu / radius**3)
    u = n * times
    node = np.stack([np.cos(raan), np.sin(raan), np.zeros_like(raan)], -1)
    # in-plane unit vector 90 deg after the node
    side = np.stack([-np.sin(raan) * np.cos(inc),
                     np.cos(raan) * np.cos(inc), np.sin(inc)], -1)
    pos = radius[:, None] * (np.cos(u)[:, None] * node +
                             np.sin(u)[:, None] * side)
    speed = np.sqrt(mu / radius)
    vel = speed[:, None] * (-np.sin(u)[:, None] * node +
                            np.cos(u)[:, None] * side)
    return pos, vel


@pytest.mark.parametrize("a_km", [5000.0, 10000.0, 20000.0, 30000.0,
                                  35700.0, 40000.0, 50000.0])
def test_station_keeping_dv_sees_the_whole_drift_for_every_a(a_km):
    """R-phys-1 / R-tests-1: a constant RAAN drift gives the same plane
    change for every a in the optimiser bounds (5000 to 50000 km), over the
    full 14 day run. Before, the drift was measured over (run - period)
    only, so 50000 km (period 11.6 days) kept only 17 % of it."""
    mu = 4.9028e12
    a = a_km * 1e3
    inc = math.radians(45.0)
    times = np.arange(0.0, config.settings.simulation.duration, config.settings.simulation.step_size)
    span = times[-1] - times[0]
    # 1 deg of RAAN over the span from the first to the last sample
    shift = math.radians(1.0)
    raan = shift * times / span
    pos, vel = circular_states(times, a, inc, raan, mu)
    period = 2 * math.pi * math.sqrt(a**3 / mu)

    result = analysis.stationKeepingDv(times, pos[:, None], vel[:, None],
                                       np.array([period]), mu)
    expected = expected_raan_drift_dv(mu, a, inc, shift)
    assert result[0] == pytest.approx(expected, rel=1e-4)


def test_station_keeping_dv_ignores_short_period_oscillation():
    """R-tests-2: a and the inclination oscillate at the orbital period
    with no secular drift, so the mean elements do not change and the
    delta v is 0. Elements at two single instants (the old method) give a
    large delta v here."""
    mu = 4.9028e12
    step = 900.0
    period = 40 * step
    # 5.3 periods, so the first and the last sample have different phases
    times = np.arange(0, 5 * 40 + 13) * step
    phase = 2 * np.pi * times / period
    a0 = (mu * (period / (2 * np.pi))**2)**(1.0 / 3.0)
    radius = a0 * (1 + 1e-3 * np.sin(phase))
    inc = math.radians(50.0) + 0.01 * np.sin(phase)
    pos, vel = circular_states(times, radius, inc, 0.0, mu)

    result = analysis.stationKeepingDv(times, pos[:, None], vel[:, None],
                                       np.array([period]), mu)
    assert result[0] == pytest.approx(0.0, abs=1e-9)

    # check that the test can see the difference: the osculating elements
    # at the first and the last sample give a large delta v
    a, e, _, h = dv.osculating_elements(pos, vel, mu)
    instant = dv.calc_dv(a[0], e[0], h[0], a[-1], e[-1], h[-1], mu)
    assert float(instant) > 0.005


def test_station_keeping_dv_uses_mean_elements_per_satellite():
    """stationKeepingDv() with synthetic circular orbits of two satellites."""
    mu = 4.9e12
    a = np.array([6.0e6, 7.0e6])
    periods = 2 * np.pi * np.sqrt(a**3 / mu)
    times = np.arange(0.0, 4 * periods.max(), 300.0)
    n = np.sqrt(mu / a**3)
    pos = np.zeros((len(times), 2, 3))
    vel = np.zeros((len(times), 2, 3))
    for j in range(2):
        angle = n[j] * times
        pos[:, j, 0] = a[j] * np.cos(angle)
        pos[:, j, 1] = a[j] * np.sin(angle)
        vel[:, j, 0] = -a[j] * n[j] * np.sin(angle)
        vel[:, j, 1] = a[j] * n[j] * np.cos(angle)

    result = analysis.stationKeepingDv(times, pos, vel, periods, mu)
    assert result.shape == (2, )
    np.testing.assert_allclose(result, 0.0, atol=1e-9)


def test_nan_dv_gets_penalty(world, monkeypatch):
    monkeypatch.setattr(
        analysis.dv, "calc_dv",
        lambda *args: np.array([np.nan] + [0.0] * (N_SATS - 1)))
    result = analysis.constellationAnalysis(DESIGN, STEP, POINTS)
    assert result[2] == pytest.approx(config.settings.constraints.penalty / N_SATS)


def test_gravity_field_loaded_once_and_shared(world):
    analysis.constellationAnalysis(DESIGN, STEP, POINTS)
    analysis.constellationAnalysis(DESIGN, STEP, POINTS)

    # read once per process (P2), with the lunar ICGEM reader (F1)
    assert world.provider_loads == 1
    readers = world.gravity_readers
    assert len(readers) == 1
    assert readers[0].supportedNames == config.settings.gravity.file_pattern
    models = world.instances("HolmesFeatherstoneAttractionModel")
    assert len(models) == 2 * N_SATS
    assert len(set(id(m.provider) for m in models)) == 1
    # the adaptive integrator, not the old fixed step one (F4)
    assert world.instances("ClassicalRungeKuttaIntegrator") == []
    assert len(world.instances("DormandPrince853Integrator")) == 2 * N_SATS


def test_jvm_started_once(world):
    analysis.constellationAnalysis(DESIGN, STEP, POINTS)
    analysis.constellationAnalysis(DESIGN, STEP, POINTS)
    calls = world.calls_to("orekit_jpype.initVM")
    assert len(calls) == 1
    assert calls[0].kwargs == {
        "vmargs": "--enable-native-access=ALL-UNNAMED,-Xmx%s" % config.settings.orekit.jvm_max_heap
    }
    # the main thread was attached when the JVM started
    assert world.jpype_attached


def test_settings_used_for_mass_and_stations(world, monkeypatch):
    monkeypatch.setattr(config.settings.satellite, "mass", 123.0)
    analysis.constellationAnalysis(DESIGN, STEP, POINTS)
    masses = set(s.mass for s in world.instances("SpacecraftState")
                 if s.args[1:] == (123.0, ))
    assert masses == {123.0}


def test_import_does_not_start_jvm():
    import subprocess
    import sys
    import os

    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    # neither JPype nor orekit-jpype nor a Java package is imported
    code = ("import sys; import analysis; "
            "print(any(m.split('.')[0] in ('jpype', 'orekit_jpype', 'jdk4py')"
            " or m.startswith(('org.', 'java.')) for m in sys.modules))")
    output = subprocess.check_output([sys.executable, "-c", code], cwd=repo)
    assert output.strip() == b"False"


def test_orekit_13_state_has_no_element_getters(world):
    # the fake SpacecraftState of Orekit 13 has no getA(), as the real one,
    # so every run of constellationAnalysis() above shows that the
    # semi-major axis is read with getOrbit().getA()
    from org.orekit.propagation import SpacecraftState as State
    assert State is SpacecraftState
    for name in ("getA", "getE", "getI", "getMu", "getKeplerianPeriod"):
        assert not hasattr(State, name)
    result = analysis.constellationAnalysis(DESIGN, STEP, POINTS)
    assert result[3] == N_SATS
