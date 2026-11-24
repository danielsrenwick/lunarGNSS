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
    monkeypatch.setattr(config.settings.simulation, "duration_days", 0.25)  # 6 h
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
    monkeypatch.setattr(config.settings.simulation, "duration_days", 2.0)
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


def test_penalty_on_crash_below_surface(world):
    # semi-major axis 1500 km is inside the Moon (radius 1737.4 km)
    design = [1500.0, 0.0, 30.0, 0.0, 3, 3, 0.0]
    result = analysis.constellationAnalysis(design, STEP, POINTS)
    assert result == [config.settings.constraints.penalty] * 4


def test_dv_is_zero_for_unperturbed_two_body_orbits(world, monkeypatch):
    # four days: about three orbital periods (about 33 h at a = 12000 km),
    # so the fit of the elements has the orbital harmonics
    monkeypatch.setattr(config.settings.simulation, "duration_days", 4.0)
    result = analysis.constellationAnalysis(DESIGN, STEP, POINTS)
    assert result[2] == pytest.approx(0.0, abs=1e-9)


def linear_raan_drift_hook(world, total_shift, span, plane_factor=None):
    """Fake propagation whose RAAN drifts at a constant rate.

    The RAAN changes by total_shift (rad) over span seconds, times
    plane_factor(initial RAAN) if it is given. The other elements stay at
    their initial values (two-body motion).
    """
    def hook(propagator, date):
        state = propagator.getInitialState()
        dt = date.durationFrom(state.getDate())
        orbit = state.getOrbit().shiftedBy(dt)
        factor = 1.0 if plane_factor is None else plane_factor(orbit.raan)
        orbit.raan = orbit.raan + factor * total_shift * dt / span
        return SpacecraftState(orbit)

    world.propagate_hook = hook


def opposite_planes(raan):
    """For 3 planes (RAAN 0, 120 and 240 deg): 0, +1 and -1. The planes
    at 120 and 240 deg drift in opposite directions, so the common turn
    about the pole is 0 and every drift is relative to the others."""
    return float(round(math.sin(raan) / math.sin(2 * math.pi / 3)))


def expected_raan_drift_dv(mu, a, inc, shift):
    """Delta v (km/s) of a pure plane change after a RAAN change of shift,
    for a circular orbit of radius a and inclination inc."""
    angle = math.acos(
        math.cos(inc)**2 + math.sin(inc)**2 * math.cos(shift))
    v = math.sqrt(mu / a)
    return 2.0 * v * math.sin(angle / 2.0) / 1000.0


def expected_raan_phase_dv(a, inc, shift, span):
    """Delta v (km/s) to remove the phase error shift cos(inc) that a RAAN
    change of shift gives along the orbit (dv.phase_dv)."""
    return (2.0 / 3.0) * a * abs(shift * math.cos(inc)) / span / 1000.0


def test_dv_sees_a_raan_change(world, monkeypatch):
    """A RAAN drift of one plane relative to the others costs delta v (the
    old |i2 - i1| model gave 0). Planes 2 and 3 of 3 drift in opposite
    directions; plane 1 does not drift."""
    monkeypatch.setattr(config.settings.simulation, "duration_days", 2.0)
    shift = math.radians(1.0)
    # the last sample is one step before DURATION
    span = config.settings.simulation.duration - STEP
    linear_raan_drift_hook(world, shift, span, opposite_planes)
    design = [6000.0, 0.0, 55.0, 0.0, 3, 3, 0.0]
    result = analysis.constellationAnalysis(design, STEP, POINTS)

    mu = world.instances("KeplerianOrbit")[0].mu
    inc = math.radians(55.0)
    # 6 of the 9 satellites pay the plane change and the phase error
    expected = (6.0 / 9.0) * (
        expected_raan_drift_dv(mu, 6000.0e3, inc, shift) +
        expected_raan_phase_dv(6000.0e3, inc, shift, span))
    # the whole drift from the first to the last sample is seen: the fit
    # over all the samples gives the elements at the first and the last
    # sample time. The objective is this correction as a rate per year
    assert result[2] == pytest.approx(expected * dv.YEAR / span, rel=1e-4)
    assert result[2] > 0.005 * dv.YEAR / span


def test_dv_of_a_common_raan_change_is_zero(world, monkeypatch):
    """All the planes drift together about the pole: the Walker pattern
    stays the same, so no delta v is needed."""
    monkeypatch.setattr(config.settings.simulation, "duration_days", 2.0)
    span = config.settings.simulation.duration - STEP
    linear_raan_drift_hook(world, math.radians(1.0), span)
    design = [6000.0, 0.0, 55.0, 0.0, 3, 3, 0.0]
    result = analysis.constellationAnalysis(design, STEP, POINTS)
    assert result[2] == pytest.approx(0.0, abs=1e-9)


def test_dv_not_zero_when_period_longer_than_run(world):
    """R-dv-1: a period longer than the run gave two identical windows and
    a delta v of exactly 0 (with the old window means). The default world
    runs for 6 hours, and the period of DESIGN (a = 12000 km) is about 33
    hours: the fit has no orbital harmonic and still sees the drift."""
    shift = math.radians(0.2)
    span = config.settings.simulation.duration - STEP
    linear_raan_drift_hook(world, shift, span, opposite_planes)
    design = [12000.0, 0.0, 55.0, 0.0, 3, 3, 0.0]
    result = analysis.constellationAnalysis(design, STEP, POINTS)

    mu = world.instances("KeplerianOrbit")[0].mu
    assert 2 * math.pi * math.sqrt((12000.0e3)**3 / mu) > config.settings.simulation.duration
    inc = math.radians(55.0)
    expected = (6.0 / 9.0) * (
        expected_raan_drift_dv(mu, 12000.0e3, inc, shift) +
        expected_raan_phase_dv(12000.0e3, inc, shift, span))
    assert result[2] > 0.0
    assert result[2] == pytest.approx(expected * dv.YEAR / span, rel=1e-4)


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
    only, so 50000 km (period 11.6 days) kept only 17 % of it.
    One satellite of three drifts. To turn all three about the pole would
    cost the other two the turn, so the cheapest common turn is 0 and the
    drifting satellite pays the plane change. The phase error along the
    orbits is shift cos(inc) for it; 2/3 of this is relative to the mean,
    and the two others have 1/3 each."""
    mu = 4.9028e12
    a = a_km * 1e3
    inc = math.radians(45.0)
    times = np.arange(0.0, config.settings.simulation.duration, config.settings.simulation.step_size)
    span = times[-1] - times[0]
    # 1 deg of RAAN over the span from the first to the last sample
    shift = math.radians(1.0)
    raan = shift * times / span
    states = [circular_states(times, a, inc, node, mu)
              for node in (raan, 2 * math.pi / 3, 4 * math.pi / 3)]
    pos = np.stack([p for p, _ in states], 1)
    vel = np.stack([v for _, v in states], 1)
    period = 2 * math.pi * math.sqrt(a**3 / mu)
    periods = np.array([period] * 3)

    result = dv.correction_dv(
        times, pos, vel, periods, mu,
        config.settings.delta_v.harmonics)
    expected = (expected_raan_drift_dv(mu, a, inc, shift) +
                expected_raan_phase_dv(a, inc, shift * 2 / 3, span))
    others = expected_raan_phase_dv(a, inc, shift / 3, span)
    assert result == pytest.approx([expected, others, others], rel=1e-4)
    # the objective is the same correction as a rate per year
    rate = dv.station_keeping_dv(
        times, pos, vel, periods, mu,
        config.settings.delta_v.harmonics)
    assert rate[0] == pytest.approx(expected * dv.YEAR / span, rel=1e-4)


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

    result = dv.station_keeping_dv(
        times, pos[:, None], vel[:, None], np.array([period]), mu,
        config.settings.delta_v.harmonics)
    assert result[0] == pytest.approx(0.0, abs=1e-9)

    # check that the test can see the difference: the osculating elements
    # at the first and the last sample give a large delta v
    a, e, _, h = dv.osculating_elements(pos, vel, mu)
    instant = dv.calc_dv(a[0], e[0], h[0], a[-1], e[-1], h[-1], mu)
    assert float(instant) > 0.005


def test_station_keeping_dv_uses_mean_elements_per_satellite():
    """station_keeping_dv() with synthetic circular orbits of two satellites."""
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

    result = dv.station_keeping_dv(times, pos, vel, periods, mu,
                                   config.settings.delta_v.harmonics)
    assert result.shape == (2, )
    np.testing.assert_allclose(result, 0.0, atol=1e-9)


def test_nan_dv_gets_penalty(world, monkeypatch):
    monkeypatch.setattr(
        analysis.dv, "calc_dv",
        lambda *args, **kwargs: np.array([np.nan] + [0.0] * (N_SATS - 1)))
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


# ---------------------------------------------------------------------------
# explicit parameters: the kernels get the settings as arguments, and
# constellationAnalysis() reads the settings once and passes them down
# ---------------------------------------------------------------------------
def test_constellation_analysis_passes_the_settings_down(world, monkeypatch):
    # each value comes from the settings, once, and reaches the step that
    # uses it as an argument: build_tracks -> propagate_constellation ->
    # measure
    import orekit_tracks
    import simulation
    s = config.settings
    monkeypatch.setattr(s.simulation, "propagation_chunk_samples", 5)
    monkeypatch.setattr(s.simulation, "min_elevation_deg", 7.5)
    monkeypatch.setattr(s.constraints, "penalty", 2.5e6)
    monkeypatch.setattr(s.delta_v, "harmonics", 3)
    monkeypatch.setattr(s.moon, "flattening", 0.0015)
    monkeypatch.setattr(s.satellite, "mass", 321.0)
    monkeypatch.setattr(s.satellite, "srp_area", 2.5)
    monkeypatch.setattr(s.satellite, "srp_cr", 1.4)
    monkeypatch.setattr(s.satellite, "srp", False)
    seen = {}

    def spy(module, name):
        function = getattr(module, name)

        def wrapper(*args, **kwargs):
            seen.setdefault(name, []).append((args, kwargs))
            return function(*args, **kwargs)
        monkeypatch.setattr(module, name, wrapper)

    spy(analysis, "moon")
    spy(orekit_tracks, "build_tracks")
    spy(orekit_tracks, "satellite")
    spy(simulation, "propagate_constellation")
    spy(simulation, "measure")
    init_calls, gravity_calls = [], []
    init, gravity = (analysis.orekit_setup.init_orekit,
                     analysis.orekit_setup.moon_gravity_provider)
    monkeypatch.setattr(
        analysis.orekit_setup, "init_orekit",
        lambda *a, **k: (init_calls.append((a, k)), init(*a, **k))[1])
    monkeypatch.setattr(
        analysis.orekit_setup, "moon_gravity_provider",
        lambda *a, **k: (gravity_calls.append((a, k)), gravity(*a, **k))[1])

    result = analysis.constellationAnalysis(DESIGN, STEP, POINTS)
    assert result[3] == N_SATS

    assert init_calls[0] == ((s.orekit.jvm_max_heap, ), {
        "data_file": s.orekit.data_file,
        "gravity_dir": s.gravity.data_dir,
        "file_pattern": s.gravity.file_pattern})
    # the only other call is the guard in moon_gravity_provider(), which
    # finds Orekit started and reads no setting
    assert init_calls[1:] == [((), {})]
    assert gravity_calls == [((s.gravity.degree, s.gravity.order,
                               s.gravity.file_pattern), {})]
    assert seen["moon"] == [((0.0015, ), {})]

    (args, kwargs), = seen["build_tracks"]
    Moon = args[1]
    assert len(args[0]) == N_SATS and args[4] == 321.0
    np.testing.assert_array_equal(
        args[3], np.arange(0.0, s.simulation.duration, STEP))
    assert kwargs == {"integrator": s.integrator, "srpArea": 2.5,
                      "srpCr": 1.4, "events": s.events, "srp": False}
    assert len(seen["satellite"]) == N_SATS

    (args, kwargs), = seen["propagate_constellation"]
    assert args[1] == len(args[2].dates) == 24
    assert args[3] == float(Moon.eqRadius) and args[4] == 5

    (args, kwargs), = seen["measure"]
    assert args[3] is Moon and args[4] == Moon.mu and args[5] == N_SATS
    np.testing.assert_array_equal(args[1], [12000.0e3] * N_SATS)
    assert kwargs == {"min_elevation": math.radians(7.5),
                      "penalty": 2.5e6, "harmonics": 3}


def test_failed_propagation_is_not_scored(world, monkeypatch):
    import simulation
    monkeypatch.setattr(config.settings.constraints, "penalty", 9.0e5)
    monkeypatch.setattr(simulation, "measure", lambda *a, **k: pytest.fail(
        "measure() was called for a failed propagation"))
    world.propagate_error = JException("integration failed")
    assert analysis.constellationAnalysis(DESIGN, STEP, POINTS) == [9.0e5] * 4


def test_design_evaluation_records_a_failed_propagation(world):
    import evaluation
    world.propagate_error = JException("integration failed")
    result = analysis.designEvaluation(DESIGN, STEP, POINTS)
    assert result.outcome == evaluation.Outcome.PROPAGATION_FAILED
    assert result.reason == "orekit_error" and result.t == N_SATS
    assert result.message == "JException: integration failed"
    # the first satellite failed in the first chunk
    assert (result.failed_sat, result.completed_fraction) == (0, 0.0)
    assert result.fail_index >= 0
    assert len(result.min_radius) == N_SATS


def test_design_evaluation_records_a_completed_design(world):
    import evaluation
    result = analysis.designEvaluation(DESIGN, STEP, POINTS)
    assert result.outcome in (evaluation.Outcome.OK,
                              evaluation.Outcome.PARTIAL)
    assert result.t == N_SATS and len(result.dv) == N_SATS
    assert evaluation.legacy_values(
        result, config.settings.constraints.penalty) == (
            analysis.constellationAnalysis(DESIGN, STEP, POINTS))
    # the Kepler orbits of the fake (a = 12000 km, e = 0.05) stay between
    # the periapsis and the apoapsis radius
    low, high = np.array(result.min_radius), np.array(result.max_radius)
    assert np.all(low >= 12000.0e3 * 0.95 * (1 - 1e-12))
    assert np.all(high <= 12000.0e3 * 1.05 * (1 + 1e-12))
    assert np.all(low < high)
    assert result.completed_fraction == 1.0


def test_a_python_error_in_the_simulation_is_not_caught(world, monkeypatch):
    # main.analyses() records it as a BUG; analysis does not hide it
    def broken(*args, **kwargs):
        raise TypeError("synthetic bug")

    monkeypatch.setattr(analysis.orekit_tracks, "bodyRotations", broken)
    with pytest.raises(TypeError, match="synthetic bug"):
        analysis.designEvaluation(DESIGN, STEP, POINTS)


def test_only_constellation_analysis_reads_the_settings(world, monkeypatch):
    # the same design gives the same result when the modules below
    # analysis.py cannot read the settings at all
    import moon as moon_module
    import propagator
    from fakes.no_settings import forbid_settings
    expected = analysis.constellationAnalysis(DESIGN, STEP, POINTS)
    analysis.orekit_setup.reset()
    forbid_settings(monkeypatch, analysis.orekit_setup, propagator,
                    moon_module)
    assert analysis.constellationAnalysis(DESIGN, STEP, POINTS) == expected


def test_a_non_default_duration_flows_through_the_whole_calculation(
        world, monkeypatch):
    # simulation.duration (seconds) sets the sample times, and so the
    # propagation chunks, the DOP samples and the delta v fit. 9450 s
    # with 900 s steps gives the 11 samples 0, 900, ..., 9000 (duration
    # itself is not a sample); chunks of 4 samples give 3 chunks
    import orekit_tracks
    import simulation
    monkeypatch.setattr(config.settings.simulation, "duration_days", 9450.0 / 86400.0)
    monkeypatch.setattr(config.settings.simulation,
                        "propagation_chunk_samples", 4)

    built, chunks, dopSamples, fits, dates = [], [], [], [], []
    build = orekit_tracks.build_tracks
    advance = orekit_tracks.OrekitSatelliteTrack.advance
    propagate = simulation.propagate_constellation
    series = dop.dop_series
    columns = dv.fit_columns

    def spy_build(initialOrbits, Moon, initialDate, times, *args, **kw):
        built.append(np.array(times))
        return build(initialOrbits, Moon, initialDate, times, *args, **kw)

    def spy_advance(self, first, last):
        chunks.append((id(self), first, last))
        return advance(self, first, last)

    def spy_propagate(tracks, n_dates, *args):
        dates.append(n_dates)
        return propagate(tracks, n_dates, *args)

    def spy_series(bodyPos, *args):
        dopSamples.append(len(bodyPos))
        return series(bodyPos, *args)

    def spy_columns(times, period, harmonics):
        result = columns(times, period, harmonics)
        fits.append((np.array(times), result.shape[1]))
        return result

    monkeypatch.setattr(orekit_tracks, "build_tracks", spy_build)
    monkeypatch.setattr(orekit_tracks.OrekitSatelliteTrack, "advance",
                        spy_advance)
    monkeypatch.setattr(simulation, "propagate_constellation", spy_propagate)
    monkeypatch.setattr(dop, "dop_series", spy_series)
    monkeypatch.setattr(dv, "fit_columns", spy_columns)

    result = analysis.designEvaluation(DESIGN, STEP, POINTS)

    (times, ) = built
    np.testing.assert_array_equal(times, np.arange(11) * 900.0)
    assert dates == [11]
    # each of the 24 satellites goes through the same 3 chunks, chunk by
    # chunk (date-major)
    assert [c[1:] for c in chunks[::N_SATS]] == [(0, 3), (4, 7), (8, 10)]
    assert len(chunks) == 3 * N_SATS
    assert dopSamples == [11]
    # one fit per satellite over all the samples. Its period (more than
    # 30 hours for a = 12000 km) and the half month of the Earth are
    # longer than the run (9000 s), so the fit has only the constant and
    # the drift
    assert len(fits) == N_SATS
    for fitTimes, count in fits:
        np.testing.assert_array_equal(fitTimes, times)
        assert count == 2
    assert result.completed_fraction == 1.0
    assert result.outcome == analysis.evaluation.Outcome.OK

    # another duration gives other values: the run itself changes
    monkeypatch.setattr(config.settings.simulation, "duration_days", 4.0 / 24.0)  # 4 h
    del fits[:]
    longer = analysis.designEvaluation(DESIGN, STEP, POINTS)
    np.testing.assert_array_equal(fits[0][0], np.arange(16) * 900.0)
    assert (longer.gdop_3sigma, longer.hdop_3sigma) != (
        result.gdop_3sigma, result.hdop_3sigma)
