"""Tests of orekit_tracks.py with the fake Orekit 13 (no JVM).

The fake NumericalPropagator gives two-body Kepler states of the initial
orbit, and its hooks make a propagation stop early or fail. All the
designs are synthetic. The loop logic is tested without Orekit in
tests/test_simulation.py.
"""
import math

import numpy as np
import pytest

from fakes.fake_orekit import (
    FakeEphemeris,
    install_fake_orekit,
    NumericalPropagator,
    JException,
    PVCoordinates,
    SpacecraftState,
    Vector3D,
)

import config
import orekit_setup
import orekit_tracks
import simulation
from simulation import PropagationError, SurfaceImpact

DESIGN = [12000.0, 0.05, 55.0, 30.0, 3, 2, 0.5]
STEP = 900.0
# the sections of the settings file, passed as values (build_tracks does
# not read the settings)
INTEGRATOR = config.settings.integrator
EVENTS = config.settings.events


@pytest.fixture
def world(monkeypatch, tmp_path):
    """Fake Orekit, started with synthetic data files."""
    archive = tmp_path / "orekit-data.zip"
    archive.write_bytes(b"synthetic")
    gravity = tmp_path / "gravity"
    gravity.mkdir()
    (gravity / "grgm1200a_deg20.gfc").write_text("synthetic\n")
    world = install_fake_orekit(monkeypatch)
    orekit_setup.reset()
    orekit_setup.init_orekit("1g", data_file=str(archive),
                             gravity_dir=str(gravity),
                             file_pattern="grgm1200a_deg20.gfc")
    return world


@pytest.fixture
def design(world):
    """The Moon, the start date and the orbits of DESIGN."""
    from moon import moon
    from constellation import constellation
    from org.orekit.time import AbsoluteDate, TimeScalesFactory
    Moon = moon(0.0012)
    start = AbsoluteDate(2021, 1, 1, 23, 30, 0.0, TimeScalesFactory.getUTC())
    orbits = constellation(DESIGN, Moon, start).initialOrbit
    return Moon, start, orbits


def build(design, n_dates=12, **kwargs):
    Moon, start, orbits = design
    options = dict(integrator=INTEGRATOR, srpArea=2.0, srpCr=1.2,
                   events=EVENTS)
    options.update(kwargs)
    return orekit_tracks.build_tracks(orbits, Moon, start,
                                      np.arange(n_dates) * STEP, 250.0,
                                      object(), **options)


def seconds(world, date):
    start = world.instances("KeplerianOrbit")[0].date.seconds
    return round(date.seconds - start, 6)


def test_build_tracks_makes_one_track_per_orbit(world, design):
    built = build(design)
    Moon, start, orbits = design
    assert len(built.tracks) == len(orbits) == 6
    # each track has the propagator of its orbit, in the same order
    for track, orbit in zip(built.tracks, orbits):
        assert track.satellite.initialState.getOrbit() is orbit
        assert track.dates is built.dates
    assert [seconds(world, d) for d in built.dates] == [
        k * STEP for k in range(12)]
    assert built.rotations.dates is built.dates
    assert built.rotations.inertialFrame is Moon.inertialFrame
    assert built.rotations.bodyFrame is Moon.bodyFrame
    # nothing is propagated while the tracks are built
    assert world.calls_to("NumericalPropagator.propagate") == []


def test_build_tracks_passes_the_values_to_each_satellite(world, design,
                                                          monkeypatch):
    seen = []
    original = orekit_tracks.satellite

    def spy(*args, **kwargs):
        seen.append((args, kwargs))
        return original(*args, **kwargs)

    monkeypatch.setattr(orekit_tracks, "satellite", spy)
    Moon, _, orbits = design
    build(design, srpArea=3.5, srpCr=1.7)
    assert [args[0] for args, _ in seen] == list(orbits)
    for args, kwargs in seen:
        assert args[1] is Moon and args[2] == 250.0
        # srp is True when the caller does not give it
        assert kwargs == {"integrator": INTEGRATOR, "srpArea": 3.5,
                          "srpCr": 1.7, "events": EVENTS, "srp": True}


def test_advance_propagates_to_the_last_date_and_reads_each_sample(
        world, design):
    built = build(design)
    track = built.tracks[0]
    pos, vel = track.advance(0, 4)
    assert pos.shape == vel.shape == (5, 3)
    targets = world.calls_to("NumericalPropagator.propagate")
    assert [seconds(world, c.args[0]) for c in targets] == [4 * STEP]
    reads = world.calls_to("Ephemeris.propagate")
    assert [seconds(world, c.args[0]) for c in reads] == [
        k * STEP for k in range(5)]

    # the second call continues from the state of the first
    pos2, _ = track.advance(5, 11)
    assert pos2.shape == (7, 3)
    targets = world.calls_to("NumericalPropagator.propagate")
    assert seconds(world, targets[-1].args[0]) == 11 * STEP

    # the states are those of the Kepler orbit at the sample dates
    orbit = world.instances("KeplerianOrbit")[0]
    for k, row in enumerate(np.vstack([pos, pos2])):
        p = orbit.shiftedBy(k * STEP).getPVCoordinates().getPosition()
        np.testing.assert_allclose(row, (p.x, p.y, p.z), rtol=1e-12)
    for k, row in enumerate(vel):
        v = orbit.shiftedBy(k * STEP).getPVCoordinates().getVelocity()
        np.testing.assert_allclose(row, (v.x, v.y, v.z), rtol=1e-12)


def test_detector_stop_is_a_surface_impact(world, design):
    # a propagation that ends before its target was stopped by the crash
    # detector (see orekit_setup.make_crash_detector)
    def hook(propagator, date):
        state = propagator.getInitialState()
        dt = date.durationFrom(state.getDate())
        return SpacecraftState(state.getOrbit().shiftedBy(dt - 60.0))

    world.propagate_hook = hook
    track = build(design).tracks[0]
    with pytest.raises(SurfaceImpact, match="60 s before"):
        track.advance(0, 7)
    # the ephemeris is not read after a stop
    assert world.calls_to("Ephemeris.propagate") == []


def test_java_exception_is_a_propagation_error(world, design):
    error = JException("integration failed")
    world.propagate_error = error
    track = build(design).tracks[0]
    with pytest.raises(PropagationError) as caught:
        track.advance(0, 3)
    assert str(caught.value) == "integration failed"
    assert caught.value.__cause__ is error


def test_java_exception_of_an_ephemeris_read_is_a_propagation_error(
        world, design):
    # a sample date outside the ephemeris of this call (the fake raises a
    # JException, as Orekit does)
    track = build(design).tracks[0]
    track.dates = track.dates[:4] + [track.dates[0].shiftedBy(-10.0)]
    with pytest.raises(PropagationError, match="out of the ephemeris range"):
        track.advance(0, 4)


def test_python_error_is_not_changed(world, design):
    # only Java exceptions become PropagationError; the loop still treats
    # any other error as a failed propagation (see simulation.py)
    def hook(propagator, date):
        raise ZeroDivisionError("bug")

    world.propagate_hook = hook
    track = build(design).tracks[0]
    with pytest.raises(ZeroDivisionError):
        track.advance(0, 3)


def test_initial_sma_is_read_from_the_initial_state(world, design):
    track = build(design).tracks[0]
    orbit = design[2][0]
    assert track.initial_sma == orbit.getA() == 12000.0e3
    # the value is read when it is needed and stays that of the initial
    # orbit after the propagation
    track.advance(0, 11)
    assert track.initial_sma == 12000.0e3


def _turning_frame(world):
    angle = {}

    def rotate(pv, source, target, date):
        a = 0.1 * angle.setdefault(date, len(angle) + 1)
        c, s = math.cos(a), math.sin(a)
        p = pv.getPosition()
        return PVCoordinates(Vector3D(c * p.x - s * p.y, s * p.x + c * p.y,
                                      p.z), pv.getVelocity())

    world.frame_transform_hook = rotate


def test_body_rotations_from_static_transforms(world, design):
    _turning_frame(world)
    Moon = design[0]
    from org.orekit.time import AbsoluteDate
    dates = [AbsoluteDate(seconds=t) for t in (0.0, 900.0, 1800.0)]
    rotations = orekit_tracks.OrekitFrameRotations(Moon.inertialFrame,
                                                   Moon.bodyFrame, dates)
    R = rotations.matrices()
    assert R.shape == (3, 3, 3)
    for k in range(3):
        a = 0.1 * (k + 1)
        expected = [[math.cos(a), -math.sin(a), 0.0],
                    [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]]
        np.testing.assert_allclose(R[k], expected, atol=1e-15)
    assert len(world.calls_to("Frame.getStaticTransformTo")) == 3


def test_frame_java_exception_is_a_propagation_error(world, design):
    def fail(pv, source, target, date):
        raise JException("no transform")

    world.frame_transform_hook = fail
    built = build(design)
    with pytest.raises(PropagationError, match="no transform"):
        built.rotations.matrices()


def test_java_calls_in_date_major_order(world, design, monkeypatch):
    # each chunk: for each satellite one propagate() and then one ephemeris
    # read for each sample date of the chunk. The frames are read after
    # the last chunk, once for each date
    seen = []
    propagate, read = NumericalPropagator.propagate, FakeEphemeris.propagate

    def spy_propagate(self, *dates):
        seen.append(("propagate", self, seconds(world, dates[-1])))
        return propagate(self, *dates)

    def spy_read(self, date):
        seen.append(("read", self.propagator, seconds(world, date)))
        return read(self, date)

    monkeypatch.setattr(NumericalPropagator, "propagate", spy_propagate)
    monkeypatch.setattr(FakeEphemeris, "propagate", spy_read)
    built = build(design, n_dates=10)
    props = [track.satellite.propagator for track in built.tracks]
    result = simulation.propagate_constellation(
        built.tracks, 10, built.rotations, design[0].eqRadius, 4)
    assert not result.failed

    expected = []
    for first, last in ((0, 3), (4, 7), (8, 9)):
        for prop in props:
            expected.append(("propagate", prop, last * STEP))
            expected += [("read", prop, k * STEP)
                         for k in range(first, last + 1)]
    assert seen == expected
    frames = world.calls_to("Frame.getStaticTransformTo")
    assert [seconds(world, c.args[2]) for c in frames] == [
        k * STEP for k in range(10)]
    # the frames come after the last ephemeris read
    names = world.call_names()
    last_read = max(i for i, n in enumerate(names) if n == "Ephemeris.propagate")
    first_frame = names.index("Frame.getStaticTransformTo")
    assert first_frame > last_read


def test_chunked_states_equal_unchunked_states(world, design):
    # the states at the sample dates do not depend on the chunk length:
    # each propagate() continues from the state of the previous one
    def states(chunk):
        built = build(design, n_dates=24)
        return simulation.propagate_constellation(
            built.tracks, 24, built.rotations, design[0].eqRadius, chunk)

    one = states(1000)
    small = states(5)
    assert not one.failed and not small.failed
    np.testing.assert_allclose(small.inertialPos, one.inertialPos, rtol=1e-12)
    np.testing.assert_allclose(small.inertialVel, one.inertialVel, rtol=1e-12)
    np.testing.assert_allclose(small.bodyPos, one.bodyPos, rtol=1e-12)
