"""Tests for propagator.py with a fake Orekit 13 / orekit-jpype (no JVM)."""
import math
import types

import pytest

import config
from fakes.fake_orekit import install_fake_orekit


@pytest.fixture
def world(monkeypatch, tmp_path):
    # synthetic data files, so init_orekit() finds them
    archive = tmp_path / "orekit-data.zip"
    archive.write_bytes(b"synthetic")
    gravity_dir = tmp_path / "data"
    gravity_dir.mkdir()
    (gravity_dir / "grgm1200a_deg20.gfc").write_text("synthetic\n")
    monkeypatch.setattr(config.settings.orekit, "data_file", str(archive))
    monkeypatch.setattr(config.settings.gravity, "data_dir", str(gravity_dir))
    w = install_fake_orekit(monkeypatch)
    import orekit_setup
    orekit_setup.init_orekit()
    return w


def _moon():
    from moon import moon
    return moon()


def _orbit(Moon, a=8000.0e3, e=0.1):
    from org.orekit.orbits import KeplerianOrbit, PositionAngleType
    from org.orekit.time import AbsoluteDate, TimeScalesFactory
    date = AbsoluteDate(2021, 1, 1, 23, 30, 0.0, TimeScalesFactory.getUTC())
    return KeplerianOrbit(a, e, math.radians(50.0), 0.0, 0.0, 0.0,
                          PositionAngleType.MEAN, Moon.inertialFrame, date,
                          Moon.mu)


def test_uses_dormand_prince_with_config_tolerances(world, monkeypatch):
    # F4: adaptive integrator, no fixed step Runge-Kutta
    from propagator import satellite
    from org.orekit.orbits import OrbitType
    integrator_settings = types.SimpleNamespace(position_tolerance=5.0,
                                                min_step=0.01, max_step=300.0)

    Moon = _moon()
    orbit = _orbit(Moon)
    sat = satellite(orbit, Moon, 250.0, object(),
                    integrator=integrator_settings)

    assert world.instances("ClassicalRungeKuttaIntegrator") == []
    integrators = world.instances("DormandPrince853Integrator")
    assert len(integrators) == 1
    integrator = integrators[0]
    assert sat.propagator.integrator is integrator
    assert integrator.minStep == 0.01
    assert integrator.maxStep == 300.0

    # NumericalPropagator.tolerances() is deprecated in Orekit 13: the
    # default ToleranceProvider gives the tolerances instead
    assert world.calls_to("NumericalPropagator.tolerances") == []
    tol = world.calls_to("ToleranceProvider.getTolerances")
    assert len(tol) == 1
    assert tol[0].args == (5.0, orbit, OrbitType.CARTESIAN)
    expected_abs, expected_rel = tol[0].result
    # the Java double[] rows reach the integrator unchanged
    assert integrator.absTol is expected_abs
    assert integrator.relTol is expected_rel


def test_step_size_is_not_an_argument(world):
    # the DOP sampling interval no longer sets the integrator step
    from propagator import satellite
    Moon = _moon()
    sat = satellite(_orbit(Moon), Moon, 250.0, object())
    integrator = world.instances("DormandPrince853Integrator")[0]
    assert integrator.maxStep == config.settings.integrator.max_step
    assert sat.integrator is integrator


def test_orbit_type_and_initial_state(world):
    from propagator import satellite
    from org.orekit.orbits import OrbitType
    Moon = _moon()
    orbit = _orbit(Moon)
    sat = satellite(orbit, Moon, 123.0, object())
    assert sat.propagator.orbit_type is OrbitType.CARTESIAN
    assert sat.initialState.getOrbit() is orbit
    assert sat.initialState.getMass() == 123.0
    assert sat.propagator.getInitialState() is sat.initialState


def test_force_models(world):
    from propagator import satellite
    from org.orekit.bodies import CelestialBodyFactory
    Moon = _moon()
    provider = object()
    sat = satellite(_orbit(Moon), Moon, 250.0, provider)

    models = sat.propagator.force_models
    kinds = [type(m).__name__ for m in models]
    # no Relativity: it changed the objectives by less than 1e-9
    assert kinds == [
        "HolmesFeatherstoneAttractionModel", "ThirdBodyAttraction",
        "ThirdBodyAttraction", "RadiationPressureModel"
    ]

    gravity = models[0]
    assert gravity.frame is Moon.bodyFrame
    assert gravity.provider is provider

    assert models[1].body is CelestialBodyFactory.getEarth()
    assert models[2].body is CelestialBodyFactory.getSun()

    # conical shadow of the spherical Moon (equatorial radius) on the Sun
    srp = models[3]
    flux = srp.lightFluxModel
    assert type(flux).__name__ == "ConicallyShadowedLightFluxModel"
    assert flux.occultedBody is CelestialBodyFactory.getSun()
    assert flux.occultingBodyRadius == Moon.eqRadius
    assert srp.spacecraft.crossSection == config.settings.satellite.srp_area
    assert srp.spacecraft.cr == config.settings.satellite.srp_cr


def test_attitude_is_aligned_with_the_orbit_frame(world):
    # the default attitude of Orekit is aligned with an Earth frame and
    # needs a frame transform for every state
    from propagator import satellite
    Moon = _moon()
    orbit = _orbit(Moon)
    sat = satellite(orbit, Moon, 250.0, object())
    attitude = sat.propagator.getAttitudeProvider()
    assert type(attitude).__name__ == "FrameAlignedProvider"
    assert attitude.frame is orbit.getFrame() is Moon.inertialFrame


def test_crash_detector_stops_at_the_lunar_radius(world):
    import orekit_setup
    from propagator import satellite
    Moon = _moon()
    sat = satellite(_orbit(Moon), Moon, 250.0, object())
    detector, = sat.propagator.event_detectors
    assert type(detector).__name__ == "AltitudeDetector"
    assert type(detector.handler).__name__ == "StopOnEvent"
    assert detector.altitude == 0.0
    assert detector.maxCheck.mu == Moon.mu
    assert detector.maxCheck.radius == Moon.eqRadius
    # a sphere of the equatorial radius in the inertial frame: the same
    # limit as the check at the sample times in analysis.py
    sphere = detector.bodyShape
    assert sphere.getEquatorialRadius() == Moon.eqRadius
    assert sphere.getFlattening() == 0.0
    assert sphere.getBodyFrame() is Moon.inertialFrame


def test_ephemeris_generator_gives_each_propagation(world):
    from propagator import satellite
    Moon = _moon()
    orbit = _orbit(Moon, e=0.0)
    sat = satellite(orbit, Moon, 250.0, object())
    assert sat.propagator.ephemeris_generators == [sat.ephemerisGenerator]
    start = orbit.getDate()
    sat.propagator.propagate(start.shiftedBy(3600.0))
    ephemeris = sat.ephemerisGenerator.getGeneratedEphemeris()
    assert ephemeris.getMinDate().durationFrom(start) == 0.0
    assert ephemeris.getMaxDate().durationFrom(start) == 3600.0
    # the next propagation continues from the state reached
    sat.propagator.propagate(start.shiftedBy(7200.0))
    ephemeris = sat.ephemerisGenerator.getGeneratedEphemeris()
    assert ephemeris.getMinDate().durationFrom(start) == 3600.0
    state = ephemeris.propagate(start.shiftedBy(5400.0))
    expected = orbit.shiftedBy(5400.0).getPVCoordinates().getPosition()
    assert state.getPVCoordinates().getPosition().getX() == pytest.approx(
        expected.getX(), abs=1e-3)


def test_shared_provider_is_not_reloaded(world):
    # P2: one provider for all satellites, no file read per satellite
    import orekit_setup
    from propagator import satellite
    Moon = _moon()
    provider = orekit_setup.moon_gravity_provider()
    sats = [satellite(_orbit(Moon), Moon, 250.0, provider) for _ in range(6)]
    assert world.provider_loads == 1
    for sat in sats:
        assert sat.propagator.force_models[0].provider is provider


def test_default_provider_is_cached_lunar_field(world):
    from propagator import satellite
    Moon = _moon()
    sats = [satellite(_orbit(Moon), Moon, 250.0) for _ in range(3)]
    assert world.provider_loads == 1
    provider = sats[0].propagator.force_models[0].provider
    assert all(s.propagator.force_models[0].provider is provider
               for s in sats)
    reader = provider.readers[0]
    assert reader.supportedNames == config.settings.gravity.file_pattern


def test_propagate_through_fake(world):
    # the fake propagator moves the orbit with two-body motion; this checks
    # that the object built by satellite() can be propagated
    from propagator import satellite
    Moon = _moon()
    orbit = _orbit(Moon, e=0.0)
    sat = satellite(orbit, Moon, 250.0, object())
    period = orbit.getKeplerianPeriod()
    end = sat.propagator.propagate(orbit.getDate().shiftedBy(period))
    p0 = orbit.getPVCoordinates().getPosition()
    p1 = end.getPVCoordinates(Moon.inertialFrame).getPosition()
    assert p1.getX() == pytest.approx(p0.getX(), abs=1e-3)
    assert p1.getY() == pytest.approx(p0.getY(), abs=1e-3)
    assert p1.getZ() == pytest.approx(p0.getZ(), abs=1e-3)


def test_tolerance_rows_are_java_arrays(world):
    # with orekit-jpype the rows reach the integrator as Java double[]
    import jpype
    from propagator import satellite
    Moon = _moon()
    sat = satellite(_orbit(Moon), Moon, 250.0, object())
    for row in (sat.integrator.absTol, sat.integrator.relTol):
        assert isinstance(row, jpype.JArray)
        assert row.component is jpype.JDouble
    assert sat.initialState.getOrbit().getA() == 8000.0e3


def test_all_settings_are_arguments(world, monkeypatch):
    # with every value given, satellite() and the orekit_setup functions it
    # calls do not read the settings
    import orekit_setup
    import propagator
    from propagator import satellite
    from fakes.no_settings import forbid_settings
    Moon = _moon()
    orbit = _orbit(Moon)
    integrator = types.SimpleNamespace(position_tolerance=2.0, min_step=0.5,
                                       max_step=120.0)
    events = types.SimpleNamespace(eclipse_max_check=30.0,
                                   eclipse_threshold=1.0e-4,
                                   eclipse_max_iterations=9,
                                   crash_min_check=2.0, crash_threshold=0.5)
    forbid_settings(monkeypatch, propagator, orekit_setup)

    sat = satellite(orbit, Moon, 99.0, object(), integrator=integrator,
                    srpArea=1.5, srpCr=1.2, events=events, srp=True)

    assert sat.integrator.minStep == 0.5
    assert sat.integrator.maxStep == 120.0
    assert world.calls_to("ToleranceProvider.getTolerances")[0].args[0] == 2.0
    srp = sat.propagator.force_models[-1]
    assert srp.spacecraft.crossSection == 1.5
    assert srp.spacecraft.cr == 1.2
    detection = srp.lightFluxModel.getEventDetectionSettings()
    assert (detection.maxCheck, detection.threshold, detection.maxIter) == (
        30.0, 1.0e-4, 9)
    detector = sat.propagator.event_detectors[0]
    assert detector.threshold == 0.5


def test_settings_are_the_default(world):
    # old callers without the new arguments get the values of the settings
    from propagator import satellite
    Moon = _moon()
    sat = satellite(_orbit(Moon), Moon, 250.0, object())
    assert sat.integrator.minStep == config.settings.integrator.min_step
    srp = sat.propagator.force_models[-1]
    assert srp.spacecraft.crossSection == config.settings.satellite.srp_area
    assert srp.spacecraft.cr == config.settings.satellite.srp_cr
    detector = sat.propagator.event_detectors[0]
    assert detector.threshold == config.settings.events.crash_threshold


def test_srp_switch_leaves_the_pressure_out(world):
    from propagator import satellite
    Moon = _moon()
    on = satellite(_orbit(Moon), Moon, 24.0, object(), srp=True)
    off = satellite(_orbit(Moon), Moon, 24.0, object(), srp=False)
    names = [type(m).__name__ for m in on.propagator.force_models]
    assert names[-1] == "RadiationPressureModel"
    # the same force models, without the pressure
    assert [type(m).__name__ for m in off.propagator.force_models] == (
        names[:-1])
    # the crash detector is still there
    assert len(off.propagator.event_detectors) == 1


def test_srp_switch_defaults_to_the_settings(world, monkeypatch):
    from propagator import satellite
    Moon = _moon()
    assert config.settings.satellite.srp is True
    monkeypatch.setattr(config.settings.satellite, "srp", False)
    sat = satellite(_orbit(Moon), Moon, 24.0, object())
    assert "RadiationPressureModel" not in [
        type(m).__name__ for m in sat.propagator.force_models]
