"""Tests for propagator.py with a fake Orekit (no JVM)."""
import math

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
    (gravity_dir / "grgm1200a_deg10.gfc").write_text("synthetic\n")
    monkeypatch.setattr(config, "OREKIT_DATA", str(archive))
    monkeypatch.setattr(config, "GRAVITY_DATA_DIR", str(gravity_dir))
    w = install_fake_orekit(monkeypatch)
    import orekit_setup
    orekit_setup.init_orekit()
    return w


def _moon():
    from moon import moon
    return moon()


def _orbit(Moon, a=8000.0e3, e=0.1):
    from org.orekit.orbits import KeplerianOrbit, PositionAngle
    from org.orekit.time import AbsoluteDate, TimeScalesFactory
    date = AbsoluteDate(2021, 1, 1, 23, 30, 0.0, TimeScalesFactory.getUTC())
    return KeplerianOrbit(a, e, math.radians(50.0), 0.0, 0.0, 0.0,
                          PositionAngle.MEAN, Moon.inertialFrame, date,
                          Moon.mu)


def test_uses_dormand_prince_with_config_tolerances(world, monkeypatch):
    # F4: adaptive integrator, no fixed step Runge-Kutta
    from propagator import satellite
    from org.orekit.orbits import OrbitType
    monkeypatch.setattr(config, "POSITION_TOLERANCE", 5.0)
    monkeypatch.setattr(config, "MIN_STEP", 0.01)
    monkeypatch.setattr(config, "MAX_STEP", 300.0)

    Moon = _moon()
    orbit = _orbit(Moon)
    sat = satellite(orbit, Moon, 250.0, object())

    assert world.instances("ClassicalRungeKuttaIntegrator") == []
    integrators = world.instances("DormandPrince853Integrator")
    assert len(integrators) == 1
    integrator = integrators[0]
    assert sat.propagator.integrator is integrator
    assert integrator.minStep == 0.01
    assert integrator.maxStep == 300.0

    tol = world.calls_to("NumericalPropagator.tolerances")
    assert len(tol) == 1
    assert tol[0].args == (5.0, orbit, OrbitType.CARTESIAN)
    expected_abs, expected_rel = tol[0].result
    # the tolerance rows are cast to Java double[] before use
    assert type(integrator.absTol).__name__ == "JArray_double"
    assert type(integrator.relTol).__name__ == "JArray_double"
    assert list(integrator.absTol) == expected_abs
    assert list(integrator.relTol) == expected_rel


def test_step_size_is_not_an_argument(world):
    # the DOP sampling interval no longer sets the integrator step
    from propagator import satellite
    Moon = _moon()
    sat = satellite(_orbit(Moon), Moon, 250.0, object())
    integrator = world.instances("DormandPrince853Integrator")[0]
    assert integrator.maxStep == config.MAX_STEP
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
    assert kinds == [
        "HolmesFeatherstoneAttractionModel", "ThirdBodyAttraction",
        "ThirdBodyAttraction", "Relativity", "SolarRadiationPressure"
    ]

    gravity = models[0]
    assert gravity.frame is Moon.bodyFrame
    assert gravity.provider is provider

    assert models[1].body is CelestialBodyFactory.getEarth()
    assert models[2].body is CelestialBodyFactory.getSun()
    assert models[3].gm == Moon.mu

    srp = models[4]
    assert srp.sun is CelestialBodyFactory.getSun()
    assert srp.body == Moon.eqRadius
    assert srp.spacecraft.crossSection == config.SRP_AREA
    assert srp.spacecraft.cr == config.SRP_CR


def test_srp_orekit_12(monkeypatch, tmp_path):
    archive = tmp_path / "orekit-data.zip"
    archive.write_bytes(b"synthetic")
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "grgm1200a_deg10.gfc").write_text("synthetic\n")
    monkeypatch.setattr(config, "OREKIT_DATA", str(archive))
    monkeypatch.setattr(config, "GRAVITY_DATA_DIR", str(tmp_path / "data"))
    install_fake_orekit(monkeypatch, version=12)
    from propagator import satellite
    from org.orekit.orbits import KeplerianOrbit, PositionAngleType
    from org.orekit.time import AbsoluteDate, TimeScalesFactory
    Moon = _moon()
    orbit = KeplerianOrbit(8.0e6, 0.0, 0.5, 0.0, 0.0, 0.0,
                           PositionAngleType.MEAN, Moon.inertialFrame,
                           AbsoluteDate(2021, 1, 1, 0, 0, 0.0,
                                        TimeScalesFactory.getUTC()), Moon.mu)
    sat = satellite(orbit, Moon, 250.0, object())
    assert sat.propagator.force_models[-1].body is Moon.oneAxisEllipsoid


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
    assert reader.supportedNames == config.GRAVITY_FILE_PATTERN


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


def _data_files(monkeypatch, tmp_path):
    archive = tmp_path / "orekit-data.zip"
    archive.write_bytes(b"synthetic")
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "grgm1200a_deg10.gfc").write_text("synthetic\n")
    monkeypatch.setattr(config, "OREKIT_DATA", str(archive))
    monkeypatch.setattr(config, "GRAVITY_DATA_DIR", str(tmp_path / "data"))


def _orbit13(Moon):
    from org.orekit.orbits import KeplerianOrbit, PositionAngleType
    from org.orekit.time import AbsoluteDate, TimeScalesFactory
    return KeplerianOrbit(8.0e6, 0.0, 0.5, 0.0, 0.0, 0.0,
                          PositionAngleType.MEAN, Moon.inertialFrame,
                          AbsoluteDate(2021, 1, 1, 0, 0, 0.0,
                                       TimeScalesFactory.getUTC()), Moon.mu)


def test_orekit_13_tolerances_from_tolerance_provider(monkeypatch, tmp_path):
    # NumericalPropagator.tolerances() is deprecated in Orekit 13: the
    # default ToleranceProvider gives the tolerances instead
    _data_files(monkeypatch, tmp_path)
    monkeypatch.setattr(config, "POSITION_TOLERANCE", 5.0)
    w = install_fake_orekit(monkeypatch, version=13)
    from propagator import satellite
    from org.orekit.orbits import OrbitType
    Moon = _moon()
    orbit = _orbit13(Moon)
    sat = satellite(orbit, Moon, 250.0, object())

    assert w.calls_to("NumericalPropagator.tolerances") == []
    tol = w.calls_to("ToleranceProvider.getTolerances")
    assert len(tol) == 1
    assert tol[0].args == (5.0, orbit, OrbitType.CARTESIAN)
    expected_abs, expected_rel = tol[0].result
    assert list(sat.integrator.absTol) == expected_abs
    assert list(sat.integrator.relTol) == expected_rel


def test_jpype_tolerance_rows_are_java_arrays(monkeypatch, tmp_path):
    # with orekit-jpype the rows reach the integrator as Java double[]
    _data_files(monkeypatch, tmp_path)
    install_fake_orekit(monkeypatch, version=13, backends=("jpype", ))
    import jpype
    from propagator import satellite
    Moon = _moon()
    sat = satellite(_orbit13(Moon), Moon, 250.0, object())
    for row in (sat.integrator.absTol, sat.integrator.relTol):
        assert isinstance(row, jpype.JArray)
        assert row.component is jpype.JDouble
    assert sat.initialState.getOrbit().getA() == 8.0e6
