"""Tests for moon.py with a fake Orekit 13 / orekit-jpype (no JVM)."""
import sys

import numpy as np
import pytest

import config
from fakes.fake_orekit import install_fake_orekit


@pytest.fixture
def world(monkeypatch):
    return install_fake_orekit(monkeypatch)


def test_moon_attributes(world, monkeypatch):
    import moon as moon_module
    from moon import moon
    from org.orekit.bodies import CelestialBodyFactory
    from org.orekit.utils import Constants
    from fakes.no_settings import forbid_settings

    # the flattening is an argument: the settings are not read
    forbid_settings(monkeypatch, moon_module)
    Moon = moon(0.002)
    body = CelestialBodyFactory.getMoon()
    assert Moon.eqRadius == Constants.MOON_EQUATORIAL_RADIUS
    assert Moon.flattening == 0.002
    assert Moon.inertialFrame is body.getInertiallyOrientedFrame()
    assert Moon.bodyFrame is body.getBodyOrientedFrame()
    assert Moon.mu == body.getGM()

    ellipsoid = Moon.oneAxisEllipsoid
    assert world.instances("OneAxisEllipsoid") == [ellipsoid]
    assert ellipsoid.args == (Moon.eqRadius, 0.002, Moon.bodyFrame)
    # creating the moon does not start a JVM by itself
    assert world.calls_to("orekit_jpype.initVM") == []
    assert world.jvm_started is False


def test_moon_does_not_use_dop_computer(world):
    # F2: the Orekit DOPComputer is gone; the fake has no org.orekit.gnss,
    # so importing it would fail here
    assert "org.orekit.gnss" not in sys.modules
    from moon import moon
    Moon = moon()
    Moon.defineGroundstations(20, 0.0)
    for unused in ("stations", "point", "frame", "pos"):
        assert not hasattr(Moon, unused)


def test_define_groundstations_shapes(world):
    from moon import moon
    Moon = moon()
    Moon.defineGroundstations(50, 0.0)
    assert Moon.stationLat.shape == (50, )
    assert Moon.stationLon.shape == (50, )
    assert Moon.stationPos.shape == (50, 3)
    assert Moon.stationEnu.shape == (50, 3, 3)


def test_define_groundstations_matches_surface(world):
    import surface
    from moon import moon
    Moon = moon()
    Moon.defineGroundstations(37, 100.0)

    lat, lon = surface.fibonacci_points(37)
    pos, enu = surface.station_geometry(lat, lon, 100.0, Moon.eqRadius,
                                        Moon.flattening)
    np.testing.assert_allclose(Moon.stationLat, lat)
    np.testing.assert_allclose(Moon.stationLon, lon)
    np.testing.assert_allclose(Moon.stationPos, pos)
    np.testing.assert_allclose(Moon.stationEnu, enu)


def test_station_positions_match_ellipsoid_transform(world):
    # the numpy positions must equal the Orekit ellipsoid transform
    from moon import moon
    from org.orekit.bodies import GeodeticPoint
    Moon = moon()
    alt = 250.0
    Moon.defineGroundstations(25, alt)
    for k in range(25):
        point = GeodeticPoint(float(Moon.stationLat[k]),
                              float(Moon.stationLon[k]), alt)
        expected = Moon.oneAxisEllipsoid.transform(point).toArray()
        np.testing.assert_allclose(Moon.stationPos[k], expected, rtol=1e-12)


def test_station_up_vectors_are_unit_and_outward(world):
    from moon import moon
    Moon = moon()
    Moon.defineGroundstations(40, 0.0)
    up = Moon.stationEnu[:, 2, :]
    np.testing.assert_allclose(np.linalg.norm(up, axis=1), 1.0)
    radial = Moon.stationPos / np.linalg.norm(Moon.stationPos, axis=1)[:, None]
    assert np.all(np.sum(up * radial, axis=1) > 0.99)


def test_define_groundstations_delegates_to_surface(world, monkeypatch):
    # moon.py must use surface.py and pass its own radius and flattening
    import moon as moon_module
    calls = {}

    def fake_points(points):
        calls["points"] = points
        return np.array([0.1, 0.2]), np.array([0.3, 0.4])

    def fake_geometry(lat, lon, alt, eq_radius, flattening):
        calls["geometry"] = (alt, eq_radius, flattening)
        return np.zeros((2, 3)), np.zeros((2, 3, 3))

    monkeypatch.setattr(moon_module.surface, "fibonacci_points", fake_points)
    monkeypatch.setattr(moon_module.surface, "station_geometry", fake_geometry)

    Moon = moon_module.moon()
    Moon.defineGroundstations(2, 7.0)
    assert calls["points"] == 2
    assert calls["geometry"] == (7.0, Moon.eqRadius, Moon.flattening)


def test_flattening_defaults_to_the_settings(world, monkeypatch):
    # old callers without the argument get moon.flattening of the settings
    monkeypatch.setattr(config.settings.moon, "flattening", 0.003)
    from moon import moon
    assert moon().flattening == 0.003
    assert moon(0.001).flattening == 0.001
