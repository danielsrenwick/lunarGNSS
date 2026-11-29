"""Tests for surface.py: Fibonacci sample points and station geometry."""
import numpy as np
import pytest

from surface import fibonacci_points, station_geometry

# synthetic ellipsoid values close to the Moon
EQ_RADIUS = 1737400.0
FLATTENING = 0.0012


@pytest.mark.parametrize("points", [1, 2, 7, 100, 500, 501])
def test_fibonacci_count_and_ranges(points):
    lat, lon = fibonacci_points(points)
    assert lat.shape == (points,)
    assert lon.shape == (points,)
    assert np.all(lat > -np.pi / 2) and np.all(lat < np.pi / 2)
    assert np.all(lon >= -np.pi) and np.all(lon <= np.pi)


@pytest.mark.parametrize("points", [2, 7, 100, 500])
def test_fibonacci_symmetric_about_equator(points):
    lat, _ = fibonacci_points(points)
    assert lat.min() == pytest.approx(-lat.max(), abs=1e-15)
    # the whole set of latitudes is a mirror image
    assert np.allclose(np.sort(lat), -np.sort(lat)[::-1], atol=1e-15)


def test_fibonacci_no_point_on_a_pole():
    for points in (1, 2, 3, 10, 500):
        lat, _ = fibonacci_points(points)
        assert np.all(np.abs(lat) < np.pi / 2)


def test_fibonacci_covers_north_polar_cap():
    # the old formula put no point above 82.76 deg N for 500 points
    lat, _ = fibonacci_points(500)
    assert np.degrees(lat.max()) > 85.0
    assert np.degrees(lat.min()) < -85.0


def test_fibonacci_sin_lat_equal_area_bands():
    points = 50
    lat, _ = fibonacci_points(points)
    expected = -1.0 + (2.0 * np.arange(points) + 1.0) / points
    assert np.allclose(np.sin(lat), expected)


def test_fibonacci_longitude_matches_old_wrapping():
    points = 200
    golden = (1.0 + np.sqrt(5.0)) / 2.0
    ga = (2.0 - golden) * (2.0 * np.pi)
    _, lon = fibonacci_points(points)
    for x in range(points):
        old = x * ga
        while old > np.pi:
            old -= 2.0 * np.pi
        assert lon[x] == pytest.approx(old, abs=1e-9)


def test_fibonacci_zero_points():
    lat, lon = fibonacci_points(0)
    assert lat.size == 0 and lon.size == 0


def _surface_value(pos, a, f):
    # (x^2 + y^2) / a^2 + z^2 / b^2, equal to 1 on the ellipsoid surface
    b = a * (1.0 - f)
    return (pos[:, 0] ** 2 + pos[:, 1] ** 2) / a ** 2 + pos[:, 2] ** 2 / b ** 2


def test_station_positions_on_ellipsoid_surface():
    lat, lon = fibonacci_points(300)
    pos, _ = station_geometry(lat, lon, 0.0, EQ_RADIUS, FLATTENING)
    assert pos.shape == (300, 3)
    assert np.allclose(_surface_value(pos, EQ_RADIUS, FLATTENING), 1.0,
                       rtol=0, atol=1e-12)


def test_station_known_points():
    lat = np.array([0.0, 0.0, np.pi / 2, -np.pi / 2])
    lon = np.array([0.0, np.pi / 2, 0.0, 0.0])
    pos, enu = station_geometry(lat, lon, 0.0, EQ_RADIUS, FLATTENING)
    b = EQ_RADIUS * (1.0 - FLATTENING)
    assert np.allclose(pos[0], [EQ_RADIUS, 0, 0], atol=1e-6)
    assert np.allclose(pos[1], [0, EQ_RADIUS, 0], atol=1e-6)
    assert np.allclose(pos[2], [0, 0, b], atol=1e-6)
    assert np.allclose(pos[3], [0, 0, -b], atol=1e-6)
    # at lat 0, lon 0: east = +y, north = +z, up = +x
    assert np.allclose(enu[0], [[0, 1, 0], [0, 0, 1], [1, 0, 0]])


def test_station_altitude_moves_along_up():
    lat, lon = fibonacci_points(40)
    alt = np.linspace(0.0, 5000.0, 40)
    pos0, enu = station_geometry(lat, lon, 0.0, EQ_RADIUS, FLATTENING)
    posH, _ = station_geometry(lat, lon, alt, EQ_RADIUS, FLATTENING)
    assert np.allclose(posH - pos0, enu[:, 2, :] * alt[:, None], atol=1e-6)


def test_enu_orthonormal_and_right_handed():
    lat, lon = fibonacci_points(200)
    _, enu = station_geometry(lat, lon, 0.0, EQ_RADIUS, FLATTENING)
    gram = np.einsum("pij,pkj->pik", enu, enu)
    assert np.allclose(gram, np.eye(3)[None, :, :], atol=1e-14)
    east, north, up = enu[:, 0], enu[:, 1], enu[:, 2]
    assert np.allclose(np.cross(east, north), up, atol=1e-14)


def test_up_is_geodetic_normal():
    # the outward normal of the ellipsoid x^2/a^2 + y^2/a^2 + z^2/b^2 = 1
    # is the gradient (x/a^2, y/a^2, z/b^2)
    lat, lon = fibonacci_points(200)
    pos, enu = station_geometry(lat, lon, 0.0, EQ_RADIUS, FLATTENING)
    b = EQ_RADIUS * (1.0 - FLATTENING)
    grad = pos / np.array([EQ_RADIUS ** 2, EQ_RADIUS ** 2, b ** 2])
    grad /= np.linalg.norm(grad, axis=1)[:, None]
    assert np.allclose(enu[:, 2], grad, atol=1e-12)
    # with flattening the geodetic normal differs from the radial direction
    radial = pos / np.linalg.norm(pos, axis=1)[:, None]
    mid = np.abs(np.degrees(lat) - 45.0) < 20.0
    assert np.all(np.linalg.norm(enu[mid, 2] - radial[mid], axis=1) > 1e-4)
