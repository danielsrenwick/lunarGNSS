"""Tests for dop.py: numpy DOP against the Orekit DOPComputer algorithm."""
import ast
import os

import numpy as np
import pytest

import dop
from dop import compute_dop, dop_statistic
from surface import fibonacci_points, station_geometry

# synthetic ellipsoid values close to the Moon
EQ_RADIUS = 1737400.0
FLATTENING = 0.0012


def reference_dop(sat_pos, station_pos, station_enu, min_elevation):
    """Per-station copy of Orekit DOPComputer.compute(), written plainly."""
    P = station_pos.shape[0]
    gdop = np.full(P, np.nan)
    hdop = np.full(P, np.nan)
    nvis = np.zeros(P, dtype=int)
    for p in range(P):
        rows = []
        for sat in sat_pos:
            # satellite position in the topocentric frame (east, north, up)
            topo = station_enu[p] @ (sat - station_pos[p])
            elev = np.arcsin(topo[2] / np.linalg.norm(topo))
            if elev > min_elevation:
                r = topo / np.linalg.norm(topo)
                rows.append([r[0], r[1], r[2], -1.0])
        nvis[p] = len(rows)
        if len(rows) > 3:
            h = np.array(rows)
            q = np.linalg.inv(h.T @ h)
            gdop[p] = np.sqrt(np.trace(q))
            hdop[p] = np.sqrt(q[0, 0] + q[1, 1])
    return gdop, hdop, nvis


def _stations(points=60):
    lat, lon = fibonacci_points(points)
    return station_geometry(lat, lon, 0.0, EQ_RADIUS, FLATTENING)


def _random_satellites(rng, count):
    direction = rng.normal(size=(count, 3))
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    radius = EQ_RADIUS + rng.uniform(1.0e6, 1.0e7, size=count)
    return direction * radius[:, None]


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
@pytest.mark.parametrize("nsat", [4, 8, 24, 60])
def test_matches_reference_on_random_geometry(seed, nsat):
    rng = np.random.default_rng(seed)
    pos, enu = _stations(80)
    sats = _random_satellites(rng, nsat)
    minEl = np.radians(10.0)
    g, h, n = compute_dop(sats, pos, enu, minEl)
    gr, hr, nr = reference_dop(sats, pos, enu, minEl)
    assert g.shape == h.shape == n.shape == (80,)
    assert np.array_equal(n, nr)
    assert np.array_equal(np.isnan(g), np.isnan(gr))
    assert np.array_equal(np.isnan(h), np.isnan(hr))
    assert np.allclose(g, gr, rtol=1e-9, equal_nan=True)
    assert np.allclose(h, hr, rtol=1e-9, equal_nan=True)


def _place(station_pos, station_enu, el, az, rng_m=5.0e6):
    """Satellites at elevation el and azimuth az (radians) from one station."""
    el = np.atleast_1d(el)
    az = np.atleast_1d(az)
    local = np.stack([np.cos(el) * np.sin(az),   # east
                      np.cos(el) * np.cos(az),   # north
                      np.sin(el)], axis=1)       # up
    return station_pos + rng_m * local @ station_enu


@pytest.mark.parametrize("k", [3, 4, 6, 12])
@pytest.mark.parametrize("el_deg", [20.0, 45.0])
def test_overhead_plus_ring_known_values(k, el_deg):
    pos, enu = _stations(30)
    p = 7
    el = np.radians(el_deg)
    az = 2.0 * np.pi * np.arange(k) / k + 0.3
    ring = _place(pos[p], enu[p], np.full(k, el), az)
    overhead = _place(pos[p], enu[p], np.pi / 2, 0.0)
    sats = np.vstack([overhead, ring])
    g, h, n = compute_dop(sats, pos[p:p + 1], enu[p:p + 1], np.radians(10))
    s, c = np.sin(el), np.cos(el)
    # analytic H^T H is block diagonal: horizontal block k c^2 / 2 * I,
    # vertical / clock block with determinant k (1 - s)^2
    hdop_expected = 2.0 / (c * np.sqrt(k))
    gdop_expected = np.sqrt(4.0 / (k * c * c)
                            + (k * s * s + k + 2.0) / (k * (1.0 - s) ** 2))
    assert n[0] == k + 1
    assert h[0] == pytest.approx(hdop_expected, rel=1e-9)
    assert g[0] == pytest.approx(gdop_expected, rel=1e-9)


def test_fewer_than_four_visible_gives_nan_not_zero():
    pos, enu = _stations(10)
    p = 3
    sats = _place(pos[p], enu[p], np.radians([30.0, 50.0, 80.0]),
                  np.radians([0.0, 120.0, 240.0]))
    g, h, n = compute_dop(sats, pos[p:p + 1], enu[p:p + 1], np.radians(10))
    assert n[0] == 3
    assert np.isnan(g[0]) and np.isnan(h[0])


def test_satellite_exactly_at_mask_is_not_visible():
    # station at lat 0, lon 0: up = +x, east = +y, north = +z
    pos, enu = station_geometry([0.0], [0.0], 0.0, EQ_RADIUS, FLATTENING)
    st = pos[0]
    # one satellite exactly on the horizon (up component exactly 0)
    horizon = st + np.array([0.0, 4.0e6, 0.0])
    above = _place(st, enu[0], np.radians([30.0, 40.0, 60.0, 80.0]),
                   np.radians([10.0, 100.0, 200.0, 300.0]))
    sats = np.vstack([horizon, above])
    _, _, n = compute_dop(sats, pos, enu, 0.0)
    assert n[0] == 4
    # the reference algorithm agrees
    _, _, nr = reference_dop(sats, pos, enu, 0.0)
    assert nr[0] == 4


def test_mask_changes_visibility():
    pos, enu = _stations(10)
    p = 5
    sats = _place(pos[p], enu[p], np.radians([15.0, 30.0, 50.0, 70.0, 85.0]),
                  np.radians([0.0, 72.0, 144.0, 216.0, 288.0]))
    args = (sats, pos[p:p + 1], enu[p:p + 1])
    g0, _, n0 = compute_dop(*args, np.radians(5.0))
    g1, _, n1 = compute_dop(*args, np.radians(20.0))
    g2, _, n2 = compute_dop(*args, np.radians(40.0))
    assert (n0[0], n1[0], n2[0]) == (5, 4, 3)
    assert np.isfinite(g0[0]) and np.isfinite(g1[0]) and np.isnan(g2[0])
    # removing a satellite can only make the geometry worse
    assert g1[0] > g0[0]


def test_satellites_below_horizon_ignored():
    pos, enu = _stations(10)
    p = 2
    good = _place(pos[p], enu[p], np.radians([30.0, 40.0, 60.0, 80.0]),
                  np.radians([10.0, 100.0, 200.0, 300.0]))
    below = _place(pos[p], enu[p], np.radians([-20.0, -60.0]),
                   np.radians([0.0, 90.0]))
    a = compute_dop(good, pos[p:p + 1], enu[p:p + 1], np.radians(10))
    b = compute_dop(np.vstack([good, below]), pos[p:p + 1], enu[p:p + 1],
                    np.radians(10))
    assert a[2][0] == b[2][0] == 4
    assert a[0][0] == pytest.approx(b[0][0], rel=1e-12)


def test_singular_geometry_gives_nan():
    # four satellites at the same elevation make H^T H singular: the
    # up column is a constant multiple of the clock column
    pos, enu = _stations(10)
    p = 4
    sats = _place(pos[p], enu[p], np.full(4, np.radians(30.0)),
                  np.radians([0.0, 90.0, 180.0, 270.0]))
    g, h, n = compute_dop(sats, pos[p:p + 1], enu[p:p + 1], np.radians(10))
    assert n[0] == 4
    assert np.isnan(g[0]) and np.isnan(h[0])


def test_singular_station_does_not_affect_others():
    pos, enu = _stations(10)
    sing = _place(pos[4], enu[4], np.full(4, np.radians(30.0)),
                  np.radians([0.0, 90.0, 180.0, 270.0]))
    g, _, _ = compute_dop(sing, pos, enu, np.radians(10))
    gr, _, _ = reference_dop(sing, pos[[0]], enu[[0]], np.radians(10))
    assert np.isnan(g[4])
    assert np.array_equal(np.isnan(g[[0]]), np.isnan(gr))


def test_nan_satellite_position_is_not_visible_and_does_not_raise():
    pos, enu = _stations(10)
    p = 1
    good = _place(pos[p], enu[p], np.radians([30.0, 40.0, 60.0, 80.0]),
                  np.radians([10.0, 100.0, 200.0, 300.0]))
    sats = np.vstack([good, [np.nan, np.nan, np.nan]])
    g, h, n = compute_dop(sats, pos[p:p + 1], enu[p:p + 1], np.radians(10))
    assert n[0] == 4
    assert np.isfinite(g[0]) and np.isfinite(h[0])


def test_no_satellites_gives_nan():
    pos, enu = _stations(5)
    g, h, n = compute_dop(np.zeros((0, 3)), pos, enu, 0.0)
    assert np.all(np.isnan(g)) and np.all(np.isnan(h))
    assert np.all(n == 0)


def test_bad_input_gives_nan_not_raise():
    pos, enu = _stations(5)
    g, h, _ = compute_dop("not positions", pos, enu, 0.0)
    assert g.shape == (5,)
    assert np.all(np.isnan(g)) and np.all(np.isnan(h))


def test_never_returns_zero():
    rng = np.random.default_rng(42)
    pos, enu = _stations(100)
    sats = _random_satellites(rng, 6)
    g, h, _ = compute_dop(sats, pos, enu, np.radians(10))
    assert not np.any(g == 0.0)
    assert not np.any(h == 0.0)


def test_dop_module_does_not_import_orekit():
    path = os.path.join(os.path.dirname(dop.__file__), "dop.py")
    with open(path) as handle:
        tree = ast.parse(handle.read())
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            names.add((node.module or "").split(".")[0])
    assert "orekit" not in names and "java" not in names and "org" not in names


def test_dop_statistic_without_nan():
    values = np.array([[1.0, 2.0], [3.0, 4.0]])
    expected = np.mean(values) + 3.0 * np.std(values, ddof=0)
    assert dop_statistic(values, 1.0e6) == pytest.approx(expected)


def test_dop_statistic_replaces_nan_with_penalty():
    values = np.array([1.0, np.nan, 3.0])
    penalty = 1000.0
    filled = np.array([1.0, penalty, 3.0])
    expected = filled.mean() + 3.0 * filled.std()
    result = dop_statistic(values, penalty)
    assert isinstance(result, float)
    assert result == pytest.approx(expected)
    assert np.isfinite(result)


def test_dop_statistic_all_nan_and_empty():
    assert dop_statistic(np.full(5, np.nan), 1.0e6) == pytest.approx(1.0e6)
    assert dop_statistic([], 1.0e6) == pytest.approx(1.0e6)


# ---------------------------------------------------------------------------
# dop_series and the cheap singular screen
# ---------------------------------------------------------------------------
def test_dop_series_equals_compute_dop_at_each_instant():
    rng = np.random.default_rng(7)
    pos, enu = _stations(50)
    series = np.stack([_random_satellites(rng, 12) for _ in range(6)])
    # one instant with a failed satellite (NaN) and one with no geometry
    series[2, 3] = np.nan
    minEl = np.radians(10.0)
    g, h, n = dop.dop_series(series, pos, enu, minEl)
    assert g.shape == h.shape == n.shape == (6, 50)
    for k in range(6):
        gk, hk, nk = compute_dop(series[k], pos, enu, minEl)
        np.testing.assert_array_equal(g[k], gk)
        np.testing.assert_array_equal(h[k], hk)
        np.testing.assert_array_equal(n[k], nk)


def test_dop_series_bad_stations_give_nan():
    series = np.zeros((3, 4, 3))
    g, h, n = dop.dop_series(series, np.zeros((5, 3)), "not vectors", 0.0)
    assert g.shape == (3, 5)
    assert np.all(np.isnan(g)) and np.all(np.isnan(h)) and np.all(n == 0)


def test_screen_skips_the_svd_for_good_geometry(monkeypatch):
    calls = []
    original = dop._non_singular

    def counting(A):
        calls.append(len(A))
        return original(A)

    monkeypatch.setattr(dop, "_non_singular", counting)
    rng = np.random.default_rng(3)
    pos, enu = _stations(80)
    g, _, _ = compute_dop(_random_satellites(rng, 40), pos, enu,
                          np.radians(10))
    assert np.any(np.isfinite(g))
    assert calls == []


def test_singular_geometry_goes_to_the_exact_test(monkeypatch):
    calls = []
    original = dop._non_singular

    def counting(A):
        calls.append(len(A))
        return original(A)

    monkeypatch.setattr(dop, "_non_singular", counting)
    pos, enu = _stations(10)
    p = 4
    sats = _place(pos[p], enu[p], np.full(4, np.radians(30.0)),
                  np.radians([0.0, 90.0, 180.0, 270.0]))
    g, h, _ = compute_dop(sats, pos[p:p + 1], enu[p:p + 1], np.radians(10))
    assert np.isnan(g[0]) and np.isnan(h[0])
    assert calls == [1]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_screen_gives_the_same_result_as_the_exact_test(monkeypatch, seed):
    # with SCREEN_LIMIT = 0 every matrix gets the exact SVD test, as before
    rng = np.random.default_rng(seed)
    pos, enu = _stations(80)
    series = [_random_satellites(rng, n) for n in (4, 5, 6, 8)]
    fast = dop.dop_series(series, pos, enu, np.radians(10))
    monkeypatch.setattr(dop, "SCREEN_LIMIT", 0.0)
    exact = dop.dop_series(series, pos, enu, np.radians(10))
    for a, b in zip(fast, exact):
        np.testing.assert_array_equal(a, b)


def test_condition_bound_holds():
    # trace(M) * trace(inverse(M)) is never below the condition number of
    # a symmetric positive definite matrix, so the screen is safe
    rng = np.random.default_rng(11)
    for _ in range(200):
        H = rng.normal(size=(rng.integers(4, 12), 4))
        M = H.T @ H
        s = np.linalg.svd(M, compute_uv=False)
        bound = np.trace(M) * np.trace(np.linalg.inv(M))
        assert bound >= s[0] / s[-1] * (1 - 1e-9)
