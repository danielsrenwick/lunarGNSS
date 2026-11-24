"""Tests for dv.py (pure numpy, synthetic orbits only)."""
import numpy as np
import pytest

import dv

# synthetic gravitational parameter, close to the lunar value (m^3/s^2)
MU = 4.9048695e12


def state_from_elements(a, e, i, raan, aop, nu, mu=MU):
    """Return position and velocity for Keplerian elements (true anomaly nu).

    Uses the perifocal formulas and the 3-1-3 rotation, independently of
    the code under test. nu can be an array.
    """
    nu = np.atleast_1d(np.asarray(nu, dtype=float))
    p = a * (1 - e * e)
    rMag = p / (1 + e * np.cos(nu))
    rPf = np.stack([rMag * np.cos(nu), rMag * np.sin(nu), 0 * nu], axis=-1)
    vPf = np.sqrt(mu / p) * np.stack([-np.sin(nu), e + np.cos(nu), 0 * nu],
                                     axis=-1)

    cO, sO = np.cos(raan), np.sin(raan)
    ci, si = np.cos(i), np.sin(i)
    cw, sw = np.cos(aop), np.sin(aop)
    rot = np.array([
        [cO * cw - sO * sw * ci, -cO * sw - sO * cw * ci, sO * si],
        [sO * cw + cO * sw * ci, -sO * sw + cO * cw * ci, -cO * si],
        [sw * si, cw * si, ci],
    ])
    return rPf @ rot.T, vPf @ rot.T


def normal(i, raan):
    """Unit orbit normal for inclination i and RAAN raan."""
    return np.array(
        [np.sin(raan) * np.sin(i), -np.cos(raan) * np.sin(i), np.cos(i)])


# ---------------------------------------------------------------------------
# osculating_elements
# ---------------------------------------------------------------------------
def test_osculating_elements_circular_orbit():
    a = 3000e3
    i = np.radians(55.0)
    raan = np.radians(40.0)
    r, v = state_from_elements(a, 0.0, i, raan, 0.0,
                               np.linspace(0, 2 * np.pi, 13))

    aOut, eOut, iOut, hOut = dv.osculating_elements(r, v, MU)

    assert aOut.shape == (13,)
    assert hOut.shape == (13, 3)
    np.testing.assert_allclose(aOut, a, rtol=1e-12)
    np.testing.assert_allclose(eOut, 0.0, atol=1e-12)
    np.testing.assert_allclose(iOut, i, atol=1e-12)
    np.testing.assert_allclose(hOut, np.tile(normal(i, raan), (13, 1)),
                               atol=1e-12)


def test_osculating_elements_eccentric_orbit():
    a = 12000e3
    e = 0.4
    i = np.radians(70.0)
    raan = np.radians(200.0)
    aop = np.radians(90.0)
    r, v = state_from_elements(a, e, i, raan, aop,
                               np.linspace(-3.0, 3.0, 25))

    aOut, eOut, iOut, hOut = dv.osculating_elements(r, v, MU)

    np.testing.assert_allclose(aOut, a, rtol=1e-10)
    np.testing.assert_allclose(eOut, e, atol=1e-12)
    np.testing.assert_allclose(iOut, i, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(hOut, axis=1), 1.0, atol=1e-12)
    np.testing.assert_allclose(hOut[0], normal(i, raan), atol=1e-12)


def test_osculating_elements_periapsis_by_hand():
    # at periapsis r = a (1 - e) and v = sqrt(mu (1 + e) / (a (1 - e)))
    a = 5000e3
    e = 0.2
    rp = a * (1 - e)
    vp = np.sqrt(MU * (1 + e) / rp)
    r = np.array([[rp, 0.0, 0.0]])
    v = np.array([[0.0, vp, 0.0]])

    aOut, eOut, iOut, hOut = dv.osculating_elements(r, v, MU)

    np.testing.assert_allclose(aOut, [a], rtol=1e-12)
    np.testing.assert_allclose(eOut, [e], atol=1e-12)
    np.testing.assert_allclose(iOut, [0.0], atol=1e-12)
    np.testing.assert_allclose(hOut, [[0.0, 0.0, 1.0]], atol=1e-12)


def test_osculating_elements_retrograde_inclination():
    i = np.radians(150.0)
    r, v = state_from_elements(4000e3, 0.1, i, 0.3, 0.2, [0.5])
    _, _, iOut, _ = dv.osculating_elements(r, v, MU)
    np.testing.assert_allclose(iOut, [i], atol=1e-12)


# ---------------------------------------------------------------------------
# plane_change_angle
# ---------------------------------------------------------------------------
def test_plane_change_angle_pure_raan_change():
    # equal inclinations, different RAAN: the old formula |i2 - i1| gives
    # zero, but the orbit planes are different
    i = np.radians(60.0)
    dRaan = np.radians(30.0)
    h0 = normal(i, 0.0)
    h1 = normal(i, dRaan)

    oldAngle = abs(i - i)
    expected = np.arccos(np.cos(i) ** 2 + np.sin(i) ** 2 * np.cos(dRaan))
    angle = dv.plane_change_angle(h0, h1)

    assert oldAngle == 0.0
    assert expected > np.radians(20.0)
    assert angle == pytest.approx(expected, abs=1e-12)


def test_plane_change_angle_pure_inclination_change():
    angle = dv.plane_change_angle(normal(0.4, 1.0), normal(0.5, 1.0))
    assert angle == pytest.approx(0.1, abs=1e-12)


def test_plane_change_angle_edges_and_scaling():
    z = np.array([0.0, 0.0, 1.0])
    assert dv.plane_change_angle(z, z) == 0.0
    assert dv.plane_change_angle(z, -z) == pytest.approx(np.pi)
    # normals that are not unit vectors give the same angle
    assert dv.plane_change_angle(5 * z, [0.0, 2.0, 2.0]) == pytest.approx(
        np.pi / 4)
    # rounding that pushes the dot product above 1 does not give NaN
    h = np.array([0.6, 0.8, 0.0]) * (1 + 1e-15)
    assert np.isfinite(dv.plane_change_angle(h, h))


def test_plane_change_angle_small_angle_is_accurate():
    # arccos(dot) would lose precision here
    angle = 1e-9
    h1 = np.array([0.0, np.sin(angle), np.cos(angle)])
    assert dv.plane_change_angle([0.0, 0.0, 1.0], h1) == pytest.approx(
        angle, rel=1e-6)


def test_plane_change_angle_vectorised():
    h0 = np.tile([0.0, 0.0, 1.0], (4, 1))
    angles = np.array([0.0, 0.1, 0.2, 0.3])
    h1 = np.stack([np.zeros(4), np.sin(angles), np.cos(angles)], axis=-1)
    np.testing.assert_allclose(dv.plane_change_angle(h0, h1), angles,
                               atol=1e-12)


# ---------------------------------------------------------------------------
# calc_dv
# ---------------------------------------------------------------------------
def test_calc_dv_zero_for_identical_orbits():
    a = np.array([2000e3, 5000e3, 30000e3])
    e = np.array([0.0, 0.1, 0.45])
    h = np.stack([normal(0.3, 0.2), normal(1.2, 3.0), normal(1.5, 5.0)])

    result = dv.calc_dv(a, e, h, a, e, h, MU)

    assert result.shape == (3,)
    assert np.all(np.isfinite(result))
    np.testing.assert_allclose(result, 0.0, atol=1e-9)


def test_calc_dv_coplanar_hohmann_matches_hand_value():
    # circular end orbit r1 = 2000 km back to circular start orbit
    # r2 = 2500 km. By hand (textbook Hohmann):
    #   dv1 = sqrt(mu/r1) (sqrt(2 r2 / (r1 + r2)) - 1)   = 84.70 m/s
    #   dv2 = sqrt(mu/r2) (1 - sqrt(2 r1 / (r1 + r2)))   = 80.11 m/s
    #   total                                            = 164.82 m/s
    r1 = 2000e3
    r2 = 2500e3
    z = [0.0, 0.0, 1.0]
    textbook = (np.sqrt(MU / r1) * (np.sqrt(2 * r2 / (r1 + r2)) - 1) +
                np.sqrt(MU / r2) * (1 - np.sqrt(2 * r1 /
                                                (r1 + r2)))) / 1000

    result = dv.calc_dv(r2, 0.0, z, r1, 0.0, z, MU)

    assert float(result) == pytest.approx(0.16481741507, rel=1e-9)
    assert float(result) == pytest.approx(textbook, rel=1e-12)


def test_calc_dv_increases_with_plane_angle():
    a = 3000e3
    angles = np.radians([0.0, 0.5, 1.0, 5.0, 20.0, 60.0])
    start = np.tile(normal(np.radians(45.0), 0.0), (angles.size, 1))
    end = np.stack([normal(np.radians(45.0), x) for x in angles])

    result = dv.calc_dv(np.full(angles.size, a), np.zeros(angles.size), start,
                        np.full(angles.size, 2900e3), np.zeros(angles.size),
                        end, MU)

    assert np.all(np.diff(result) > 0)


def test_calc_dv_pure_plane_change_matches_formula():
    # same circular orbit, plane rotated by angle d: dv = 2 v sin(d / 2)
    a = 2500e3
    d = np.radians(3.0)
    v = np.sqrt(MU / a)
    result = dv.calc_dv(a, 0.0, normal(0.5, 0.0), a, 0.0, normal(0.5 + d, 0.0),
                        MU)
    assert float(result) == pytest.approx(2 * v * np.sin(d / 2) / 1000,
                                          rel=1e-9)


def test_calc_dv_raan_change_is_not_free():
    # the old model gave zero for a pure RAAN change at equal inclination
    a = 2500e3
    i = np.radians(60.0)
    result = dv.calc_dv(a, 0.0, normal(i, 0.0), a, 0.0,
                        normal(i, np.radians(10.0)), MU)
    assert float(result) > 0.01


@pytest.mark.parametrize("end_a,end_e", [(-1e6, 0.1), (2000e3, 1.0),
                                         (2000e3, 1.5), (float("nan"), 0.1),
                                         (2000e3, float("nan"))])
def test_calc_dv_invalid_orbit_gives_nan(end_a, end_e):
    z = [0.0, 0.0, 1.0]
    result = dv.calc_dv(2000e3, 0.1, z, end_a, end_e, z, MU)
    assert np.isnan(result)


def test_calc_dv_invalid_satellite_does_not_affect_others():
    z = np.tile([0.0, 0.0, 1.0], (2, 1))
    result = dv.calc_dv([2000e3, 2000e3], [0.0, 0.0], z, [2000e3, -1.0],
                        [0.0, 0.0], z, MU)
    assert result[0] == pytest.approx(0.0, abs=1e-12)
    assert np.isnan(result[1])


# ---------------------------------------------------------------------------
# eccentricity vector and apsidal turn
# ---------------------------------------------------------------------------
def e_vector(e, i, raan, aop):
    """Eccentricity vector by hand: e times the unit vector to periapsis."""
    return e * np.array([
        np.cos(raan) * np.cos(aop) - np.sin(raan) * np.sin(aop) * np.cos(i),
        np.sin(raan) * np.cos(aop) + np.cos(raan) * np.sin(aop) * np.cos(i),
        np.sin(aop) * np.sin(i),
    ])


def apsidal_cost(a, e, dw, mu=MU):
    """Classic cost (km/s) to turn the line of apsides by dw."""
    p = a * (1 - e * e)
    return 2 * np.sqrt(mu / p) * e * np.sin(dw / 2) / 1000


def test_eccentricity_vector_points_to_periapsis():
    a, e, i, raan, aop = 9000e3, 0.3, 0.7, 1.1, 2.0
    r, v = state_from_elements(a, e, i, raan, aop, np.linspace(-3, 3, 9))
    eVec = dv.eccentricity_vector(r, v, MU)
    assert eVec.shape == (9, 3)
    np.testing.assert_allclose(eVec, np.tile(e_vector(e, i, raan, aop),
                                             (9, 1)), atol=1e-12)
    # osculating_elements() gives the length of the same vector
    _, eOut, _, _ = dv.osculating_elements(r, v, MU)
    np.testing.assert_array_equal(eOut, np.linalg.norm(eVec, axis=-1))


def test_apsidal_rotation_angle_in_one_plane():
    z = np.array([0.0, 0.0, 1.0])
    for dw in (0.0, 0.1, 1.0, np.pi / 2, 3.0, np.pi):
        e1 = 0.2 * np.array([np.cos(dw), np.sin(dw), 0.0])
        angle = dv.apsidal_rotation_angle([0.5, 0.0, 0.0], e1, z, z)
        assert float(angle) == pytest.approx(dw, abs=1e-12)
    # the sign of the turn does not matter
    angle = dv.apsidal_rotation_angle([1.0, 0.0, 0.0], [0.0, -1.0, 0.0], z, z)
    assert float(angle) == pytest.approx(np.pi / 2)


def test_apsidal_rotation_angle_ignores_a_pure_plane_change():
    # periapsis at the ascending node: an inclination change turns the
    # eccentricity vector with the plane, but not in the plane
    e = 0.2
    raan = 0.4
    e0 = e_vector(e, 0.5, raan, 0.0)
    e1 = e_vector(e, 0.8, raan, 0.0)
    np.testing.assert_allclose(e0, e1, atol=1e-15)
    angle = dv.apsidal_rotation_angle(e0, e1, normal(0.5, raan),
                                      normal(0.8, raan))
    assert float(angle) == pytest.approx(0.0, abs=1e-12)

    # periapsis at 90 deg from the node: the vector turns by 0.3 rad in
    # space, but the periapsis stays at the same place in the orbit
    e0 = e_vector(e, 0.5, raan, np.pi / 2)
    e1 = e_vector(e, 0.8, raan, np.pi / 2)
    assert np.degrees(np.arccos(e0 @ e1 / e**2)) == pytest.approx(
        np.degrees(0.3))
    angle = dv.apsidal_rotation_angle(e0, e1, normal(0.5, raan),
                                      normal(0.8, raan))
    assert float(angle) == pytest.approx(0.0, abs=1e-12)


def test_apsidal_rotation_angle_with_plane_and_apsidal_change():
    # inclination 0.5 -> 0.6 and argument of periapsis 1.0 -> 1.25
    raan = 2.0
    e0 = e_vector(0.1, 0.5, raan, 1.0)
    e1 = e_vector(0.3, 0.6, raan, 1.25)
    angle = dv.apsidal_rotation_angle(e0, e1, normal(0.5, raan),
                                      normal(0.6, raan))
    assert float(angle) == pytest.approx(0.25, abs=1e-12)


def test_apsidal_rotation_angle_circular_orbit_is_zero():
    z = [0.0, 0.0, 1.0]
    tilted = normal(0.3, 0.1)
    for e0, e1 in (([0.0, 0.0, 0.0], [0.1, 0.0, 0.0]),
                   ([0.1, 0.0, 0.0], [0.0, 0.0, 0.0]),
                   ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])):
        angle = dv.apsidal_rotation_angle(e0, e1, z, tilted)
        assert float(angle) == 0.0


def test_apsidal_rotation_angle_vectorised():
    z = np.tile([0.0, 0.0, 1.0], (3, 1))
    dw = np.array([0.0, 0.5, 2.0])
    e0 = np.tile([0.1, 0.0, 0.0], (3, 1))
    e1 = 0.1 * np.stack([np.cos(dw), np.sin(dw), np.zeros(3)], axis=-1)
    np.testing.assert_allclose(dv.apsidal_rotation_angle(e0, e1, z, z), dw,
                               atol=1e-12)


def test_calc_dv_apsides_turned_by_180_deg():
    # equal a, e and plane, periapses opposite: the old model gave 0.
    # dv = 2 sqrt(mu / p) e sin(90 deg) = 2 sqrt(mu / p) e
    a, e = 10000e3, 0.3
    z = [0.0, 0.0, 1.0]
    old = dv.calc_dv(a, e, z, a, e, z, MU)
    result = dv.calc_dv(a, e, z, a, e, z, MU, start_e_vector=[e, 0.0, 0.0],
                        end_e_vector=[-e, 0.0, 0.0])
    p = a * (1 - e * e)
    expected = 2 * np.sqrt(MU / p) * e / 1000
    assert float(old) == pytest.approx(0.0, abs=1e-12)
    assert float(result) == pytest.approx(expected, rel=1e-12)
    # by hand: p = 9100 km, sqrt(mu / p) = 734.16 m/s, 2 x 0.3 x that
    assert float(result) == pytest.approx(0.440498, rel=1e-5)


def test_calc_dv_without_apsidal_turn_is_bit_identical():
    # different a and e, the same plane and the same periapsis direction:
    # the apsidal angle is exactly 0 and the old value is kept bit for bit
    a0 = np.array([5000e3, 12000e3, 30000e3])
    a1 = np.array([5010e3, 11990e3, 30200e3])
    e0 = np.array([0.0, 0.2, 0.45])
    e1 = np.array([0.001, 0.21, 0.44])
    h = np.stack([normal(0.3, 0.2), normal(1.2, 3.0), normal(1.5, 5.0)])
    v0 = np.stack([e_vector(1.0, 0.3, 0.2, 0.5), e_vector(1.0, 1.2, 3.0, 2.0),
                   e_vector(1.0, 1.5, 5.0, 4.0)])

    old = dv.calc_dv(a0, e0, h, a1, e1, h, MU)
    new = dv.calc_dv(a0, e0, h, a1, e1, h, MU, start_e_vector=v0,
                     end_e_vector=v0 * 2)
    assert np.all(old > 0)
    assert [x.hex() for x in new] == [x.hex() for x in old]


def test_calc_dv_plane_change_without_apsidal_turn():
    # periapsis on the line of nodes, RAAN unchanged, inclination changed:
    # the periapsis does not move in the plane, so only rounding is added
    a, e = 12000e3, 0.2
    h0, h1 = normal(1.2, 3.0), normal(1.25, 3.0)
    v0 = e_vector(e, 1.2, 3.0, 0.0)
    v1 = e_vector(e, 1.25, 3.0, 0.0)
    old = dv.calc_dv(a, e, h0, 11990e3, e, h1, MU)
    new = dv.calc_dv(a, e, h0, 11990e3, e, h1, MU, start_e_vector=v0,
                     end_e_vector=v1)
    assert float(new) == pytest.approx(float(old), rel=1e-13)


def test_calc_dv_needs_both_eccentricity_vectors():
    z = [0.0, 0.0, 1.0]
    with pytest.raises(ValueError):
        dv.calc_dv(5e6, 0.1, z, 5e6, 0.1, z, MU, start_e_vector=[1, 0, 0])


def test_calc_dv_circular_orbit_has_no_apsidal_cost():
    z = [0.0, 0.0, 1.0]
    result = dv.calc_dv([5e6, 5e6], [0.0, 0.0], [z, z], [5e6, 5e6],
                        [0.0, 0.0], [z, z], MU,
                        start_e_vector=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
                        end_e_vector=[[0.0, 0.0, 0.0], [1e-9, 0.0, 0.0]])
    assert np.all(np.isfinite(result))
    np.testing.assert_array_equal(result, [0.0, 0.0])


def test_calc_dv_plane_change_and_apsidal_turn_together():
    # equal a and e, inclination 0.5 -> 0.55, periapsis 1.0 -> 1.2 rad
    a, e, raan = 8000e3, 0.2, 0.7
    h0, h1 = normal(0.5, raan), normal(0.55, raan)
    v0 = e_vector(e, 0.5, raan, 1.0)
    v1 = e_vector(e, 0.55, raan, 1.2)
    planeOnly = dv.calc_dv(a, e, h0, a, e, h1, MU)
    result = dv.calc_dv(a, e, h0, a, e, h1, MU, start_e_vector=v0,
                        end_e_vector=v1)
    assert float(result) == pytest.approx(
        float(planeOnly) + apsidal_cost(a, e, 0.2), rel=1e-12)
    # the plane change part is the combined burn at apoapsis
    va = np.sqrt(MU * (1 - e) / (a * (1 + e)))
    assert float(planeOnly) == pytest.approx(
        2 * va * np.sin(0.025) / 1000, rel=1e-9)


def test_calc_dv_uses_the_mean_eccentricity_for_the_apsidal_turn():
    z = [0.0, 0.0, 1.0]
    a = 9000e3
    result = dv.calc_dv(a, 0.1, z, a, 0.3, z, MU,
                        start_e_vector=[1.0, 0.0, 0.0],
                        end_e_vector=[0.0, 1.0, 0.0])
    hohmann = dv.calc_dv(a, 0.1, z, a, 0.3, z, MU)
    assert float(result) == pytest.approx(
        float(hohmann) + apsidal_cost(a, 0.2, np.pi / 2), rel=1e-12)


# ---------------------------------------------------------------------------
# station_keeping_dv with a turning line of apsides
# ---------------------------------------------------------------------------
def kepler_states(times, a, e, i, raan, aop, mu=MU):
    """Two-body states at the given times; aop can change with time.

    The mean anomaly grows at the Keplerian rate; Kepler's equation is
    solved by Newton iteration.
    """
    times = np.asarray(times, dtype=float)
    aop = np.broadcast_to(np.asarray(aop, dtype=float), times.shape)
    meanAnomaly = np.sqrt(mu / a**3) * times
    E = meanAnomaly.copy()
    for _ in range(50):
        E = E - (E - e * np.sin(E) - meanAnomaly) / (1 - e * np.cos(E))
    nu = 2 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2),
                        np.sqrt(1 - e) * np.cos(E / 2))
    pos = np.empty((times.size, 3))
    vel = np.empty((times.size, 3))
    for k in range(times.size):
        r, v = state_from_elements(a, e, i, raan, aop[k], nu[k], mu)
        pos[k], vel[k] = r[0], v[0]
    return pos, vel


def test_station_keeping_dv_charges_a_slow_apsidal_turn():
    # the periapsis turns at a constant rate, by 5 deg from the first to
    # the last sample; a, e and the plane stay the same
    a, e, i, raan = 8000e3, 0.3, np.radians(50.0), 0.4
    times = np.arange(0.0, 14 * 86400.0, 900.0)
    span = times[-1] - times[0]
    dw = np.radians(5.0)
    aop = 1.0 + dw * times / span
    pos, vel = kepler_states(times, a, e, i, raan, aop)
    period = 2 * np.pi * np.sqrt(a**3 / MU)

    result = dv.correction_dv(times, pos[:, None], vel[:, None],
                              np.array([period]), MU, 2)

    # the only cost is the apsidal turn. The fit of the components of a
    # turning vector gives the ends of a chord, not of the arc, so the
    # cost is too large by at most about dw^2 / 60 (1.3e-4 here)
    assert result.shape == (1,)
    assert result[0] == pytest.approx(apsidal_cost(a, e, dw), rel=2e-4)
    # by hand: p = 7280 km, sqrt(mu / p) = 820.8 m/s,
    # 2 x 820.8 x 0.3 x sin(2.5 deg) = 21.5 m/s
    assert result[0] == pytest.approx(0.0215, rel=1e-2)

    # the same orbit without the turn costs nothing
    pos, vel = kepler_states(times, a, e, i, raan, 1.0)
    still = dv.station_keeping_dv(times, pos[:, None], vel[:, None],
                                  np.array([period]), MU, 2)
    assert still[0] == pytest.approx(0.0, abs=1e-9)


def test_station_keeping_dv_circular_orbit_gives_no_nan():
    # e = 0 exactly: the eccentricity vector has no direction
    a, i = 6000e3, 0.9
    times = np.arange(0.0, 2 * 86400.0, 600.0)
    pos, vel = kepler_states(times, a, 0.0, i, 0.2, 0.0)
    period = 2 * np.pi * np.sqrt(a**3 / MU)
    result = dv.station_keeping_dv(times, pos[:, None], vel[:, None],
                                   np.array([period]), MU, 2)
    assert np.isfinite(result[0])
    assert result[0] == pytest.approx(0.0, abs=1e-9)


def test_station_keeping_dv_node_drift_turns_the_apsides_by_cos_i():
    # the RAAN drifts by 2 deg and the argument of periapsis is constant.
    # The argument of periapsis is measured from the equator, not from the
    # line where the two planes cross. In the start plane, the periapsis
    # therefore turns by about dRAAN cos(i) (exactly dRAAN for i = 0, where
    # only RAAN + aop has a meaning), and this turn has a cost.
    # Two more satellites (RAAN 120 and 240 deg) do not drift. To turn all
    # three about the pole would cost two satellites the turn, so the
    # cheapest common turn is 0 and the first satellite pays its whole
    # drift. The node drift also moves it by dRAAN cos(i) along the orbit;
    # the mean of the three is 1/3 of this, so its phase error is 2/3 of
    # it, and the other two have 1/3 each (phase_dv)
    a, e, i = 8000e3, 0.3, np.radians(50.0)
    times = np.arange(0.0, 14 * 86400.0, 900.0)
    span = times[-1] - times[0]
    shift = np.radians(2.0)
    raan = shift * times / span
    pos = np.empty((times.size, 3, 3))
    vel = np.empty((times.size, 3, 3))
    for k, t in enumerate(times):
        for j, node in enumerate((raan[k], 2 * np.pi / 3, 4 * np.pi / 3)):
            pos[k, j], vel[k, j] = [x[0] for x in kepler_states(
                [t], a, e, i, node, 1.0)]
    period = 2 * np.pi * np.sqrt(a**3 / MU)

    result = dv.correction_dv(times, pos, vel, np.array([period] * 3), MU,
                              0.5)

    h0, h1 = normal(i, 0.0), normal(i, shift)
    v0, v1 = e_vector(e, i, 0.0, 1.0), e_vector(e, i, shift, 1.0)
    angle = float(dv.apsidal_rotation_angle(v0, v1, h0, h1))
    assert angle == pytest.approx(shift * np.cos(i), rel=1e-3)
    planeOnly = float(dv.calc_dv(a, e, h0, a, e, h1, MU))
    phase = (2.0 / 3.0) * a * shift * np.cos(i) / span / 1000
    assert result[0] == pytest.approx(
        planeOnly + apsidal_cost(a, e, angle) + phase * 2 / 3, rel=1e-3)
    assert result[0] > 1.3 * planeOnly
    np.testing.assert_allclose(result[1:], phase / 3, rtol=1e-3)


@pytest.mark.filterwarnings("error")
def test_station_keeping_dv_short_runs_and_a_nan_satellite():
    # one, two and three samples, a period longer than the run and a NaN
    # period: no warning, the turning and the circular orbit stay finite,
    # and a satellite with a NaN sample is NaN without changing the others
    a = 8000e3
    period = 2 * np.pi * np.sqrt(a**3 / MU)
    for count in (1, 2, 3):
        times = np.arange(count) * 900.0
        p1, v1 = kepler_states(times, a, 0.2, 0.5, 0.1, 1.0 + 1e-6 * times)
        p2, v2 = kepler_states(times, a, 0.0, 0.5, 0.1, 0.0)
        p3, v3 = p1.copy(), v1.copy()
        p3[0] = np.nan
        pos, vel = np.stack([p1, p2, p3], 1), np.stack([v1, v2, v3], 1)
        for per in (period, 1e9, np.nan):
            result = dv.station_keeping_dv(times, pos, vel,
                                           np.array([per] * 3), MU, 2)
            assert np.all(np.isfinite(result[:2]))
            assert np.isnan(result[2])
            alone = dv.station_keeping_dv(times, pos[:, :2], vel[:, :2],
                                          np.array([per] * 2), MU, 2)
            np.testing.assert_array_equal(result[:2], alone)
            if count == 1:
                # one sample: nothing has drifted
                np.testing.assert_array_equal(result[:2], [0.0, 0.0])


# ---------------------------------------------------------------------------
# delta v as a rate per year
# ---------------------------------------------------------------------------
def test_year_is_a_julian_year():
    assert dv.YEAR == 31557600.0


def test_per_year_divides_by_the_span_and_multiplies_by_a_year():
    # 14 days of samples every 900 s: the span is 14 days less one step
    times = np.arange(0.0, 14 * 86400.0, 900.0)
    span = 14 * 86400.0 - 900.0
    result = dv.per_year(np.array([0.0, 0.01, np.nan]), times)
    np.testing.assert_array_equal(result[:2],
                                  [0.0, 0.01 * (31557600.0 / span)])
    # a NaN stays NaN, so the caller can still give it the penalty
    assert np.isnan(result[2])
    # the span is from the first to the last sample time, not from 0
    shifted = dv.per_year(0.02, times + 5000.0)
    assert float(shifted) == 0.02 * (dv.YEAR / span)
    # a span of exactly one year gives the correction itself
    assert float(dv.per_year(0.3, [0.0, dv.YEAR])) == 0.3


def test_per_year_with_one_sample_keeps_the_correction():
    # one sample: nothing can drift, and 0 / 0 must not give NaN
    np.testing.assert_array_equal(dv.per_year([0.0, 0.0], [0.0]), [0.0, 0.0])
    assert np.isnan(dv.per_year([np.nan], [100.0])[0])


def test_station_keeping_dv_is_the_correction_per_year(monkeypatch):
    # calc_dv is replaced by a fake that gives a known correction, so the
    # test sees only the conversion
    monkeypatch.setattr(dv, "calc_dv",
                        lambda *args, **kwargs: np.array([0.05, np.nan]))
    times = np.arange(0.0, 2 * 86400.0, 600.0)
    pos, vel = kepler_states(times, 8000e3, 0.1, 0.5, 0.2, 1.0)
    pos, vel = np.stack([pos, pos], 1), np.stack([vel, vel], 1)
    period = 2 * np.pi * np.sqrt(8000e3**3 / MU)
    result = dv.station_keeping_dv(times, pos, vel, np.array([period] * 2),
                                   MU, 2)
    assert result[0] == 0.05 * (dv.YEAR / (times[-1] - times[0]))
    assert np.isnan(result[1])


def linear_inclination_drift(days, rate, a=6000e3, e=0.0,
                             i=np.radians(55.0), step=900.0):
    """States of one satellite whose inclination drifts at `rate` rad/s,
    linear in time, sampled every `step` s below `days` days. (A node
    drift of one satellite alone is free: see common_node_rotation.)"""
    times = np.arange(0.0, days * 86400.0, step)
    pos = np.empty((times.size, 3))
    vel = np.empty((times.size, 3))
    for k, t in enumerate(times):
        p, v = kepler_states([t], a, e, i + rate * t, 0.3, 1.0)
        pos[k], vel[k] = p[0], v[0]
    period = 2 * np.pi * np.sqrt(a**3 / MU)
    return times, pos[:, None], vel[:, None], np.array([period])


def test_same_linear_drift_over_14_and_28_days_gives_the_same_rate():
    # the inclination drifts by 0.1 deg per day, the same drift in both
    # runs. The 28-day run needs about twice the correction of the 14-day
    # run, but the rate per year is the same. The plane change costs
    # 2 v sin(angle / 2), which is not exactly linear in the angle, so the
    # two rates agree to about angle^2 / 24 (1e-4 here), not exactly
    rate = np.radians(0.1) / 86400.0
    runs = {}
    for days in (14, 28):
        args = linear_inclination_drift(days, rate)
        runs[days] = (dv.correction_dv(*args, MU, 2)[0],
                      dv.station_keeping_dv(*args, MU, 2)[0], args[0])
    total14, rate14, times14 = runs[14]
    total28, rate28, times28 = runs[28]
    assert total28 / total14 == pytest.approx(
        (times28[-1] / times14[-1]), rel=1e-3)
    assert rate28 == pytest.approx(rate14, rel=2e-4)

    # the rate by hand: the plane turns by the change of i, so the cost per
    # year is v x (0.1 deg per day x 365.25 days) for v = sqrt(mu / a) =
    # 904.2 m/s: 0.576 km/s per year
    v = np.sqrt(MU / 6000e3)
    byHand = v * np.radians(0.1 * 365.25) / 1000
    assert rate14 == pytest.approx(byHand, rel=1e-2)
    assert rate14 == pytest.approx(0.576, rel=1e-2)


def test_same_linear_semi_major_axis_drift_gives_the_same_rate():
    # a coplanar circular orbit whose radius drops by 2 m per day: the
    # Hohmann cost is about |da| v / (2 a) for a small da, linear in the
    # drift, so the 14-day and the 28-day rates agree closely
    mu, a0 = MU, 6000e3
    rates = []
    for days in (14, 28):
        times = np.arange(0.0, days * 86400.0, 900.0)
        radius = a0 - 2.0 * times / 86400.0
        n = np.sqrt(mu / radius**3)
        # the phase is the integral of the mean motion, so the samples lie
        # on circles; only the radius matters for the elements here
        u = np.cumsum(np.concatenate([[0.0], n[:-1] * 900.0]))
        pos = np.stack([radius * np.cos(u), radius * np.sin(u),
                        np.zeros_like(u)], -1)
        speed = np.sqrt(mu / radius)
        vel = np.stack([-speed * np.sin(u), speed * np.cos(u),
                        np.zeros_like(u)], -1)
        period = 2 * np.pi * np.sqrt(a0**3 / mu)
        rates.append(dv.station_keeping_dv(times, pos[:, None], vel[:, None],
                                           np.array([period]), mu, 2)[0])
    assert rates[1] == pytest.approx(rates[0], rel=1e-4)
    # by hand: 2 m per day for a year is 730.5 m, and 730.5 v / (2 a)
    # with v = 904.2 m/s and a = 6000 km is 0.055 m/s per year
    byHand = 2.0 * 365.25 * np.sqrt(mu / a0) / (2 * a0) / 1000
    assert rates[0] == pytest.approx(byHand, rel=1e-3)


# ---------------------------------------------------------------------------
# common turn about the pole and phase drift (the Walker slots)
# ---------------------------------------------------------------------------
TIMES14 = np.arange(0.0, 14 * 86400.0, 900.0)


def walker_circular(times, a, inc, raan0, raan_shift, u0, u_extra,
                    mu=MU):
    """Circular orbits of S satellites, (T, S, 3) positions and velocities.

    Satellite j has the RAAN raan0[j] + raan_shift[j] * t / span and the
    argument of latitude u0[j] + n t + u_extra[j] * t / span. The velocity
    is the circular velocity in the current plane, so the osculating
    elements are a, e = 0 and the given plane at each sample; u_extra
    changes only the phase along the orbit, not a.
    """
    times = np.asarray(times, dtype=float)
    span = times[-1] - times[0]
    n = np.sqrt(mu / a**3)
    S = len(raan0)
    pos = np.empty((times.size, S, 3))
    vel = np.empty((times.size, S, 3))
    for j in range(S):
        raan = raan0[j] + raan_shift[j] * times / span
        u = u0[j] + n * times + u_extra[j] * times / span
        node = np.stack([np.cos(raan), np.sin(raan), 0 * raan], -1)
        side = np.stack([-np.sin(raan) * np.cos(inc),
                         np.cos(raan) * np.cos(inc),
                         np.sin(inc) + 0 * raan], -1)
        pos[:, j] = a * (np.cos(u)[:, None] * node +
                         np.sin(u)[:, None] * side)
        vel[:, j] = a * n * (-np.sin(u)[:, None] * node +
                             np.cos(u)[:, None] * side)
    periods = np.full(S, 2 * np.pi * np.sqrt(a**3 / mu))
    return pos, vel, periods


def walker_layout(planes, per_plane, f=1):
    """Initial RAAN and argument of latitude of a Walker pattern."""
    t = planes * per_plane
    raan0 = [2 * np.pi * x / planes for x in range(planes)
             for _ in range(per_plane)]
    u0 = [2 * np.pi * y / per_plane + 2 * np.pi * f * x / t
          for x in range(planes) for y in range(per_plane)]
    return np.array(raan0), np.array(u0)


def test_node_angle_and_rotate_about_z():
    for raan in (0.3, 2.0, -2.5):
        assert float(dv.node_angle(normal(0.7, raan))) == pytest.approx(raan)
    turned = dv.rotate_about_z(normal(0.7, 0.3), 0.5)
    np.testing.assert_allclose(turned, normal(0.7, 0.8), atol=1e-15)
    np.testing.assert_allclose(
        dv.rotate_about_z(np.array([[1.0, 0.0, 2.0]]), np.pi / 2),
        [[0.0, 1.0, 2.0]], atol=1e-15)


def test_common_node_rotation_is_a_circular_mean():
    i = np.radians(60.0)
    start = np.array([normal(i, 0.0), normal(i, 2.0)])
    # +179 deg and -179 deg (the same as +181 deg) have the mean 180 deg,
    # not 0
    end = np.array([normal(i, np.radians(179.0)),
                    normal(i, 2.0 + np.radians(181.0))])
    turn = dv.common_node_rotation(start, end, [True, True])
    assert abs(turn) == pytest.approx(np.pi, abs=1e-12)
    # 10 deg and 20 deg give 15 deg
    end = np.array([normal(i, np.radians(10.0)),
                    normal(i, 2.0 + np.radians(20.0))])
    assert dv.common_node_rotation(start, end, [True, True]) == (
        pytest.approx(np.radians(15.0), abs=1e-12))
    # an excluded satellite does not count, and no satellite gives 0
    assert dv.common_node_rotation(start, end, [True, False]) == (
        pytest.approx(np.radians(10.0), abs=1e-12))
    assert dv.common_node_rotation(start, end, [False, False]) == 0.0
    # an equatorial plane has no node and no weight
    flat = np.array([[0.0, 0.0, 1.0]])
    assert dv.common_node_rotation(
        np.vstack([start[:1], flat]), np.vstack([end[:1], flat]),
        [True, True]) == pytest.approx(np.radians(10.0), abs=1e-12)


def test_phase_angles_grow_linearly_on_a_keplerian_orbit():
    # e = 0.4: the true anomaly does not grow linearly, the mean anomaly
    # does. The phase is then L = W + w + M, also across many orbits
    a, e, i = 9000e3, 0.4, np.radians(30.0)
    period = 2 * np.pi * np.sqrt(a**3 / MU)
    times = np.arange(0.0, 5 * period, 600.0)
    pos, vel = kepler_states(times, a, e, i, 0.7, 1.1)
    phase, incl = dv.phase_angles(times, pos, vel, MU, period)
    n = 2 * np.pi / period
    np.testing.assert_allclose(phase - phase[0], n * times, atol=1e-9)
    assert incl == pytest.approx(i)
    # the unwrap does not need the period when the samples are close
    phase2, _ = dv.phase_angles(times, pos, vel, MU, np.nan)
    np.testing.assert_allclose(phase2 - phase2[0], n * times, atol=1e-9)


def test_phase_angles_of_an_equatorial_orbit_have_no_nan():
    a = 7000e3
    times = np.arange(0.0, 86400.0, 900.0)
    pos, vel, periods = walker_circular(times, a, 0.0, [0.0], [0.0], [0.3],
                                        [0.0])
    phase, incl = dv.phase_angles(times, pos[:, 0], vel[:, 0], MU,
                                  periods[0])
    assert np.all(np.isfinite(phase)) and incl == 0.0
    np.testing.assert_allclose(phase - phase[0],
                               2 * np.pi * times / periods[0], atol=1e-9)


def test_phase_angles_see_a_node_turn_by_cos_i():
    # the node turns by 3 deg, u does not change: the satellite moves by
    # 3 deg x cos(i) along the orbit
    a, i = 7000e3, np.radians(55.0)
    times = TIMES14
    shift = np.radians(3.0)
    pos, vel, periods = walker_circular(times, a, i, [0.4], [shift], [0.0],
                                        [0.0])
    phase, _ = dv.phase_angles(times, pos[:, 0], vel[:, 0], MU, periods[0])
    nominal = 2 * np.pi * times / periods[0]
    np.testing.assert_allclose(phase - phase[0] - nominal,
                               shift * np.cos(i) * times / times[-1],
                               atol=1e-9)


def test_phase_dv_matches_the_formula():
    # 0.01 rad in 14 days at a = 6000 km: (2/3) x 6e6 x 0.01 / 1209600
    # = 0.0331 m/s
    span = 14 * 86400.0
    assert float(dv.phase_dv(6000e3, -0.01, span)) == pytest.approx(
        (2.0 / 3.0) * 6000e3 * 0.01 / span / 1000)
    assert float(dv.phase_dv(6000e3, 0.01, span)) == pytest.approx(
        3.307e-5, rel=1e-3)
    np.testing.assert_array_equal(dv.phase_dv([6e6, 7e6], [0.1, 0.2], 0.0),
                                  [0.0, 0.0])


@pytest.mark.parametrize("e", [0.0, 0.2])
def test_common_node_drift_of_all_planes_costs_nothing(e):
    # 3 planes of 2 satellites, all nodes turn by 2 deg about the pole in
    # 14 days. The Walker pattern stays the same, so the cost is 0. Without
    # the common turn, each satellite paid a plane change of
    # 2 deg x sin(55 deg) (about 22 m/s for e = 0, 18 m/s for e = 0.2)
    a, i = 8000e3, np.radians(55.0)
    shift = np.radians(2.0)
    raan0, u0 = walker_layout(3, 2)
    times = np.arange(0.0, 14 * 86400.0, 1800.0)
    if e == 0.0:
        pos, vel, periods = walker_circular(times, a, i, raan0,
                                            [shift] * 6, u0, [0.0] * 6)
    else:
        # eccentric orbits: the line of apsides turns with the plane
        span = times[-1] - times[0]
        n = np.sqrt(MU / a**3)
        pos = np.empty((times.size, 6, 3))
        vel = np.empty((times.size, 6, 3))
        for j in range(6):
            for k, t in enumerate(times):
                p, v = kepler_states([t + u0[j] / n], a, e, i,
                                     raan0[j] + shift * t / span, 0.5)
                pos[k, j], vel[k, j] = p[0], v[0]
        periods = np.full(6, 2 * np.pi / n)

    result = dv.correction_dv(times, pos, vel, periods, MU, 2)
    # the fit of the normal (tangent_coordinates) is exact for a turn on a
    # great circle, but a node turn moves the normal on a cone about the
    # pole, and the fit of the components of the eccentricity vector gives
    # a chord. Less than 1e-6 km/s (1 mm/s) stays for e = 0.2, which is
    # 5e-5 of the old cost
    np.testing.assert_allclose(result, 0.0, atol=1e-9 if e == 0.0 else 1e-6)

    planeOnly = float(dv.calc_dv(a, e, normal(i, 0.0), a, e,
                                 normal(i, shift), MU))
    assert planeOnly > 0.015


def test_one_plane_turning_differently_is_charged():
    # planes 1 and 2 turn by 1 deg, plane 3 by 1.6 deg. The cheapest
    # common turn is 1 deg: then 4 satellites need no plane change and 2
    # need 0.6 deg (the circular mean, 1.2 deg, would cost all 6). Each
    # satellite pays the plane change of its node change less the common
    # turn, and the phase error (node change - common turn) cos(i)
    # relative to the others
    a, i = 7000e3, np.radians(55.0)
    raan0, u0 = walker_layout(3, 2)
    shifts = np.radians([1.0, 1.0, 1.0, 1.0, 1.6, 1.6])
    times = TIMES14
    span = times[-1] - times[0]
    pos, vel, periods = walker_circular(times, a, i, raan0, shifts, u0,
                                        [0.0] * 6)

    result = dv.correction_dv(times, pos, vel, periods, MU, 2)

    rest = shifts - np.radians(1.0)
    phase = np.cos(i) * rest
    phase = phase - np.mean(phase)
    expected = [float(dv.calc_dv(a, 0.0, normal(i, 0.0), a, 0.0,
                                 normal(i, x), MU)) for x in rest]
    expected = np.array(expected) + (2.0 / 3.0) * a * np.abs(
        phase) / span / 1000
    # the fit turns the normal on a great circle, not on the cone about
    # the pole, so the costs agree to about 2e-5; the search finds the
    # turn to about 1e-9 rad
    np.testing.assert_allclose(result, expected, rtol=5e-5, atol=1e-8)
    # the plane that turns differently pays the most
    assert result[4] > 100 * result[0] > 0.0

    # the circular mean of the node changes is a worse common turn
    mean = np.arctan2(np.sum(np.sin(shifts)), np.sum(np.cos(shifts)))
    atMean = sum(float(dv.calc_dv(a, 0.0, normal(i, 0.0), a, 0.0,
                                  normal(i, x), MU)) for x in shifts - mean)
    assert atMean > 1.3 * np.sum(expected)


def test_common_drift_along_the_orbits_costs_nothing():
    # every satellite moves 0.05 rad ahead of its nominal motion in 14
    # days: the slots move together, so nothing is charged
    a, i = 7000e3, np.radians(55.0)
    raan0, u0 = walker_layout(2, 3)
    pos, vel, periods = walker_circular(TIMES14, a, i, raan0, [0.0] * 6,
                                        u0, [0.05] * 6)
    result = dv.correction_dv(TIMES14, pos, vel, periods, MU, 2)
    np.testing.assert_allclose(result, 0.0, atol=1e-12)


def test_one_satellite_drifting_ahead_is_charged_with_the_formula():
    # satellite 0 of 6 moves 0.02 rad ahead of its slot in 14 days. The
    # mean drift is 0.02 / 6, so the phase errors are 0.02 x 5 / 6 for
    # satellite 0 and -0.02 / 6 for the others:
    #   dv = (2 / 3) a |phase error| / span
    a, i = 7000e3, np.radians(55.0)
    raan0, u0 = walker_layout(2, 3)
    extra = [0.02, 0.0, 0.0, 0.0, 0.0, 0.0]
    times = TIMES14
    span = times[-1] - times[0]
    pos, vel, periods = walker_circular(times, a, i, raan0, [0.0] * 6, u0,
                                        extra)

    result = dv.correction_dv(times, pos, vel, periods, MU, 2)

    errors = np.array([0.02 * 5 / 6] + [0.02 / 6] * 5)
    expected = (2.0 / 3.0) * a * errors / span / 1000
    np.testing.assert_allclose(result, expected, rtol=1e-6)
    # by hand for satellite 0: (2/3) x 7e6 x 0.01667 / 1208700 = 0.0644 m/s
    assert result[0] == pytest.approx(6.44e-5, rel=1e-3)
    # the rate per year is the same correction times YEAR / span
    rate = dv.station_keeping_dv(times, pos, vel, periods, MU, 2)
    np.testing.assert_allclose(rate, expected * dv.YEAR / span, rtol=1e-6)


@pytest.mark.filterwarnings("error")
def test_nan_satellites_do_not_change_the_common_means():
    # satellites 0 to 3 of a design drift differently in node and phase.
    # Satellite 4 has a NaN sample and satellite 5 is not a closed ellipse
    # (e > 1). Both have the delta v NaN, and the others get the same
    # values, bit for bit, as without them
    a, i = 7000e3, np.radians(55.0)
    raan0, u0 = walker_layout(2, 3)
    pos, vel, periods = walker_circular(
        TIMES14, a, i, raan0, np.radians([1.0, 1.0, 1.5, 0.5, 9.0, 9.0]),
        u0, [0.01, 0.0, -0.02, 0.0, 5.0, 5.0])
    pos[100, 4] = np.nan
    vel[:, 5] *= 1.6   # faster than the escape speed
    result = dv.correction_dv(TIMES14, pos, vel, periods, MU, 2)
    alone = dv.correction_dv(TIMES14, pos[:, :4], vel[:, :4], periods[:4],
                             MU, 2)
    assert np.all(np.isnan(result[4:]))
    assert np.all(np.isfinite(alone)) and np.all(alone > 0.0)
    np.testing.assert_array_equal(result[:4], alone)


def test_a_single_satellite_pays_no_node_or_phase_drift():
    # the defined behaviour for a design of one satellite: the common means
    # are its own drifts, so a node drift and a phase drift cost nothing,
    # but a change of the inclination is still charged
    a, i = 7000e3, np.radians(55.0)
    pos, vel, periods = walker_circular(TIMES14, a, i, [0.3],
                                        [np.radians(2.0)], [0.0], [0.05])
    result = dv.correction_dv(TIMES14, pos, vel, periods, MU, 2)
    assert result.shape == (1,)
    assert result[0] == pytest.approx(0.0, abs=1e-9)

    times, pos, vel, periods = linear_inclination_drift(
        14, np.radians(0.1) / 86400.0, a=a)
    result = dv.correction_dv(times, pos, vel, periods, MU, 2)
    v = np.sqrt(MU / a)
    assert result[0] == pytest.approx(
        2 * v * np.sin(np.radians(0.1) * (times[-1] / 86400.0) / 2) / 1000,
        rel=1e-6)


def test_best_common_turn_finds_the_cheapest_angle():
    # a synthetic cost |angle - 0.3| + |angle - 0.3| + |angle - 2.0| per
    # satellite: the cheapest angle is 0.3 (two satellites against one),
    # not the mean 0.87
    targets = np.array([0.3, 0.3, 2.0])

    def cost(angle):
        return np.abs(np.angle(np.exp(1j * (angle - targets))))

    turn = dv.best_common_turn(cost, [True, True, True])
    assert turn == pytest.approx(0.3, abs=1e-8)
    # an excluded satellite does not count: the cost is then flat between
    # 0.3 and 2.0, and the result is in that range
    turn = dv.best_common_turn(cost, [True, False, True])
    assert 0.3 - 1e-8 <= turn <= 2.0 + 1e-8
    # no valid satellite gives 0
    assert dv.best_common_turn(cost, [False, False, False]) == 0.0
    # the result is never worse than a candidate, and it is in -pi to pi
    targets = np.array([3.1, 3.1, -3.1])
    turn = dv.best_common_turn(cost, [True] * 3, candidates=(0.0, 3.1))
    assert -np.pi <= turn <= np.pi
    assert np.sum(cost(turn)) <= np.sum(cost(3.1)) + 1e-12


def test_common_turn_never_costs_more_than_no_turn(monkeypatch):
    # eccentric orbits whose lines of apsides turn by 20 deg about the pole
    # while their nodes turn by -10 deg: a turn by the mean node change
    # would add an apsidal cost to every satellite. The cheapest common turn
    # is used, so the result is never above the cost without a turn
    a, e, i = 9000e3, 0.4, np.radians(20.0)
    times = np.arange(0.0, 14 * 86400.0, 1800.0)
    span = times[-1] - times[0]
    n = np.sqrt(MU / a**3)
    raan0, u0 = walker_layout(3, 2)
    pos = np.empty((times.size, 6, 3))
    vel = np.empty((times.size, 6, 3))
    for j in range(6):
        for k, t in enumerate(times):
            node = raan0[j] - np.radians(10.0) * t / span
            aop = 0.5 + np.radians(30.0) * t / span
            p, v = kepler_states([t + u0[j] / n], a, e, i, node, aop)
            pos[k, j], vel[k, j] = p[0], v[0]
    periods = np.full(6, 2 * np.pi / n)

    result = dv.correction_dv(times, pos, vel, periods, MU, 2)

    noTurn = {}
    best = dv.best_common_turn

    def spy(cost, valid, candidates=(0.0, )):
        noTurn["cost"] = cost(0.0)
        noTurn["node"] = cost(candidates[1])
        return best(cost, valid, candidates)

    monkeypatch.setattr(dv, "best_common_turn", spy)
    again = dv.correction_dv(times, pos, vel, periods, MU, 2)
    np.testing.assert_array_equal(again, result)
    assert np.sum(result) <= np.sum(noTurn["cost"])
    assert np.sum(result) < np.sum(noTurn["node"])


def test_common_turn_moves_each_satellite_by_its_own_cos_i():
    # three satellites at i = 30, 55 and 80 deg (not a Walker pattern, so
    # the inclinations differ). All the nodes turn by 2 deg about the pole
    # in 14 days, and nothing else changes: a rigid turn, which is free.
    # The turn also moves each satellite along its orbit, by 2 deg x
    # cos(i). This differs for each satellite, so the cost is 0 only if the
    # common turn removes cos(i) x turn from the phase drift of each one
    a = 7000e3
    shift = np.radians(2.0)
    states = [walker_circular(TIMES14, a, np.radians(inc), [node],
                              [shift], [u], [0.0])
              for inc, node, u in ((30.0, 0.0, 0.0), (55.0, 2.0, 1.0),
                                   (80.0, 4.0, 2.0))]
    pos = np.concatenate([s[0] for s in states], axis=1)
    vel = np.concatenate([s[1] for s in states], axis=1)
    periods = np.concatenate([s[2] for s in states])

    result = dv.correction_dv(TIMES14, pos, vel, periods, MU, 2)
    # the fit turns each normal on a great circle, not on the cone about
    # the pole, and this differs a little with i: less than 1e-6 km/s
    # stays, which is less than 5e-5 of the plane change without the turn
    np.testing.assert_allclose(result, 0.0, atol=1e-6)

    # without the cos(i) term the phase errors would be (cos(i) - mean)
    # x 2 deg, which costs more than 1e-5 km/s for the satellite at 80 deg
    span = TIMES14[-1] - TIMES14[0]
    cosines = np.cos(np.radians([30.0, 55.0, 80.0]))
    wrong = dv.phase_dv(a, (cosines - np.mean(cosines)) * shift, span)
    assert wrong[2] > 1e-5


# ---------------------------------------------------------------------------
# least-squares fit of the elements (fit_frequencies, fit_columns,
# drift_inflation, secular_ends)
# ---------------------------------------------------------------------------
STEP = 900.0
HALF_MONTH = 2 * np.pi / dv.HALF_SIDEREAL_MONTH


def run_times(days, step=STEP):
    return np.arange(0.0, days * 86400.0, step)


def window_drift(times, x, period):
    """The drift over the run as the old code measured it (synthetic
    reference for the tests): the means over a start and an end window of
    one period (at most half the run), extended linearly from the window
    centres to the first and the last sample time."""
    span = times[-1] - times[0]
    window = min(period, 0.5 * span)
    first = (times - times[0]) < window
    last = (times[-1] - times) < window
    c0, c1 = np.mean(times[first]), np.mean(times[last])
    return (np.mean(x[last]) - np.mean(x[first])) * span / (c1 - c0)


def test_half_sidereal_month():
    assert dv.HALF_SIDEREAL_MONTH == 27.321661 * 86400.0 / 2.0
    assert dv.HALF_SIDEREAL_MONTH / 86400.0 == pytest.approx(13.66, abs=1e-2)


def test_fit_frequencies_keeps_the_resolved_terms():
    times = run_times(14)
    # the half month first, then k = 1..K
    assert dv.fit_frequencies(times, 10000.0, 2) == pytest.approx(
        [HALF_MONTH, 2 * np.pi / 10000.0, 4 * np.pi / 10000.0], rel=1e-15)
    assert dv.fit_frequencies(times, 10000.0, 0) == [HALF_MONTH]
    # 3000 s: the second harmonic (1500 s) is not more than two steps
    assert dv.fit_frequencies(times, 3000.0, 2) == pytest.approx(
        [HALF_MONTH, 2 * np.pi / 3000.0])
    # exactly two steps is the Nyquist frequency: not used
    assert dv.fit_frequencies(times, 2 * STEP, 1) == [HALF_MONTH]
    # a period longer than the span (20 days) is not used
    assert dv.fit_frequencies(times, 20 * 86400.0, 2) == pytest.approx(
        [HALF_MONTH, 2 * np.pi / (10 * 86400.0)])
    # no usable period: only the half month
    for period in (np.nan, 0.0, -5.0):
        assert dv.fit_frequencies(times, period, 2) == [HALF_MONTH]


def test_fit_frequencies_of_short_runs():
    # a run shorter than the half month does not have it
    assert dv.fit_frequencies(run_times(7), 10000.0, 1) == pytest.approx(
        [2 * np.pi / 10000.0])
    # one, two and three samples resolve no term
    for count in (1, 2, 3):
        assert dv.fit_frequencies(np.arange(count) * STEP, 1000.0, 2) == []


def test_fit_columns_constant_drift_and_terms():
    times = run_times(14)
    design = dv.fit_columns(times, 10000.0, 2)
    assert design.shape == (times.size, 8)
    np.testing.assert_array_equal(design[:, 0], 1.0)
    # tau goes from -1 at the first to +1 at the last sample
    assert (design[0, 1], design[-1, 1]) == (-1.0, 1.0)
    np.testing.assert_allclose(design[:, 1],
                               2 * times / times[-1] - 1.0, atol=1e-15)
    np.testing.assert_array_equal(design[:, 2], np.cos(HALF_MONTH * times))
    np.testing.assert_array_equal(design[:, 7],
                                  np.sin(4 * np.pi / 10000.0 * times))
    # one sample: the constant only
    np.testing.assert_array_equal(dv.fit_columns([5.0], 10000.0, 2), [[1.0]])
    with pytest.raises(ValueError):
        dv.fit_columns([], 10000.0, 2)


def test_fit_columns_drops_a_second_column_of_the_same_frequency():
    # the orbital period is the half month: its first harmonic is the
    # half-month term again, and the matrix would not have full rank
    times = run_times(14)
    design = dv.fit_columns(times, dv.HALF_SIDEREAL_MONTH, 1)
    assert design.shape == (times.size, 4)
    assert np.linalg.matrix_rank(design) == 4


def test_drift_inflation():
    times = run_times(14)
    # the constant and the drift alone: 1 by definition
    assert dv.drift_inflation(dv.fit_columns(times, 10000.0, 0)[:, :2]) == (
        pytest.approx(1.0, rel=1e-12))
    # terms of many periods in the run hardly change the drift; the half
    # month, almost as long as the run, more than doubles its variance
    short = dv.fit_columns(times, 10000.0, 2)
    assert dv.drift_inflation(np.delete(short, [2, 3], axis=1)) == (
        pytest.approx(1.0, abs=1e-3))
    assert dv.drift_inflation(short) == pytest.approx(2.28, abs=0.01)


@pytest.mark.parametrize("a_km, columns", [
    (5000.0, 8), (20000.0, 8), (35000.0, 8), (40000.0, 6), (50000.0, 6)])
def test_fit_columns_drops_a_term_that_hides_the_drift(a_km, columns):
    # above a period of about 7 days the first harmonic is so close to the
    # half month that the two together make the drift uncertain; then the
    # first harmonic is not used. The rest always stays within the limit
    times = run_times(14)
    period = 2 * np.pi * np.sqrt((a_km * 1e3)**3 / MU)
    design = dv.fit_columns(times, period, 2)
    assert design.shape[1] == columns
    assert dv.drift_inflation(design) <= dv.DRIFT_INFLATION_LIMIT
    # with the first harmonic too, the limit would be exceeded
    if columns == 6:
        w = 2 * np.pi / period
        full = np.column_stack([design[:, :4], np.cos(w * times),
                                np.sin(w * times), design[:, 4:]])
        assert dv.drift_inflation(full) > dv.DRIFT_INFLATION_LIMIT


def test_secular_ends_recovers_a_pure_linear_drift_exactly():
    times = run_times(14)
    series = np.column_stack([7.0e6 - 0.25 * times, 3.0 + 1e-6 * times,
                              np.full(times.size, -2.0)])
    for period, harmonics in ((10000.0, 2), (5 * 86400.0, 1), (np.nan, 0)):
        start, end = dv.secular_ends(times, series, period, harmonics)
        np.testing.assert_allclose(start, series[0], rtol=1e-14, atol=1e-12)
        np.testing.assert_allclose(end, series[-1], rtol=1e-14, atol=1e-12)
    # one series (T,) gives scalars
    start, end = dv.secular_ends(times, series[:, 1], 10000.0, 2)
    assert np.shape(start) == ()
    assert end - start == pytest.approx(1e-6 * times[-1], rel=1e-12)


@pytest.mark.parametrize("a_km", [6000.0, 20000.0])
def test_secular_ends_removes_orbital_and_half_month_terms(a_km):
    # a linear drift with terms at the orbital period, at half of it and
    # at the half month, in 14 and 28 day runs. The fit gives the drift
    # to rounding; the old window means kept part of the oscillation and
    # doubled it with the linear extension
    period = 2 * np.pi * np.sqrt((a_km * 1e3)**3 / MU)
    for days in (14, 28):
        times = run_times(days)
        span = times[-1] - times[0]
        x = (1e-6 * times + 0.05 * np.sin(2 * np.pi * times / period + 0.3) +
             0.02 * np.cos(4 * np.pi * times / period) +
             0.1 * np.sin(HALF_MONTH * times + 1.0))
        start, end = dv.secular_ends(times, x, period, 2)
        assert (end - start) / (1e-6 * span) == pytest.approx(1.0, abs=1e-12)
        # the secular part only: the constant is 0 here
        assert start == pytest.approx(0.0, abs=1e-12)
        old = window_drift(times, x, period) / (1e-6 * span)
        assert abs(old - 1.0) > 1e-3


def test_secular_ends_old_error_by_hand():
    # a = 20,000 km (period 2.9 days), 14 days: the old window means give
    # a drift 5.2 % too small; the fit gives it to rounding
    period = 2 * np.pi * np.sqrt(20000e3**3 / MU)
    times = run_times(14)
    span = times[-1] - times[0]
    x = (1e-6 * times + 0.05 * np.sin(2 * np.pi * times / period + 0.3) +
         0.02 * np.cos(4 * np.pi * times / period) +
         0.1 * np.sin(HALF_MONTH * times + 1.0))
    assert window_drift(times, x, period) / (1e-6 * span) == pytest.approx(
        0.948, abs=1e-3)
    start, end = dv.secular_ends(times, x, period, 2)
    assert (end - start) / (1e-6 * span) == pytest.approx(1.0, abs=1e-12)


def test_secular_ends_with_a_period_slightly_wrong():
    # the fit uses the Keplerian period of the initial orbit, and the real
    # mean motion differs a little. With an error of 0.1 % the drift is
    # still within 0.05 %, far better than the old window means
    period = 2 * np.pi * np.sqrt(20000e3**3 / MU)
    times = run_times(14)
    span = times[-1] - times[0]
    x = (1e-6 * times + 0.05 * np.sin(2 * np.pi * times / period + 0.3) +
         0.1 * np.sin(HALF_MONTH * times + 1.0))
    start, end = dv.secular_ends(times, x, period * 1.001, 2)
    assert (end - start) / (1e-6 * span) == pytest.approx(1.0, abs=5e-4)


@pytest.mark.filterwarnings("error")
def test_secular_ends_short_runs_and_nan():
    # two samples: the line through them; one sample: the sample itself
    x = np.array([[1.0, 5.0], [3.0, 4.0]])
    start, end = dv.secular_ends([0.0, STEP], x, 1000.0, 2)
    np.testing.assert_allclose(start, x[0], rtol=1e-15)
    np.testing.assert_allclose(end, x[1], rtol=1e-15)
    start, end = dv.secular_ends([0.0], x[:1], 1000.0, 2)
    np.testing.assert_array_equal(start, x[0])
    np.testing.assert_array_equal(end, x[0])
    # a NaN sample makes only its own series NaN
    times = run_times(2)
    series = np.column_stack([times, 2 * times])
    series[3, 0] = np.nan
    start, end = dv.secular_ends(times, series, 10000.0, 2)
    assert np.isnan(start[0]) and np.isnan(end[0])
    assert end[1] - start[1] == pytest.approx(2 * times[-1], rel=1e-12)


def test_fit_frequencies_drops_a_harmonic_of_exactly_two_steps():
    # 19800 s / 11 = 1800 s, two steps. 11 x 2 pi / 19800 x 900 is just
    # below pi by rounding, so a test of the frequency kept this harmonic,
    # and its sin column is 0 at every sample except for rounding
    times = np.arange(24) * STEP
    frequencies = dv.fit_frequencies(times, 19800.0, 20)
    assert frequencies == pytest.approx(
        [k * 2 * np.pi / 19800.0 for k in range(1, 11)], rel=1e-15)


def test_fit_columns_drops_a_column_of_rounding_noise(monkeypatch):
    # a term at the Nyquist frequency: its sin column is 0 except for
    # rounding. Its part that the other columns cannot give is about its
    # whole length, so a test relative to its own length kept it. The cos
    # column (+1, -1, ...) is kept
    times = np.arange(30) * STEP
    monkeypatch.setattr(dv, "fit_frequencies",
                        lambda *args: [np.pi / STEP])
    noise = np.sin(np.pi / STEP * times)
    assert 0.0 < np.linalg.norm(noise) < 1e-12
    design = dv.fit_columns(times, 1.0, 1)
    assert design.shape == (30, 3)
    np.testing.assert_array_equal(design[:, 2], np.cos(np.pi * np.arange(30)))
    assert np.linalg.matrix_rank(design) == 3


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("count", range(1, 40))
def test_fit_columns_of_short_runs_with_many_harmonics(count):
    # a short run with many harmonics: there are never more columns than
    # samples, the matrix has full rank, and the fit gives a finite line
    times = np.arange(count) * STEP
    rng = np.random.default_rng(count)
    series = rng.normal(size=(count, 2)) + np.outer(times, [1e-3, -2e-3])
    for period in np.linspace(STEP, 40 * STEP, 79):
        for harmonics in (2, 5, 20):
            design = dv.fit_columns(times, period, harmonics)
            assert design.shape[1] <= count
            assert np.linalg.matrix_rank(design) == design.shape[1]
            start, end = dv.secular_ends(times, series, period, harmonics)
            assert np.all(np.isfinite(start)) and np.all(np.isfinite(end))


def test_apsidal_chord_error_is_about_dw_squared_over_60():
    # the eccentricity vector turns at a constant rate by dw. The fitted
    # components give the ends of a chord, so the apsidal cost (e times
    # sin(dw / 2), the component across the mean direction) is too large
    # by about dw^2 / 60 in a run without the half-month term (7 days). In
    # a 14-day run the half-month term takes a part of the curve
    for days, dw, limit in ((7, 60.0, None), (7, 15.0, None),
                            (14, 60.0, 0.01)):
        times = run_times(days)
        dw = np.radians(dw)
        angle = dw * (times / times[-1] - 0.5)
        x = 0.2 * np.column_stack([np.cos(angle), np.sin(angle)])
        start, end = dv.secular_ends(times, x, 7200.0, 2)
        error = abs(end[1]) / (0.2 * np.sin(dw / 2)) - 1.0
        if limit is None:
            assert error == pytest.approx(dw**2 / 60, rel=0.05)
        else:
            assert 0.0 < error < limit


# ---------------------------------------------------------------------------
# tangent_coordinates
# ---------------------------------------------------------------------------
def test_tangent_basis_is_orthonormal():
    for centre in ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0],
                   normal(0.7, 2.0), normal(np.pi / 2, 0.1)):
        p, q = dv.tangent_basis(np.asarray(centre))
        np.testing.assert_allclose(np.stack([p, q, centre]) @
                                   np.stack([p, q, centre]).T, np.eye(3),
                                   atol=1e-15)


def test_tangent_coordinates_round_trip_and_great_circle():
    centre = normal(0.9, 0.4)
    # a turn on a great circle through centre at a constant rate gives
    # coordinates that change linearly, with the angle as distance
    axis = np.cross(centre, [0.0, 0.0, 1.0])
    axis /= np.linalg.norm(axis)
    side = np.cross(axis, centre)
    angles = np.linspace(-0.6, 0.6, 7)
    unit = (np.cos(angles)[:, None] * centre +
            np.sin(angles)[:, None] * side)
    coordinates = dv.tangent_coordinates(unit, centre)
    np.testing.assert_allclose(np.linalg.norm(coordinates, axis=-1),
                               np.abs(angles), atol=1e-15)
    np.testing.assert_allclose(np.diff(coordinates, axis=0),
                               np.tile(coordinates[-1] - coordinates[-2],
                                       (6, 1)), atol=1e-15)
    np.testing.assert_allclose(dv.from_tangent_coordinates(coordinates,
                                                           centre),
                               unit, atol=1e-15)
    # centre itself is the origin, and back
    np.testing.assert_allclose(
        dv.tangent_coordinates(centre[None], centre), [[0.0, 0.0]],
        atol=1e-15)
    np.testing.assert_array_equal(
        dv.from_tangent_coordinates(np.zeros((1, 2)), centre), [centre])


@pytest.mark.filterwarnings("error")
def test_tangent_coordinates_of_nan_are_nan():
    centre = np.full(3, np.nan)
    assert np.all(np.isnan(dv.tangent_coordinates(np.eye(3), centre)))
    assert np.all(np.isnan(dv.from_tangent_coordinates(np.zeros((2, 2)),
                                                       centre)))


# ---------------------------------------------------------------------------
# station_keeping_dv with the fit
# ---------------------------------------------------------------------------
def oscillating_inclination(days, drift, amplitude, a=6000e3, step=STEP):
    """One circular satellite whose inclination drifts linearly by `drift`
    rad per second and oscillates at the half month with `amplitude` rad
    and at the orbital period with amplitude / 10."""
    times = run_times(days, step)
    n = np.sqrt(MU / a**3)
    inc = (np.radians(55.0) + drift * times +
           amplitude * np.sin(HALF_MONTH * times + 0.7) +
           0.1 * amplitude * np.cos(n * times + 0.2))
    pos, vel, periods = walker_circular(times, a, 0.0, [0.3], [0.0],
                                        [0.0], [0.0])
    raan = 0.3
    for k in range(times.size):
        node = np.array([np.cos(raan), np.sin(raan), 0.0])
        side = np.array([-np.sin(raan) * np.cos(inc[k]),
                         np.cos(raan) * np.cos(inc[k]), np.sin(inc[k])])
        u = n * times[k]
        pos[k, 0] = a * (np.cos(u) * node + np.sin(u) * side)
        vel[k, 0] = a * n * (-np.sin(u) * node + np.cos(u) * side)
    return times, pos, vel, periods


def test_14_and_28_day_runs_give_the_same_rate_with_a_half_month_term():
    # the inclination drifts by 0.01 deg per day and oscillates by 0.05 deg
    # at the half month (and 0.005 deg at the orbital period). The rate per
    # year of a 14-day and a 28-day run must be the same; the half-month
    # term needs no station keeping. By hand: v x 0.01 deg x 365.25 with
    # v = sqrt(mu / a) = 904.2 m/s is 0.0576 km/s per year
    drift = np.radians(0.01) / 86400.0
    rates = [dv.station_keeping_dv(*oscillating_inclination(
        days, drift, np.radians(0.05)), MU, 2)[0] for days in (14, 28)]
    byHand = np.sqrt(MU / 6000e3) * np.radians(0.01 * 365.25) / 1000
    assert rates[0] == pytest.approx(byHand, rel=1e-3)
    assert rates[1] == pytest.approx(byHand, rel=1e-3)
    assert rates[1] == pytest.approx(rates[0], rel=1e-3)

    # without the half-month term in the fit (a run too short for it is
    # the same case) the drift of the 14-day run is wrong by about 46 %
    times, pos, vel, periods = oscillating_inclination(
        14, drift, np.radians(0.05))
    design = dv.fit_columns(times, periods[0], 2)
    _, _, _, h = dv.osculating_elements(pos[:, 0], vel[:, 0], MU)
    inc = np.arccos(h[:, 2])
    fitted = np.linalg.lstsq(np.delete(design, [2, 3], axis=1), inc,
                             rcond=None)[0][1] * 2
    assert abs(fitted / (drift * times[-1]) - 1.0) > 0.4


@pytest.mark.filterwarnings("error")
def test_station_keeping_dv_with_unresolved_terms_has_no_nan():
    # periods below two steps, of exactly two steps, longer than the run,
    # equal to the half month, and NaN: the terms that the samples cannot
    # resolve are not used, and the result is finite and close to the
    # drift. The inclination drifts by 0.01 deg per day
    drift = np.radians(0.01) / 86400.0
    times, pos, vel, _ = oscillating_inclination(14, drift, 0.0)
    byHand = np.sqrt(MU / 6000e3) * np.radians(0.01 * 365.25) / 1000
    for period in (1000.0, 2 * STEP, 30 * 86400.0, dv.HALF_SIDEREAL_MONTH,
                   np.nan):
        for harmonics in (0, 2, 20):
            rate = dv.station_keeping_dv(times, pos, vel,
                                         np.array([period]), MU,
                                         harmonics)
            assert np.isfinite(rate[0])
            if np.isfinite(period):
                assert rate[0] == pytest.approx(byHand, rel=1e-3)


@pytest.mark.filterwarnings("error")
def test_fitted_end_eccentricity_of_one_gives_nan():
    # e grows from 0.1 to 0.95, fast at the start and slowly at the end:
    # e = 0.1 + 0.85 (2 x - x^2) for x = t / span. Each sample is a closed
    # ellipse, but the fitted line is 0.1 + 0.85 (x + 1/6) and ends at
    # e = 0.1 + 0.85 x 7 / 6 = 1.092: the satellite gets NaN (and so the
    # penalty), and the other satellite is not changed
    a, i = 8000e3, 1.0
    times = np.arange(0.0, 14 * 86400.0, 1800.0)
    x = times / times[-1]
    e = 0.1 + 0.85 * (2 * x - x**2)
    pos = np.empty((times.size, 2, 3))
    vel = np.empty((times.size, 2, 3))
    for k, t in enumerate(times):
        p, v = kepler_states([t], a, e[k], i, 0.2, 0.5)
        pos[k, 0], vel[k, 0] = p[0], v[0]
        p, v = kepler_states([t], a, 0.1, i, 2.0, 0.5)
        pos[k, 1], vel[k, 1] = p[0], v[0]
    periods = np.full(2, 2 * np.pi * np.sqrt(a**3 / MU))

    _, eSamples, _, _ = dv.osculating_elements(pos[:, 0], vel[:, 0], MU)
    assert eSamples.max() < 0.96
    start, end = dv.secular_ends(
        times, dv.eccentricity_vector(pos[:, 0], vel[:, 0], MU), periods[0],
        2)
    assert np.linalg.norm(end) == pytest.approx(1.092, abs=2e-3)

    result = dv.correction_dv(times, pos, vel, periods, MU, 2)
    assert np.isnan(result[0])
    assert result[1] == pytest.approx(0.0, abs=1e-9)
