"""The constellation class with the shared fake Orekit (F6, M4).

The Walker phasing must be in MEAN anomaly, so every KeplerianOrbit must be
built with PositionAngle.MEAN, the Moon inertial frame, the Moon mu, the
initial date and the mean anomaly from walker_elements(). All designs are
synthetic.
"""
import math

import numpy as np
import pytest

from fakes.fake_orekit import install_fake_orekit

from constellation import constellation, walker_elements, walker_phasing


class FakeMoon(object):
    def __init__(self, frame, mu):
        self.inertialFrame = frame
        self.mu = mu


DESIGNS = [
    [6000.0, 0.3, 55.0, 30.0, 4, 3, 0.5],
    [20000.0, 0.0, 90.0, 0.0, 3, 5, 1.0],
    [5000.0, 0.5, 10.0, 359.0, 10, 10, 0.0],
]


@pytest.fixture(params=[10, 11, 12])
def world(request, monkeypatch):
    return install_fake_orekit(monkeypatch, version=request.param)


def build(world, design):
    from org.orekit.time import AbsoluteDate, TimeScalesFactory
    frame = world.frame("Moon/inertial")
    moon = FakeMoon(frame, 4.9028e12)
    date = AbsoluteDate(2021, 1, 1, 23, 30, 0.0, TimeScalesFactory.getUTC())
    return constellation(design, moon, date), moon, date


@pytest.mark.parametrize("design", DESIGNS)
def test_orbits_use_mean_anomaly_frame_mu_and_date(world, design):
    const, moon, date = build(world, design)
    import orekit_setup
    mean = orekit_setup.PositionAngle.MEAN

    expected = walker_elements(design)
    orbits = world.instances("KeplerianOrbit")
    assert len(orbits) == len(expected) == const.t
    assert const.initialOrbit == orbits

    for orbit, (a, e, i, aop, raan, M) in zip(orbits, expected):
        # the anomaly type passed is the MEAN member of the right enum
        # (PositionAngle on Orekit 10/11, PositionAngleType on 12+)
        assert orbit.angleType is mean
        assert orbit.frame is moon.inertialFrame
        assert orbit.mu == moon.mu
        assert orbit.date is date
        # the stored anomaly is the mean anomaly of walker_elements()
        assert orbit.args[5] == pytest.approx(M)
        assert orbit.getMeanAnomaly() == pytest.approx(M)
        assert orbit.getA() == pytest.approx(a)
        assert orbit.getE() == pytest.approx(e)
        assert orbit.getI() == pytest.approx(i)
        assert orbit.getPerigeeArgument() == pytest.approx(aop)
        assert orbit.getRightAscensionOfAscendingNode() == pytest.approx(raan)
        # every argument is a plain float, as JCC needs for double
        for value in orbit.args[:6]:
            assert type(value) is float


def test_walker_attributes(world):
    design = [6000.0, 0.3, 55.0, 30.0, 4, 3, 0.999]
    const, _, _ = build(world, design)
    assert (const.s, const.p, const.t) == (4, 3, 12)
    assert const.f == walker_phasing(3, 0.999) == 2


def test_satellites_in_a_plane_are_equally_spaced_in_time(world):
    """On an eccentric orbit the satellites keep equal spacing in mean
    anomaly (equal time) but not in true anomaly: the old code did the
    opposite."""
    design = [6000.0, 0.4, 55.0, 30.0, 6, 3, 0.5]
    const, _, _ = build(world, design)
    s = const.s

    plane = const.initialOrbit[:s]
    mean = np.unwrap([o.getMeanAnomaly() for o in plane])
    true = np.unwrap([o.getTrueAnomaly() for o in plane])
    np.testing.assert_allclose(np.diff(mean), 2 * math.pi / s, atol=1e-12)
    assert np.ptp(np.diff(true)) > 0.1

    # the spacing in time stays the same after propagation
    period = plane[0].getKeplerianPeriod()
    later = [o.shiftedBy(0.37 * period) for o in plane]
    mean_later = np.unwrap([o.getMeanAnomaly() for o in later])
    np.testing.assert_allclose(np.diff(mean_later), 2 * math.pi / s,
                               atol=1e-12)


def test_plane_phase_shift(world):
    design = [8000.0, 0.1, 45.0, 0.0, 3, 4, 0.6]
    const, _, _ = build(world, design)
    s, p, f, t = const.s, const.p, const.f, const.t
    for x in range(1, p):
        first = const.initialOrbit[x * s].getMeanAnomaly()
        previous = const.initialOrbit[(x - 1) * s].getMeanAnomaly()
        shift = (first - previous) % (2 * math.pi)
        assert shift == pytest.approx((2 * math.pi * f / t) % (2 * math.pi))
