"""Tests for constellation.py (no JVM: Orekit is replaced by small fakes)."""
import sys
import types
from math import pi, radians

import numpy as np
import pytest

import constellation


# ---------------------------------------------------------------------------
# walker_phasing
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("p", [1, 2, 3, 5, 10])
def test_walker_phasing_edges(p):
    assert constellation.walker_phasing(p, 0.0) == 0
    assert constellation.walker_phasing(p, 0.999) == p - 1
    assert constellation.walker_phasing(p, 1.0) == p - 1


@pytest.mark.parametrize("p", [3, 4, 7, 10])
def test_walker_phasing_reaches_every_value_with_equal_share(p):
    fractions = np.linspace(0.0, 1.0, 100001)
    values = np.array([constellation.walker_phasing(p, x) for x in fractions])
    assert values.min() == 0
    assert values.max() == p - 1
    counts = np.bincount(values, minlength=p)
    # every integer in [0, p - 1] gets about 1 / p of the range
    np.testing.assert_allclose(counts / counts.sum(), 1.0 / p, atol=1e-3)


def test_walker_phasing_old_formula_problem_is_fixed():
    # the old formula int((p - 1) * x) gives p - 1 only for x == 1.0
    p = 5
    assert int((p - 1) * 0.999) == p - 2
    assert constellation.walker_phasing(p, 0.999) == p - 1
    # float inputs from the optimiser are accepted
    assert constellation.walker_phasing(5.0, np.float64(0.5)) == 2


def test_walker_phasing_stays_in_range_for_out_of_bound_input():
    assert constellation.walker_phasing(4, -0.1) == 0
    assert constellation.walker_phasing(4, 1.5) == 3


# ---------------------------------------------------------------------------
# walker_elements
# ---------------------------------------------------------------------------
CONFIG = [6000.0, 0.3, 55.0, 90.0, 4, 3, 0.5]  # a, e, i, aop, s, p, f


def wrapped_difference(x, y):
    """Difference x - y wrapped into [-pi, pi)."""
    return (x - y + pi) % (2 * pi) - pi


def test_walker_elements_count_and_common_elements():
    elements = constellation.walker_elements(CONFIG)
    assert len(elements) == 12
    for a, e, i, aop, raan, m in elements:
        assert a == pytest.approx(6.0e6)
        assert e == pytest.approx(0.3)
        assert i == pytest.approx(radians(55.0))
        assert aop == pytest.approx(radians(90.0))
        assert 0.0 <= m < 2 * pi
        assert 0.0 <= raan < 2 * pi


def test_walker_elements_order_and_mean_anomaly_spacing():
    s, p = 4, 3
    f = constellation.walker_phasing(p, CONFIG[6])
    t = s * p
    assert f == 1
    elements = constellation.walker_elements(CONFIG)

    for x in range(p):
        for y in range(s):
            _, _, _, _, raan, m = elements[y + x * s]
            # satellite index = y + x * s: plane x, slot y
            assert raan == pytest.approx(2 * pi * x / p)
            expected = (2 * pi * y / s + 2 * pi * f * x / t) % (2 * pi)
            assert wrapped_difference(m, expected) == pytest.approx(0.0,
                                                                    abs=1e-12)

    # equal spacing in mean anomaly inside each plane
    for x in range(p):
        anomalies = [elements[y + x * s][5] for y in range(s)]
        steps = wrapped_difference(np.roll(anomalies, -1), anomalies)
        np.testing.assert_allclose(steps, 2 * pi / s, atol=1e-12)

    # phase shift of 2 pi f / t from one plane to the next
    for x in range(1, p):
        shift = wrapped_difference(elements[x * s][5],
                                   elements[(x - 1) * s][5])
        assert shift == pytest.approx(2 * pi * f / t, abs=1e-12)


def test_walker_elements_accepts_float_integers():
    elements = constellation.walker_elements(
        [6000.0, 0.0, 30.0, 0.0, 2.9999999, 2.0000001, 0.0])
    assert len(elements) == 6


# ---------------------------------------------------------------------------
# class constellation, with fake Orekit modules
# ---------------------------------------------------------------------------
class FakePositionAngle:
    MEAN = "MEAN"
    TRUE = "TRUE"
    ECCENTRIC = "ECCENTRIC"


class FakeKeplerianOrbit:
    def __init__(self, a, e, i, pa, raan, anomaly, angleType, frame, date,
                 mu):
        self.args = (a, e, i, pa, raan, anomaly, angleType, frame, date, mu)


@pytest.fixture
def fake_orekit(monkeypatch):
    setupModule = types.ModuleType("orekit_setup")
    setupModule.PositionAngle = FakePositionAngle
    orbitsModule = types.ModuleType("org.orekit.orbits")
    orbitsModule.KeplerianOrbit = FakeKeplerianOrbit
    orgModule = types.ModuleType("org")
    orekitModule = types.ModuleType("org.orekit")
    orgModule.orekit = orekitModule
    orekitModule.orbits = orbitsModule

    monkeypatch.setitem(sys.modules, "orekit_setup", setupModule)
    monkeypatch.setitem(sys.modules, "org", orgModule)
    monkeypatch.setitem(sys.modules, "org.orekit", orekitModule)
    monkeypatch.setitem(sys.modules, "org.orekit.orbits", orbitsModule)


def test_module_import_does_not_need_orekit():
    # constellation was imported at the top of this file without any
    # Orekit module; the module must not import Orekit at import time
    with open(constellation.__file__) as sourceFile:
        source = sourceFile.read()
    header = source.split("class constellation")[0]
    assert "import orekit" not in header.replace("import orekit_setup", "")
    assert "from org." not in header


def test_constellation_builds_orbits_with_mean_anomaly(fake_orekit):
    moon = types.SimpleNamespace(inertialFrame="moonFrame", mu=4.9e12)
    date = "initialDate"

    c = constellation.constellation(CONFIG, moon, date)

    assert (c.s, c.p, c.f, c.t) == (4, 3, 1, 12)
    assert len(c.initialOrbit) == 12
    elements = constellation.walker_elements(CONFIG)
    for orbit, expected in zip(c.initialOrbit, elements):
        assert isinstance(orbit, FakeKeplerianOrbit)
        assert orbit.args[:6] == pytest.approx(expected)
        assert orbit.args[6] == FakePositionAngle.MEAN
        assert orbit.args[7:] == ("moonFrame", "initialDate", 4.9e12)
        assert all(isinstance(x, float) for x in orbit.args[:6])
