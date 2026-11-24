"""Tests of simulation.py: the pure loop and measure(), with scripted tracks.

No fake Orekit and no settings: the tracks give synthetic positions
(tests/fakes/fake_tracks.py), and every value is an argument.
"""
import ast
import math
import os
import subprocess
import sys

import numpy as np
import pytest

from fakes.fake_tracks import FixedRotations, ScriptedTrack, circle

import dop
import dv
import simulation
import surface
from simulation import PropagationError, SurfaceImpact

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R_MOON = 1737400.0


def make_tracks(n_sats, n_dates, radius=7.0e6, log=None, fail=None):
    """n_sats tracks on circles of `radius` with different phases. fail is
    {satellite index: (call number, error)}."""
    log = [] if log is None else log
    fail = fail or {}
    tracks = []
    for j in range(n_sats):
        pos, vel = circle(n_dates, radius + 1000.0 * j, phase=0.7 * j)
        tracks.append(ScriptedTrack(pos, vel, fail_at=fail.get(j), log=log,
                                    name=j))
    return tracks, log


def advances(log):
    return [entry[1:] for entry in log if entry[0] == "advance"]


def propagate(tracks, n_dates, chunk, rotations=None, min_radius=R_MOON,
              log=None):
    if rotations is None:
        rotations = FixedRotations(n_dates=n_dates, log=log)
    return simulation.propagate_constellation(tracks, n_dates, rotations,
                                              min_radius, chunk)


# ---------------------------------------------------------------------------
# propagate_constellation: order, chunks, stop, radius, rotation
# ---------------------------------------------------------------------------
def test_tracks_advance_date_major_in_chunks():
    tracks, log = make_tracks(3, 10)
    result = propagate(tracks, 10, 4, log=log)
    assert not result.failed and result.reason == ""
    # every track reaches the end of a chunk before any track starts the
    # next chunk; the last chunk is shorter
    assert advances(log) == [(j, first, last)
                             for first, last in ((0, 3), (4, 7), (8, 9))
                             for j in range(3)]
    # the rotations are read once, after the last track has moved
    assert log[-1] == ("matrices", )
    assert log.count(("matrices", )) == 1


def test_states_are_stored_at_their_sample_and_satellite():
    tracks, log = make_tracks(3, 10)
    result = propagate(tracks, 10, 4, log=log)
    assert result.inertialPos.shape == (10, 3, 3)
    for j, track in enumerate(tracks):
        np.testing.assert_array_equal(result.inertialPos[:, j],
                                      track.positions)
        np.testing.assert_array_equal(result.inertialVel[:, j],
                                      track.velocities)


@pytest.mark.parametrize("chunk, ends", [
    (1, list(range(7))),
    (3, [2, 5, 6]),
    (7, [6]),
    (1000, [6]),
    # not a positive integer: int() and at least 1, as the old loop did
    (0, list(range(7))),
    (-4, list(range(7))),
    (2.9, [1, 3, 5, 6]),
])
def test_chunk_length(chunk, ends):
    tracks, log = make_tracks(2, 7)
    assert not propagate(tracks, 7, chunk, log=log).failed
    starts = [0] + [end + 1 for end in ends[:-1]]
    assert advances(log) == [(j, first, last)
                             for first, last in zip(starts, ends)
                             for j in range(2)]


def test_states_do_not_depend_on_the_chunk_length():
    results = []
    for chunk in (1, 3, 5, 100):
        tracks, _ = make_tracks(4, 11)
        rotations = FixedRotations(np.stack([_rot_z(0.1 * k)
                                             for k in range(11)]))
        results.append(propagate(tracks, 11, chunk, rotations=rotations))
    for result in results[1:]:
        for field in ("inertialPos", "inertialVel", "bodyPos"):
            np.testing.assert_array_equal(getattr(result, field),
                                          getattr(results[0], field))


def _rot_z(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def test_body_positions_are_the_rotated_inertial_positions():
    n = 5
    tracks, _ = make_tracks(2, n)
    R = np.stack([_rot_z(0.3 * k) for k in range(n)])
    result = propagate(tracks, n, 2, rotations=FixedRotations(R))
    assert not result.failed
    # body = R[k] @ inertial, for each date k and satellite j
    for k in range(n):
        for j in range(2):
            np.testing.assert_allclose(result.bodyPos[k, j],
                                       R[k] @ result.inertialPos[k, j],
                                       rtol=1e-15, atol=1e-6)
    # the same einsum as the old loop, bit for bit
    np.testing.assert_array_equal(
        result.bodyPos, np.einsum("kij,ksj->ksi", R, result.inertialPos))


def test_first_failure_stops_everything():
    # satellite 0 fails at its first advance: no other track moves and the
    # rotations are not read
    tracks, log = make_tracks(4, 12, fail={0: (0, PropagationError("x"))})
    result = propagate(tracks, 12, 4, log=log)
    assert result.failed
    assert advances(log) == [(0, 0, 3)]
    assert ("matrices", ) not in log
    assert [t.calls for t in tracks] == [1, 0, 0, 0]


def test_failure_in_a_later_chunk_stops_at_that_track():
    # satellite 1 fails at its second advance (chunk 2)
    tracks, log = make_tracks(3, 12, fail={1: (1, SurfaceImpact())})
    result = propagate(tracks, 12, 4, log=log)
    assert result.failed
    assert result.reason == "satellite 1 went below the lunar surface"
    assert advances(log) == [(0, 0, 3), (1, 0, 3), (2, 0, 3), (0, 4, 7),
                             (1, 4, 7)]
    # the rows before the failure are stored, the others are NaN
    np.testing.assert_array_equal(result.inertialPos[:8, 0],
                                  tracks[0].positions[:8])
    np.testing.assert_array_equal(result.inertialPos[:4, 1:],
                                  np.stack([t.positions[:4]
                                            for t in tracks[1:]], 1))
    assert np.isnan(result.inertialPos[4:, 1:]).all()
    assert np.isnan(result.inertialPos[8:, 0]).all()
    assert np.isnan(result.bodyPos).all()


@pytest.mark.parametrize("error, reason, code, message", [
    (SurfaceImpact("stopped 60 s before the target"),
     "satellite 2 went below the lunar surface", "surface_impact",
     "SurfaceImpact: stopped 60 s before the target"),
    (PropagationError("integration failed"),
     "propagation failed: integration failed", "orekit_error",
     "PropagationError: integration failed"),
])
def test_failure_reasons(error, reason, code, message):
    tracks, _ = make_tracks(3, 6, fail={2: (0, error)})
    result = propagate(tracks, 6, 6)
    assert result.failed is True
    assert result.reason == reason
    assert (result.code, result.message) == (code, message)
    assert (result.failed_sat, result.fail_index,
            result.completed_fraction) == (2, 5, 0.0)


def test_a_python_error_of_a_track_is_not_caught():
    # a Python exception is a bug, not a failure of the design: it goes up
    # to main.analyses(), which records a BUG (the old loop caught every
    # Exception and gave the penalty)
    tracks, log = make_tracks(3, 6, fail={1: (1, RuntimeError("boom"))})
    with pytest.raises(RuntimeError, match="boom"):
        propagate(tracks, 6, 3, log=log)
    assert advances(log)[-1] == (1, 3, 5)


def test_the_failure_records_the_chunk_and_the_completed_dates():
    # satellite 1 fails in its third advance (dates 8..11 of 20)
    tracks, _ = make_tracks(3, 20, fail={1: (2, PropagationError("x"))})
    result = propagate(tracks, 20, 4)
    assert (result.failed_sat, result.fail_index) == (1, 11)
    assert result.completed_fraction == 8 / 20


def test_the_message_names_the_java_class_and_is_short():
    class OrekitException(Exception):
        pass

    try:
        try:
            raise OrekitException("x" * 2000)
        except OrekitException as java:
            raise PropagationError(str(java)) from java
    except PropagationError as error:
        message = simulation.error_message(error)
    assert message == "OrekitException: " + "x" * simulation.MESSAGE_CHARS


def test_the_message_names_the_java_class_once():
    # the text of a JPype exception already starts with the Java class
    # name, which is also the name of its Python type
    OrekitException = type("org.orekit.errors.OrekitException",
                           (Exception, ), {})

    text = "org.orekit.errors.OrekitException: NaN appears"
    try:
        try:
            raise OrekitException(text)
        except OrekitException as java:
            raise PropagationError(str(java)) from java
    except PropagationError as error:
        assert simulation.error_message(error) == text
    # the same for the Java exception itself (main.analyses)
    assert simulation.error_message(OrekitException(text)) == text
    # a text that only mentions the class later still gets the prefix
    other = OrekitException("see org.orekit.errors.OrekitException")
    assert simulation.error_message(other) == (
        "org.orekit.errors.OrekitException: see "
        "org.orekit.errors.OrekitException")


def test_frame_failure():
    tracks, log = make_tracks(2, 6)
    rotations = FixedRotations(n_dates=6,
                               error=PropagationError("no transform"),
                               log=log)
    result = propagate(tracks, 6, 4, rotations=rotations)
    assert result.failed is True
    assert result.reason == "frame transform failed: no transform"
    assert result.code == "frame_error"
    assert (result.failed_sat, result.fail_index,
            result.completed_fraction) == (-1, -1, 1.0)
    # every track completed before the rotations were read
    assert len(advances(log)) == 4
    assert np.isfinite(result.inertialPos).all()


def test_a_python_error_of_the_rotations_is_not_caught():
    tracks, log = make_tracks(2, 6)
    rotations = FixedRotations(n_dates=6, error=RuntimeError("no transform"),
                               log=log)
    with pytest.raises(RuntimeError, match="no transform"):
        propagate(tracks, 6, 4, rotations=rotations)


def test_radius_check_after_each_advance():
    # satellite 1 is below the surface at sample 5 (chunk 2): the check
    # runs right after its advance, before satellite 2 moves
    tracks, log = make_tracks(3, 9)
    tracks[1].positions[5] = [R_MOON - 1.0, 0.0, 0.0]
    result = propagate(tracks, 9, 3, log=log)
    assert result.failed
    assert result.reason == "satellite 1 is below the lunar surface"
    assert (result.code, result.message) == ("surface_impact", result.reason)
    assert (result.failed_sat, result.fail_index,
            result.completed_fraction) == (1, 5, 3 / 9)
    assert advances(log) == [(0, 0, 2), (1, 0, 2), (2, 0, 2), (0, 3, 5),
                             (1, 3, 5)]
    # the states of that advance are stored before the check
    np.testing.assert_array_equal(result.inertialPos[3:6, 1],
                                  tracks[1].positions[3:6])


def test_radius_on_the_surface_is_not_a_crash():
    tracks, _ = make_tracks(1, 4)
    tracks[0].positions[2] = [0.0, 0.0, R_MOON]
    assert not propagate(tracks, 4, 2).failed


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_a_position_that_is_not_finite_is_a_crash(bad):
    tracks, _ = make_tracks(2, 4)
    tracks[0].positions[1, 2] = bad
    result = propagate(tracks, 4, 4)
    assert result.reason == "satellite 0 is below the lunar surface"


def test_the_result_has_the_failure_fields():
    assert simulation.PropagationResult._fields == (
        "failed", "reason", "inertialPos", "inertialVel", "bodyPos", "code",
        "message", "failed_sat", "fail_index", "completed_fraction")
    # the five-field form of the old code still works, with no failure
    old = simulation.PropagationResult(False, "", None, None, None)
    assert (old.code, old.message, old.failed_sat, old.fail_index,
            old.completed_fraction) == ("", "", -1, -1, 1.0)


def test_a_completed_propagation_has_no_failure_fields():
    tracks, _ = make_tracks(2, 6)
    result = propagate(tracks, 6, 4)
    assert (result.code, result.message, result.failed_sat,
            result.fail_index, result.completed_fraction) == (
                "", "", -1, -1, 1.0)


# ---------------------------------------------------------------------------
# measure
# ---------------------------------------------------------------------------
MU = 4.9028e12


def score(result, sma, times, stations, mu, t, **kwargs):
    """The four objectives of measure(): [3 sigma GDoP, 3 sigma HDoP,
    mean delta v, t], as analysis.constellationAnalysis has always given
    them."""
    m = simulation.measure(result, sma, times, stations, mu, t, **kwargs)
    return [m.gdop_3sigma, m.hdop_3sigma, m.mean_dv, m.t]


def _stations(points=40):
    lat, lon = surface.fibonacci_points(points)
    pos, enu = surface.station_geometry(lat, lon, 0.0, R_MOON, 0.0)

    class Stations(object):
        stationPos, stationEnu = pos, enu

    return Stations()


def _completed(n_sats=8, radius=9.0e6, n_dates=60, step=600.0):
    """A completed result: circular orbits in planes spread around the
    Moon, with the true circular velocity, and a body frame that turns."""
    times = np.arange(n_dates) * step
    n = math.sqrt(MU / radius**3)
    pos = np.empty((n_dates, n_sats, 3))
    vel = np.empty((n_dates, n_sats, 3))
    for j in range(n_sats):
        inc = math.radians(55.0)
        raan = 2 * math.pi * (j % 4) / 4
        u = n * times + math.pi * (j // 4) + 0.4 * j
        node = np.array([math.cos(raan), math.sin(raan), 0.0])
        side = np.array([-math.sin(raan) * math.cos(inc),
                         math.cos(raan) * math.cos(inc), math.sin(inc)])
        pos[:, j] = radius * (np.cos(u)[:, None] * node +
                              np.sin(u)[:, None] * side)
        vel[:, j] = radius * n * (-np.sin(u)[:, None] * node +
                                  np.cos(u)[:, None] * side)
    R = np.stack([_rot_z(-2.66e-6 * t) for t in times])
    body = np.einsum("kij,ksj->ksi", R, pos)
    sma = np.full(n_sats, radius)
    return (simulation.PropagationResult(False, "", pos, vel, body), sma,
            times)


def test_measure_is_the_old_pipeline():
    result, sma, times = _completed()
    stations = _stations()
    penalty, fraction, mask = 1.0e6, 0.4, math.radians(5.0)
    out = score(result, sma, times, stations, MU, 8,
                           min_elevation=mask, penalty=penalty,
                           max_fraction=fraction)

    # the same steps, written out as constellationAnalysis had them
    GDoP, HDoP, _ = dop.dop_series(result.bodyPos, stations.stationPos,
                                   stations.stationEnu, mask)
    periods = 2.0 * np.pi * np.sqrt(sma**3 / MU)
    dvs = dv.station_keeping_dv(times, result.inertialPos,
                                result.inertialVel, periods, MU, fraction)
    dvs = np.where(np.isnan(dvs), float(penalty), dvs)
    expected = [float(dop.dop_statistic(GDoP, penalty)),
                float(dop.dop_statistic(HDoP, penalty)),
                float(np.mean(dvs)), 8]
    assert [v.hex() for v in out[:3]] == [v.hex() for v in expected[:3]]
    assert out[3] == 8
    assert [type(v) for v in out] == [float, float, float, int]


def test_measure_gives_the_penalty_for_a_nan_delta_v(monkeypatch):
    result, sma, times = _completed()
    # calc_dv and phase_dv are replaced by fakes, so the phase cost (0 up
    # to rounding here) does not change the known correction
    monkeypatch.setattr(dv, "calc_dv",
                        lambda *args, **kwargs: np.array([np.nan] + [0.0] * 7))
    monkeypatch.setattr(dv, "phase_dv", lambda *args: np.zeros(8))
    out = score(result, sma, times, _stations(), MU, 8,
                           min_elevation=0.0, penalty=800.0,
                           max_fraction=0.5)
    assert out[2] == 100.0


def test_measure_uses_the_mask_and_the_penalty():
    result, sma, times = _completed(n_sats=3)
    # 3 satellites: no point sees 4, so both statistics are the penalty
    out = score(result, sma, times, _stations(), MU, 3,
                           min_elevation=0.0, penalty=321.0,
                           max_fraction=0.5)
    assert out[0] == pytest.approx(321.0) and out[1] == pytest.approx(321.0)



def test_measure_passes_the_mask_to_the_dop(monkeypatch):
    result, sma, times = _completed()
    masks = []
    series = dop.dop_series

    def spy(body, pos, enu, min_elevation):
        masks.append(min_elevation)
        return series(body, pos, enu, min_elevation)

    monkeypatch.setattr(dop, "dop_series", spy)
    score(result, sma, times, _stations(), MU, 8,
                     min_elevation=0.25, penalty=1e6, max_fraction=0.5)
    assert masks == [0.25]


def test_measure_reads_the_semi_major_axis_for_the_window():
    # the averaging window is one period of the given semi-major axis, so
    # another sma gives another delta v when the orbit drifts. The drift
    # is quadratic: a linear drift is extrapolated exactly from any window
    result, sma, times = _completed()
    growth = 1.0 + 1e-3 * (times / times[-1])**2
    result = result._replace(inertialPos=result.inertialPos *
                             growth[:, None, None])
    # both periods (about 1.9 h and 3.5 h) are shorter than half the run
    out = [score(result, a, times, _stations(), MU, 8,
                            min_elevation=0.0, penalty=1e6,
                            max_fraction=0.5)[2]
           for a in (sma * 0.2, sma * 0.3)]
    assert out[0] != out[1]


def test_measure_keeps_the_raw_values(monkeypatch):
    # the objectives of measure() are the four values of the old pipeline, and the raw DOP
    # arrays and delta v (with the NaN) are kept for evaluation.py
    result, sma, times = _completed()
    monkeypatch.setattr(dv, "calc_dv",
                        lambda *args, **kwargs: np.array([np.nan] + [0.25] * 7))
    monkeypatch.setattr(dv, "phase_dv", lambda *args: np.zeros(8))
    kwargs = dict(min_elevation=0.1, penalty=800.0, max_fraction=0.5)
    stations = _stations()
    m = simulation.measure(result, sma, times, stations, MU, 8, **kwargs)
    assert [m.gdop_3sigma, m.hdop_3sigma, m.mean_dv, m.t] == (
        score(result, sma, times, stations, MU, 8, **kwargs))
    GDoP, HDoP, _ = dop.dop_series(result.bodyPos, stations.stationPos,
                                   stations.stationEnu, 0.1)
    np.testing.assert_array_equal(m.gdop, GDoP)
    np.testing.assert_array_equal(m.hdop, HDoP)
    # the fake correction 0.25 km/s for the run is a rate per year in the
    # result; the penalty of the NaN satellite is not scaled
    rate = 0.25 * (dv.YEAR / (times[-1] - times[0]))
    np.testing.assert_array_equal(m.dv, [np.nan] + [rate] * 7)
    assert m.mean_dv == (800.0 + 7 * rate) / 8


def test_measure_refuses_a_failed_propagation():
    result, sma, times = _completed()
    with pytest.raises(ValueError, match="crashed"):
        score(result._replace(failed=True, reason="crashed"), sma,
                         times, _stations(), MU, 8, min_elevation=0.0,
                         penalty=1.0, max_fraction=0.5)


# ---------------------------------------------------------------------------
# import rule: the pure modules import no Orekit and no adapter
# ---------------------------------------------------------------------------
PURE = ("simulation", "dop", "dv", "surface", "evaluation")
# the project modules that a pure module may import
PURE_GROUP = {"simulation", "dop", "dv", "surface", "design", "evaluation"}
PROJECT = {os.path.splitext(name)[0] for name in os.listdir(REPO)
           if name.endswith(".py")}


def _imported_names(path):
    tree = ast.parse(open(path, encoding="utf-8").read(), path)
    names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            names.append("." * node.level + (node.module or ""))
    return names


@pytest.mark.parametrize("module", PURE)
def test_pure_module_imports_no_orekit_and_no_adapter(module):
    names = _imported_names(os.path.join(REPO, module + ".py"))
    assert names, "the ast check found no import in %s" % module
    for name in names:
        top = name.split(".")[0]
        assert not name.startswith(("org.", "java.", ".")), name
        assert top not in ("org", "java", "jpype", "orekit_jpype", "jdk4py")
        assert not top.startswith("orekit"), name
        if top in PROJECT:
            assert top in PURE_GROUP, (module, name)


def test_import_rule_check_sees_a_bad_import(tmp_path):
    # the check finds imports anywhere in the file, also in a function
    bad = tmp_path / "bad.py"
    bad.write_text("import numpy\n"
                   "def f():\n"
                   "    from org.orekit.time import AbsoluteDate\n"
                   "    import orekit_setup\n")
    assert _imported_names(str(bad)) == ["numpy", "org.orekit.time",
                                         "orekit_setup"]


@pytest.mark.parametrize("module", ["simulation", "orekit_tracks",
                                    "evaluation"])
def test_import_does_not_start_jvm(module):
    code = ("import sys; import %s; "
            "print(any(m.split('.')[0] in ('jpype', 'orekit_jpype', 'jdk4py')"
            " or m.startswith(('org.', 'java.')) for m in sys.modules))"
            % module)
    output = subprocess.check_output([sys.executable, "-c", code], cwd=REPO)
    assert output.strip() == b"False"
