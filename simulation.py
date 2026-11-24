"""The pure part of the simulation of one constellation design.

This module is pure numpy: it imports no Orekit, no JPype and no project
module outside the pure group (dop, dv, surface). tests/test_simulation.py
checks this rule with ast.

It defines two ports and the two steps that use them:

  SatelliteTrack    one satellite that can be moved forward through the
                    sample dates (orekit_tracks.OrekitSatelliteTrack is the
                    real one, tests/fakes/fake_tracks.ScriptedTrack the one
                    for tests)
  FrameRotations    the rotation from the Moon inertial frame to the Moon
                    body frame at each sample date
  propagate_constellation()
                    moves every track through all the sample dates, one
                    chunk of dates at a time for all the tracks, and stores
                    the states
  measure()         the DOP statistics, the station-keeping delta v and the
                    four objectives (this was the end of
                    analysis.constellationAnalysis), with the raw values
                    that evaluation.py records

The expressions were moved without change, so the results are the same bit
for bit (tests/test_golden.py).
"""
from collections import namedtuple
from typing import Protocol

import numpy as np

import dop
import dv


class SurfaceImpact(Exception):
    """A track stopped before the target date because the satellite went
    below the lunar surface (the crash detector of the propagator)."""


class PropagationError(Exception):
    """A track could not be propagated (for Orekit: a Java exception)."""


class SatelliteTrack(Protocol):
    # semi-major axis (m) of the initial orbit. It is read from the
    # propagator (for Orekit: getOrbit().getA() of the initial state) and
    # not calculated again here
    initial_sma: float

    def advance(self, first: int, last: int) -> tuple[np.ndarray,
                                                      np.ndarray]:
        """Moves the satellite forward to sample date `last` and returns its
        positions (m) and velocities (m/s) in the Moon inertial frame at the
        sample dates first..last (both included), as two (last - first + 1,
        3) arrays. Each call continues from the state that the previous
        call reached. Raises SurfaceImpact or PropagationError."""
        ...


class FrameRotations(Protocol):
    def matrices(self) -> np.ndarray:
        """The (K, 3, 3) rotations at the K sample dates, so that
        body = R[k] @ inertial. Raises PropagationError."""
        ...


# the stored states of all the satellites at all the sample times
#   failed           True if the propagation could not be completed (an
#                    Orekit error, or a satellite below the lunar surface).
#                    This is an explicit flag: the old code used a 0 in the
#                    final orbital elements as a failure sentinel
#   reason           short text that says why the propagation failed
#   inertialPos      (T, S, 3) positions in the Moon inertial frame (m)
#   inertialVel      (T, S, 3) velocities in the Moon inertial frame (m/s)
#   bodyPos          (T, S, 3) positions in the Moon body frame (m)
#   code             short code of the failure for evaluation.py:
#                    "surface_impact", "orekit_error" or "frame_error"
#                    ("" if the propagation completed)
#   message          the exception class and the start of its text, or the
#                    reason if there was no exception
#   failed_sat       index of the satellite that failed (-1 if none, also
#                    for a frame failure)
#   fail_index       sample index of the last date of the chunk in which
#                    the failure occurred (-1 if none)
#   completed_fraction
#                    fraction of the sample dates that every satellite
#                    completed before the failure (1.0 if none)
# The other fields after the first five have defaults, so a five-field
# call (the form of the old analysis.PropagationResult) still works
PropagationResult = namedtuple(
    "PropagationResult",
    ["failed", "reason", "inertialPos", "inertialVel", "bodyPos", "code",
     "message", "failed_sat", "fail_index", "completed_fraction"],
    defaults=("", "", -1, -1, 1.0))

# the longest exception text kept in PropagationResult.message (and in the
# evaluation records), so that one record cannot become very large
MESSAGE_CHARS = 500


# the class of an exception and the start of its text. For a
# PropagationError made from a Java exception, the class is that of the
# Java exception (its __cause__), which tells more. The text of a JPype
# exception already starts with the Java class name, so the class is not
# added again in that case
def error_message(error):
    source = error.__cause__ if error.__cause__ is not None else error
    name = type(source).__name__
    text = str(error)[:MESSAGE_CHARS]
    if text.startswith(name + ":"):
        return text
    return "%s: %s" % (name, text)


# moves every track through n_dates sample dates and stores its states.
# The run is divided into chunks of chunk_samples sample dates (one day
# with simulation.propagation_chunk_samples of the settings file). In each
# chunk, every track is advanced once, to the last date of the chunk; the
# Orekit track interpolates the states at the sample dates from the dense
# output of the integrator, so the integrator does not stop at each sample
# date, which made each satellite 2.4 times slower before.
# All the tracks go through one chunk before any track starts the next
# chunk (date-major order), so a crash stops the design after at most one
# chunk of extra work. Before, each satellite was propagated through the
# whole run before the next one started, and a crash of the last satellite
# was found only after all the others had been propagated.
# The propagation stops at the first failure: a SurfaceImpact or a
# PropagationError of a track, or a satellite below min_radius at a sample
# date. The radius is checked right after each advance, before the next
# track moves. The rotations are read only when every track has completed.
# Any other exception is a bug in the program, not a property of the
# design, so it is not caught here: main.analyses() records it as a BUG and
# the run stops (the old loop caught every Exception and gave the design
# the penalty, which hid such bugs)
def propagate_constellation(tracks, n_dates, rotations, min_radius,
                            chunk_samples):
    chunk_samples = max(1, int(chunk_samples))
    nDates = n_dates
    nSats = len(tracks)
    inertialPos = np.full((nDates, nSats, 3), np.nan)
    inertialVel = np.full((nDates, nSats, 3), np.nan)
    bodyPos = np.full((nDates, nSats, 3), np.nan)

    def failure(reason, code, message, failed_sat=-1, fail_index=-1,
                completed=1.0):
        return PropagationResult(True, reason, inertialPos, inertialVel,
                                 bodyPos, code, message, failed_sat,
                                 fail_index, completed)

    for first in range(0, nDates, chunk_samples):
        last = min(first + chunk_samples, nDates) - 1
        for j, track in enumerate(tracks):
            # the fraction of the dates that every track has completed
            completed = first / nDates
            try:
                positions, velocities = track.advance(first, last)
            except SurfaceImpact as error:
                # the crash detector stopped the propagation before the
                # target
                return failure(
                    "satellite %d went below the lunar surface" % j,
                    "surface_impact", error_message(error), j, last,
                    completed)
            except PropagationError as error:
                return failure("propagation failed: %s" % (error, ),
                               "orekit_error", error_message(error), j, last,
                               completed)
            inertialPos[first:last + 1, j] = positions
            inertialVel[first:last + 1, j] = velocities

            # a satellite below the mean equatorial radius has hit the Moon
            radius = np.linalg.norm(inertialPos[first:last + 1, j], axis=1)
            if not np.all(np.isfinite(radius) & (radius >= min_radius)):
                reason = "satellite %d is below the lunar surface" % j
                return failure(reason, "surface_impact", reason, j, last,
                               completed)

    # positions in the Moon body frame, which turns with the Moon, as the
    # surface points do
    try:
        matrices = rotations.matrices()
    # only a PropagationError (see above for the other errors)
    except PropagationError as error:
        return failure("frame transform failed: %s" % (error, ),
                       "frame_error", error_message(error))
    bodyPos = np.einsum("kij,ksj->ksi", matrices, inertialPos)

    return PropagationResult(False, "", inertialPos, inertialVel, bodyPos)


# the four objectives of a design and the raw values they come from (see
# measure())
#   gdop_3sigma, hdop_3sigma, mean_dv, t
#                  the four objectives, as
#                  analysis.constellationAnalysis gives them
#   gdop, hdop     the DOP of every (sample time, surface point), NaN where
#                  fewer than four satellites are visible
#   dv             (S,) station-keeping delta v rate of each satellite
#                  (km/s per year, see dv.station_keeping_dv),
#                  NaN for an orbit that is no longer a closed ellipse (the
#                  value before the penalty replaces it)
Measurements = namedtuple(
    "Measurements",
    ["gdop_3sigma", "hdop_3sigma", "mean_dv", "t", "gdop", "hdop", "dv"])


# computes the four objectives of a design from a completed propagation,
# and keeps the raw values they come from:
#   result         a PropagationResult that has not failed
#   sma            (S,) semi-major axis of the initial orbit of each
#                  satellite (m), SatelliteTrack.initial_sma
#   times          (T,) sample times in seconds from the start
#   stations       the surface points (stationPos, stationEnu), for
#                  example a moon.moon
#   mu             gravitational parameter of the Moon (m^3/s^2)
#   t              number of satellites of the design
#   min_elevation  elevation mask (rad)
#   penalty        constraints.penalty of the settings file
#   max_fraction   delta_v.window_max_fraction of the settings file
# The objectives use the same expressions as before, so they are the same
# bit for bit
def measure(result, sma, times, stations, mu, t, *, min_elevation, penalty,
            max_fraction):
    if result.failed:
        raise ValueError("measure() needs a completed propagation, not one "
                         "that failed (%s)" % (result.reason, ))

    # dilution of precision with the elevation mask applied (see dop.py).
    # A point that sees fewer than four satellites has a DOP of NaN. Each
    # NaN is replaced by the penalty before the 3 sigma value is taken, so
    # the optimiser can identify and remove such designs
    GDoP, HDoP, _ = dop.dop_series(result.bodyPos, stations.stationPos,
                                   stations.stationEnu, min_elevation)
    threeSigGDoP = dop.dop_statistic(GDoP, penalty)
    threeSigHDoP = dop.dop_statistic(HDoP, penalty)

    # station-keeping delta v rate of each satellite (km/s per year). The
    # averaging period is the Keplerian period of the initial orbit of
    # each satellite
    initialA = np.asarray(sma, dtype=float)
    periods = 2.0 * np.pi * np.sqrt(initialA**3 / mu)
    rawDvs = dv.station_keeping_dv(times, result.inertialPos,
                                   result.inertialVel, periods, mu,
                                   max_fraction)
    # calc_dv() gives NaN for an orbit that is no longer a closed ellipse;
    # such a satellite gets the penalty (not scaled to one year)
    dvs = np.where(np.isnan(rawDvs), float(penalty), rawDvs)
    meanDv = float(np.mean(dvs))

    return Measurements(float(threeSigGDoP), float(threeSigHDoP), meanDv,
                        int(t), GDoP, HDoP, np.asarray(rawDvs, dtype=float))
