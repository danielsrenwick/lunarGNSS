"""Station-keeping delta-v estimate for each satellite.

This module is pure numpy and does not use Orekit. The simulation gives it
the position and velocity of each satellite (in the Moon inertial frame) at
the sample times, and it estimates the delta-v needed to put each satellite
back on its original orbit at the end of the simulation.

The steps are:
  1. osculating_elements()  a, e, i and the orbit normal at each sample
  2. window_length()        the averaging length: one orbital period, but
                            never more than half of the sampled span
  3. averaging_windows()    the samples in the first and last window
  4. mean_elements()        average of the elements over each window
  5. window_centres() and extrapolate_elements()
                            the two window means are taken at the window
                            centres, which are less than the full span
                            apart. The drift between them is extended
                            linearly to the first and the last sample time,
                            so that every design is compared over the same
                            time, whatever its orbital period
  6. calc_dv()              two-burn manoeuvre from the end orbit back to the
                            start orbit, with the plane change angle taken
                            from the angle between the two orbit normals
"""
import numpy as np


# computes the osculating (instantaneous two-body) elements from position
# r (N, 3) in metres and velocity v (N, 3) in m/s, for gravitational
# parameter mu in m^3/s^2.
# Returns a (N,) in metres, e (N,), i (N,) in radians and the unit orbit
# normal h_unit (N, 3), the direction of the angular momentum r x v
def osculating_elements(r, v, mu):
    r = np.asarray(r, dtype=float)
    v = np.asarray(v, dtype=float)

    rNorm = np.linalg.norm(r, axis=-1)
    vSquared = np.sum(v * v, axis=-1)

    # specific angular momentum and its unit vector (the orbit normal)
    h = np.cross(r, v)
    hNorm = np.linalg.norm(h, axis=-1)

    with np.errstate(divide="ignore", invalid="ignore"):
        hUnit = h / hNorm[..., np.newaxis]

        # semi-major axis from the vis-viva equation
        a = 1.0 / (2.0 / rNorm - vSquared / mu)

        # eccentricity vector, which points to periapsis
        rDotV = np.sum(r * v, axis=-1)
        eVector = (((vSquared - mu / rNorm)[..., np.newaxis] * r) -
                   (rDotV[..., np.newaxis] * v)) / mu
        e = np.linalg.norm(eVector, axis=-1)

        # inclination is the angle between the orbit normal and the z axis
        # of the frame; clip() protects against rounding just outside +-1
        i = np.arccos(np.clip(hUnit[..., 2], -1.0, 1.0))

    return a, e, i, hUnit


# selects the samples used to compute the mean elements at the start and
# at the end of the simulation.
# times (N,) are the sample times in seconds and period is one orbital
# period in seconds. Returns two boolean masks:
#   first_mask  samples with t - t0 < period   (the first orbital period)
#   last_mask   samples with t_end - t < period (the last orbital period)
# Each mask holds at least one sample, even if the period is shorter than
# the sample interval
def averaging_windows(times, period):
    times = np.asarray(times, dtype=float)
    if times.ndim != 1 or times.size == 0:
        raise ValueError("times must be a non-empty one-dimensional array")

    t0 = np.min(times)
    tEnd = np.max(times)

    # a NaN period gives False for every comparison, so the fallback below
    # then uses only the first and the last sample
    with np.errstate(invalid="ignore"):
        firstMask = (times - t0) < period
        lastMask = (tEnd - times) < period

    if not np.any(firstMask):
        firstMask[np.argmin(times)] = True
    if not np.any(lastMask):
        lastMask[np.argmax(times)] = True

    return firstMask, lastMask


# gives the length in seconds of the averaging windows for one satellite.
# times (N,) are the sample times in seconds and period is its orbital
# period in seconds.
# The length is one orbital period, so that the average removes the
# short-period oscillation, but it is never more than max_fraction of the
# sampled span (t_end - t0). With max_fraction = 0.5 the first and the last
# window can never share a sample: without this limit, an orbit whose
# period is longer than half the run (a > about 35,700 km for 14 days) has
# overlapping windows, and an orbit whose period is longer than the run has
# two identical windows and a delta v of exactly 0.
# For such a long period the windows are shorter than one orbit, so part of
# the short-period oscillation stays in the mean elements; this cannot be
# avoided without a longer simulation.
# A NaN period gives NaN, which averaging_windows() turns into single
# samples
def window_length(times, period, max_fraction=0.5):
    times = np.asarray(times, dtype=float)
    span = float(np.max(times) - np.min(times))
    return np.minimum(float(period), max_fraction * span)


# gives the centre times (c0, c1) of the first and the last averaging
# window, as the mean of the sample times in each mask. The mean elements
# of a window belong to this time: for a drift that is linear in time, the
# average over the samples equals the value at the mean sample time
def window_centres(times, first_mask, last_mask):
    times = np.asarray(times, dtype=float)
    return float(np.mean(times[first_mask])), float(np.mean(times[last_mask]))


# extends the drift between two sets of mean elements linearly in time.
# start and end are tuples (a, e, i, h_unit) of mean elements at the window
# centres c0 and c1 (seconds); t is the time (seconds) at which the elements
# are wanted, usually the first or the last sample time. Returns (a, e, i,
# h_unit) at time t:
#   a, e, i  x(t) = x0 + (x1 - x0) * (t - c0) / (c1 - c0)
#            e cannot be negative, so a drift through 0 stops at 0
#   h_unit   the normal turns in the plane of the two normals, at a
#            constant rate, by the angle plane_change_angle(h0, h1) for each
#            (c1 - c0) of time
# a, e and i can be scalars or arrays over satellites; h_unit is then (3,)
# or (..., 3). If c1 <= c0 (one sample only) there is no drift to extend
# and the start elements are returned
def extrapolate_elements(start, end, c0, c1, t):
    a0, e0, i0, h0 = [np.asarray(x, dtype=float) for x in start]
    a1, e1, i1, h1 = [np.asarray(x, dtype=float) for x in end]

    baseline = float(c1) - float(c0)
    if not baseline > 0.0:
        return a0, e0, i0, h0
    s = (float(t) - float(c0)) / baseline

    a = a0 + s * (a1 - a0)
    e = np.maximum(e0 + s * (e1 - e0), 0.0)
    i = i0 + s * (i1 - i0)

    # unit normals, and the unit vector w in the plane of the two normals
    # that is perpendicular to u0 and points towards u1
    with np.errstate(divide="ignore", invalid="ignore"):
        u0 = h0 / np.linalg.norm(h0, axis=-1, keepdims=True)
        u1 = h1 / np.linalg.norm(h1, axis=-1, keepdims=True)
        angle = np.asarray(plane_change_angle(u0, u1))
        cosAngle = np.sum(u0 * u1, axis=-1, keepdims=True)
        w = u1 - cosAngle * u0
        w = w / np.linalg.norm(w, axis=-1, keepdims=True)

        turn = (s * angle)[..., np.newaxis]
        h = np.cos(turn) * u0 + np.sin(turn) * w
    # two parallel normals give w = 0 / 0; the plane then does not move
    h = np.where((angle[..., np.newaxis] > 0.0) & np.isfinite(w), h, u0)

    return a, e, i, h


# averages the elements over the samples on axis 0.
# The osculating elements are not constant within one orbit: the lunar
# gravity field, the Earth and the Sun make a, e and i oscillate around
# their mean values at the orbital period (and at harmonics of it). If the
# delta-v is computed from the osculating elements at two single instants,
# a large part of the result is this short-period oscillation, which changes
# with the position of the satellite in its orbit at those two instants and
# does not need any manoeuvre. The average over one full orbital period
# removes most of the short-period terms and leaves the slow (secular and
# long-period) drift, which is what station keeping must correct.
# a, e and i can be (N,) or (N, S) for S satellites; h_unit is then
# (N, 3) or (N, S, 3). The mean normal is normalised to unit length again
def mean_elements(a, e, i, h_unit):
    a = np.asarray(a, dtype=float)
    e = np.asarray(e, dtype=float)
    i = np.asarray(i, dtype=float)
    h_unit = np.asarray(h_unit, dtype=float)

    meanA = np.mean(a, axis=0)
    meanE = np.mean(e, axis=0)
    meanI = np.mean(i, axis=0)

    meanH = np.mean(h_unit, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        meanH = meanH / np.linalg.norm(meanH, axis=-1, keepdims=True)

    return meanA, meanE, meanI, meanH


# computes the angle in radians between two orbit planes, given their
# normals h0 and h1 (..., 3). The normals do not need to be unit vectors.
# The angle is computed with arctan2(|h0 x h1|, h0 . h1). This is the same
# angle as arccos(h0 . h1) for unit vectors, but it is accurate for the very
# small angles typical of station keeping (arccos loses precision near 1)
# and it cannot fail when rounding puts the dot product just outside +-1.
# Unlike the old |i2 - i1|, this angle includes a change in the right
# ascension of the ascending node: two orbits with equal inclinations but
# different RAAN are in different planes
def plane_change_angle(h0, h1):
    h0 = np.asarray(h0, dtype=float)
    h1 = np.asarray(h1, dtype=float)

    with np.errstate(divide="ignore", invalid="ignore"):
        u0 = h0 / np.linalg.norm(h0, axis=-1, keepdims=True)
        u1 = h1 / np.linalg.norm(h1, axis=-1, keepdims=True)

    sinAngle = np.linalg.norm(np.cross(u0, u1), axis=-1)
    cosAngle = np.clip(np.sum(u0 * u1, axis=-1), -1.0, 1.0)

    return np.arctan2(sinAngle, cosAngle)


# calculates the delta v required to return the satellite
# back to its original orbit - station keeping.
# All inputs can be scalars or arrays over the satellites:
#   start_a, end_a            semi-major axis (m)
#   start_e, end_e            eccentricity
#   start_normal, end_normal  orbit normals (..., 3)
#   mu                        gravitational parameter (m^3/s^2)
# Returns the delta v in km/s. The result is NaN for an orbit that is not
# a closed ellipse (a <= 0, e < 0, e >= 1 or NaN), so the caller can
# replace it with a penalty
def calc_dv(start_a, start_e, start_normal, end_a, end_e, end_normal, mu):
    # final orbit of the satellite after propagation
    a1 = np.asarray(end_a, dtype=float)
    e1 = np.asarray(end_e, dtype=float)
    # initial orbit of the satellite before propagation
    a2 = np.asarray(start_a, dtype=float)
    e2 = np.asarray(start_e, dtype=float)

    with np.errstate(divide="ignore", invalid="ignore"):
        # computes the delta v required for a two-manoeuvre
        # Hohmann transfer and out of plane burn.
        # Burn 1: at the periapsis of the end orbit, change the speed to
        # enter a transfer orbit whose apoapsis is at the apoapsis radius of
        # the start orbit
        rp1 = a1 * (1 - e1)
        vp1 = np.sqrt(mu * ((2 / rp1) - (1 / a1)))

        ra2 = a2 * (1 + e2)
        at = 0.5 * (rp1 + ra2)

        tv1 = np.sqrt(mu * ((2 / rp1) - (1 / at)))
        dv1 = np.abs(tv1 - vp1)

        # Burn 2: at the apoapsis of the transfer orbit, change to the
        # speed of the start orbit and rotate the velocity into the plane of
        # the start orbit in one combined burn
        tv2 = np.sqrt(mu * ((2 / ra2) - (1 / at)))
        va2 = np.sqrt(mu * ((2 / ra2) - (1 / a2)))

        # the plane change angle is the angle between the orbit normals,
        # which includes changes in both inclination and RAAN
        di = plane_change_angle(start_normal, end_normal)

        # law of cosines for the combined burn:
        #   dv2^2 = tv2^2 + va2^2 - 2 tv2 va2 cos(di)
        # written as (tv2 - va2)^2 + 4 tv2 va2 sin^2(di / 2), which is the
        # same value but can never become slightly negative through
        # rounding (which would give NaN for identical orbits)
        dv2 = np.sqrt(
            np.square(tv2 - va2) + 4 * tv2 * va2 * np.square(np.sin(di / 2)))

        dv = dv1 + dv2

        # only closed elliptical orbits are valid for this model
        valid = (a1 > 0) & (a2 > 0) & (e1 >= 0) & (e1 < 1) & (e2 >= 0) & (
            e2 < 1)
        dv = np.where(valid, dv, np.nan)

    return dv / 1000


# computes the station-keeping delta v of each satellite (km/s).
# times (T,) are the sample times in seconds from the start, inertial_pos
# and inertial_vel are (T, S, 3), and periods (S,) is the initial orbital
# period of each satellite.
# The orbital elements are averaged over a window at the start and a window
# at the end of the run (mean elements), because the osculating elements at
# a single instant also contain the short-period oscillation within each
# orbit. Each window is one orbital period long, but not longer than
# max_fraction of the run (delta_v.window_max_fraction of the settings
# file), so the two windows never overlap (see window_length).
# The two window means belong to the window centres, which are only about
# (run - window) apart. The drift between them is therefore extended
# linearly to the first and the last sample time, so that the delta v of
# every design is measured over the whole run. Without this, a long period
# hid most of the drift (only 17 % of it was seen at a = 50,000 km), and
# the optimiser was pushed towards high orbits.
# This was analysis.stationKeepingDv(); the body is unchanged, so the
# results are the same bit for bit. The helpers are looked up as module
# globals at each call, so a test can still patch dv.calc_dv
def station_keeping_dv(times, inertial_pos, inertial_vel, periods, mu,
                       max_fraction):
    times = np.asarray(times, dtype=float)
    nSats = inertial_pos.shape[1]
    startA, startE = np.empty(nSats), np.empty(nSats)
    endA, endE = np.empty(nSats), np.empty(nSats)
    startNormal, endNormal = np.empty((nSats, 3)), np.empty((nSats, 3))

    for j in range(nSats):
        a, e, i, hUnit = osculating_elements(inertial_pos[:, j],
                                             inertial_vel[:, j], mu)
        window = window_length(times, periods[j], max_fraction)
        first, last = averaging_windows(times, window)
        startMean = mean_elements(a[first], e[first], i[first], hUnit[first])
        endMean = mean_elements(a[last], e[last], i[last], hUnit[last])

        # mean elements at the first and at the last sample time
        c0, c1 = window_centres(times, first, last)
        startA[j], startE[j], _, startNormal[j] = extrapolate_elements(
            startMean, endMean, c0, c1, times[0])
        endA[j], endE[j], _, endNormal[j] = extrapolate_elements(
            startMean, endMean, c0, c1, times[-1])

    return calc_dv(startA, startE, startNormal, endA, endE, endNormal, mu)
