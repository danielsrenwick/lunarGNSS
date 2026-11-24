"""Station-keeping delta-v estimate for each satellite.

This module is pure numpy and does not use Orekit. The simulation gives it
the position and velocity of each satellite (in the Moon inertial frame) at
the sample times, and it estimates the delta-v needed to put each satellite
back on its original orbit at the end of the simulation.

The steps are:
  1. osculating_elements()  a, e, i and the orbit normal at each sample;
     eccentricity_vector()  the eccentricity vector at each sample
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
                            from the angle between the two orbit normals,
                            plus the cost to turn the line of apsides back
                            (apsidal_rotation_angle())
  7. best_common_turn()     a turn of the whole constellation about the
                            lunar pole keeps the Walker pattern and needs
                            no burn. All the end orbits are turned back
                            about the pole by the common angle that gives
                            the lowest delta v before they are compared
                            with the start orbits
  8. phase_angles() and phase_dv()
                            the drift of each satellite along its orbit
                            relative to the other satellites (the Walker
                            slots), and the two burns that remove it
  9. per_year()             the correction for the run is divided by the
                            time span it was measured over and multiplied
                            by one year, so the objective is a rate in km/s
                            per year that does not depend on the length of
                            the run (simulation.duration)
"""
import numpy as np

# one Julian year in seconds, the time unit of the delta v rate
YEAR = 365.25 * 86400.0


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

        e = np.linalg.norm(eccentricity_vector(r, v, mu), axis=-1)

        # inclination is the angle between the orbit normal and the z axis
        # of the frame; clip() protects against rounding just outside +-1
        i = np.arccos(np.clip(hUnit[..., 2], -1.0, 1.0))

    return a, e, i, hUnit


# computes the eccentricity vector from position r (N, 3) in metres and
# velocity v (N, 3) in m/s, for gravitational parameter mu in m^3/s^2.
# The vector points to periapsis and its length is the eccentricity e.
# Returns (N, 3)
def eccentricity_vector(r, v, mu):
    r = np.asarray(r, dtype=float)
    v = np.asarray(v, dtype=float)

    rNorm = np.linalg.norm(r, axis=-1)
    vSquared = np.sum(v * v, axis=-1)
    rDotV = np.sum(r * v, axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (((vSquared - mu / rNorm)[..., np.newaxis] * r) -
                (rDotV[..., np.newaxis] * v)) / mu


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

    h = turn_direction(h0, h1, s)

    return a, e, i, h


# turns the direction of the vector d0 towards the direction of d1 (both
# (..., 3), not necessarily unit vectors) at a constant rate: the result is
# the unit vector at s times the angle between them, in the plane of the
# two vectors. s = 0 gives d0 / |d0|, s = 1 gives d1 / |d1|, and other
# values of s extend the turn. extrapolate_elements() uses it for the orbit
# normal and correction_dv() for the direction of the eccentricity
# vector. Two parallel vectors give d0 / |d0|. A zero vector has no
# direction and gives NaN
def turn_direction(d0, d1, s):
    d0 = np.asarray(d0, dtype=float)
    d1 = np.asarray(d1, dtype=float)

    # unit vectors, and the unit vector w in the plane of the two vectors
    # that is perpendicular to u0 and points towards u1
    with np.errstate(divide="ignore", invalid="ignore"):
        u0 = d0 / np.linalg.norm(d0, axis=-1, keepdims=True)
        u1 = d1 / np.linalg.norm(d1, axis=-1, keepdims=True)
        angle = np.asarray(plane_change_angle(u0, u1))
        cosAngle = np.sum(u0 * u1, axis=-1, keepdims=True)
        w = u1 - cosAngle * u0
        w = w / np.linalg.norm(w, axis=-1, keepdims=True)

        turn = (s * angle)[..., np.newaxis]
        u = np.cos(turn) * u0 + np.sin(turn) * w
    # two parallel vectors give w = 0 / 0; the direction then does not move
    return np.where((angle[..., np.newaxis] > 0.0) & np.isfinite(w), u, u0)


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


# computes the angle in radians (0 to pi) by which the line of apsides
# turns in the orbit plane, from the start orbit to the end orbit.
#   start_e_vector, end_e_vector  eccentricity vectors (..., 3); only their
#                                 directions are used
#   start_normal, end_normal      orbit normals (..., 3)
# The end eccentricity vector is first turned with the rotation that takes
# the end normal onto the start normal (about the axis end x start, by the
# plane change angle). Both vectors are then in the start plane, and the
# angle between them is the turn of the periapsis in that plane. Without
# this step, a plane change alone would show as an apsidal turn.
# A zero eccentricity vector (a circular orbit) has no periapsis; the angle
# is then 0, not NaN. Two parallel or opposite normals need no rotation
def apsidal_rotation_angle(start_e_vector, end_e_vector, start_normal,
                           end_normal):
    e0 = np.asarray(start_e_vector, dtype=float)
    e1 = np.asarray(end_e_vector, dtype=float)
    n0 = np.asarray(start_normal, dtype=float)
    n1 = np.asarray(end_normal, dtype=float)

    with np.errstate(divide="ignore", invalid="ignore"):
        n0 = n0 / np.linalg.norm(n0, axis=-1, keepdims=True)
        n1 = n1 / np.linalg.norm(n1, axis=-1, keepdims=True)

        # Rodrigues rotation of e1 about the unit axis k by the plane change
        # angle theta:
        #   e1 cos(theta) + (k x e1) sin(theta) + k (k . e1) (1 - cos(theta))
        axis = np.cross(n1, n0)
        sinTheta = np.linalg.norm(axis, axis=-1, keepdims=True)
        cosTheta = np.sum(n1 * n0, axis=-1, keepdims=True)
        k = axis / sinTheta
        rotated = (e1 * cosTheta + np.cross(k, e1) * sinTheta +
                   k * np.sum(k * e1, axis=-1, keepdims=True) *
                   (1.0 - cosTheta))
    # parallel or opposite normals give k = 0 / 0: e1 is then already in
    # the start plane
    rotated = np.where(np.isfinite(k), rotated, e1)

    # arctan2 of the unnormalised vectors: a zero vector gives
    # arctan2(0, 0) = 0
    sinAngle = np.linalg.norm(np.cross(e0, rotated), axis=-1)
    cosAngle = np.sum(e0 * rotated, axis=-1)
    return np.arctan2(sinAngle, cosAngle)


# calculates the delta v required to return the satellite
# back to its original orbit - station keeping.
# All inputs can be scalars or arrays over the satellites:
#   start_a, end_a            semi-major axis (m)
#   start_e, end_e            eccentricity
#   start_normal, end_normal  orbit normals (..., 3)
#   mu                        gravitational parameter (m^3/s^2)
#   start_e_vector, end_e_vector
#                             eccentricity vectors (..., 3), optional. Only
#                             their directions are used, for the apsidal
#                             turn (start_e and end_e give the lengths).
#                             Without them the apsidal turn is taken as 0
# Returns the delta v in km/s. The result is NaN for an orbit that is not
# a closed ellipse (a <= 0, e < 0, e >= 1 or NaN), so the caller can
# replace it with a penalty
def calc_dv(start_a, start_e, start_normal, end_a, end_e, end_normal, mu,
            start_e_vector=None, end_e_vector=None):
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

        # Burn 3: the two burns above assume that the periapses of the two
        # orbits point the same way. If the line of apsides has turned by
        # dw in the plane (the Earth turns it by some degrees in 14 days),
        # one burn where the two orbits cross turns it back. The classic
        # cost of this burn is
        #   dv_w = 2 sqrt(mu / p) e sin(dw / 2),   p = a (1 - e^2)
        # with the mean a and the mean e of the start and the end orbit.
        # It is 0 for a circular orbit and largest (2 sqrt(mu / p) e) for
        # a turn of 180 deg. The three burns are added, which is an upper
        # limit: a combined manoeuvre can cost less
        if (start_e_vector is None) != (end_e_vector is None):
            raise ValueError("give both eccentricity vectors or neither")
        if start_e_vector is not None:
            dw = apsidal_rotation_angle(start_e_vector, end_e_vector,
                                        start_normal, end_normal)
            meanA = 0.5 * (a1 + a2)
            meanE = 0.5 * (e1 + e2)
            p = meanA * (1 - meanE * meanE)
            dv = dv + 2 * np.sqrt(mu / p) * meanE * np.sin(dw / 2)

        # only closed elliptical orbits are valid for this model
        valid = (a1 > 0) & (a2 > 0) & (e1 >= 0) & (e1 < 1) & (e2 >= 0) & (
            e2 < 1)
        dv = np.where(valid, dv, np.nan)

    return dv / 1000


# gives the right ascension of the ascending node (rad, -pi to pi) of the
# orbit planes with the normals (..., 3), measured about the z axis of the
# frame. In the Moon inertial frame of Orekit (getInertiallyOrientedFrame)
# the z axis is the lunar pole, the same axis as the z axis of the Moon
# body frame. For a normal n = (sin W sin i, -cos W sin i, cos i), the
# node W is arctan2(n_x, -n_y). An equatorial plane has no node; the value
# is then 0 or pi
def node_angle(normal):
    normal = np.asarray(normal, dtype=float)
    return np.arctan2(normal[..., 0], -normal[..., 1])


# turns the vectors (..., 3) about the z axis of the frame by the angle
# (rad, positive counter-clockwise seen from +z). The z components do not
# change
def rotate_about_z(vectors, angle):
    vectors = np.asarray(vectors, dtype=float)
    c, s = np.cos(angle), np.sin(angle)
    x, y = vectors[..., 0], vectors[..., 1]
    return np.stack([c * x - s * y, s * x + c * y, vectors[..., 2]], axis=-1)


# gives the mean turn (rad) of the nodes of the orbit planes about the
# lunar pole (the z axis). best_common_turn() uses it as one candidate for
# the free turn of the whole design about the pole.
# The Earth and the lunar J2 turn the nodes of all the planes about the
# pole. If all the planes turn by the same angle, the Walker pattern stays
# the same: the planes keep their spacing and the satellites keep their
# slots, so the coverage does not change and no burn is needed. Only the
# turn of each plane relative to the others breaks the pattern.
#   start_normal, end_normal  orbit normals (S, 3) at the first and the last
#                             sample time
#   valid                     (S,) boolean; only these satellites are used
#                             (an orbit that is not a closed ellipse, or a
#                             NaN, must not move the mean of the others)
# The angle is the circular mean of the node changes, so a change of
# +179 deg and one of -179 deg give 180 deg, not 0. Each satellite is
# weighted by sin(i_start) sin(i_end), the horizontal length of its two
# normals: a near-equatorial plane has no well-defined node, and its node
# change must not move the mean. The design is a Walker pattern, so all
# its satellites have the same weight at the start.
# No valid satellite (or only equatorial ones) gives 0. One valid
# satellite gives its own node change
def common_node_rotation(start_normal, end_normal, valid):
    start_normal = np.asarray(start_normal, dtype=float)
    end_normal = np.asarray(end_normal, dtype=float)
    valid = np.asarray(valid, dtype=bool)

    change = node_angle(end_normal[valid]) - node_angle(start_normal[valid])
    weight = (np.hypot(start_normal[valid, 0], start_normal[valid, 1]) *
              np.hypot(end_normal[valid, 0], end_normal[valid, 1]))
    sinSum = float(np.sum(weight * np.sin(change)))
    cosSum = float(np.sum(weight * np.cos(change)))
    if sinSum == 0.0 and cosSum == 0.0:
        return 0.0
    return float(np.arctan2(sinSum, cosSum))


# computes the phase of one satellite along its orbit at each sample: the
# quantity whose drift relative to the other satellites moves it out of
# its Walker slot.
#   times (N,)      sample times in seconds
#   r, v (N, 3)     position (m) and velocity (m/s)
#   mu              gravitational parameter (m^3/s^2)
#   period          the orbital period of the initial orbit (s)
# Returns (phase (N,) in rad, mean inclination in rad).
# The phase is
#   phase = L - (1 - cos(i_mean)) (W - W_first)
# with the mean longitude L = W + w + M (node W, argument of periapsis w
# and mean anomaly M) and the mean inclination i_mean of the samples. A
# change of the phase is then
#   d(phase) = d(w + M) + cos(i_mean) dW
# d(w + M) is the move along the orbit from the node. A turn of the node by
# dW also moves the satellite along the orbit, by dW cos(i): the turn
# about the pole has this component along the orbit normal. The rest of
# the turn (dW sin(i)) is the plane change. The single plane-change burn
# of calc_dv() keeps the position of the satellite, so after it the
# satellite is dW cos(i) ahead in the start plane. At i = 0 the phase is
# the mean longitude, and at i = 90 deg it is w + M; it is defined also
# where the node is not (i = 0).
# M comes from the true anomaly through Kepler's equation, so the phase
# grows at a constant rate on a Keplerian orbit, also when e > 0. The
# eccentricity vector gives the true anomaly; for e = 0 the true and the
# mean anomaly are the same, and the direction of periapsis has no effect.
# The angles are unwrapped over the samples. To make this safe for any
# sample step, the nominal motion 2 pi (t - t0) / period is removed before
# np.unwrap and added again. A period that is NaN or not positive gives no
# nominal motion; the samples must then be less than half an orbit apart.
# A sample with e > 1 gives NaN, and np.unwrap carries a NaN to all the
# later samples
def phase_angles(times, r, v, mu, period):
    times = np.asarray(times, dtype=float)
    r = np.asarray(r, dtype=float)
    v = np.asarray(v, dtype=float)

    with np.errstate(divide="ignore", invalid="ignore"):
        h = np.cross(r, v)
        hUnit = h / np.linalg.norm(h, axis=-1, keepdims=True)
        incl = np.arccos(np.clip(hUnit[..., 2], -1.0, 1.0))

        # true argument of latitude u: the angle from the node line to r in
        # the orbit plane. The node line is a unit vector for every node
        # value, so u + W is the true longitude also at i = 0
        node = node_angle(hUnit)
        nodeLine = np.stack([np.cos(node), np.sin(node),
                             np.zeros_like(node)], axis=-1)
        u = np.arctan2(np.sum(r * np.cross(hUnit, nodeLine), axis=-1),
                       np.sum(r * nodeLine, axis=-1))

        # equation of the centre nu - M from the eccentricity vector:
        #   e cos(nu) = e_vec . r_unit,  e sin(nu) = (h_unit x e_vec) . r_unit
        #   E = 2 arctan2(sqrt(1 - e) sin(nu / 2), sqrt(1 + e) cos(nu / 2))
        #   M = E - e sin(E)
        eVector = eccentricity_vector(r, v, mu)
        e = np.linalg.norm(eVector, axis=-1)
        rUnit = r / np.linalg.norm(r, axis=-1, keepdims=True)
        nu = np.arctan2(np.sum(np.cross(hUnit, eVector) * rUnit, axis=-1),
                        np.sum(eVector * rUnit, axis=-1))
        E = 2.0 * np.arctan2(np.sqrt(1.0 - e) * np.sin(nu / 2.0),
                             np.sqrt(1.0 + e) * np.cos(nu / 2.0))
        M = E - e * np.sin(E)

        longitude = node + u - (nu - M)

    period = float(period)
    if np.isfinite(period) and period > 0.0:
        nominal = 2.0 * np.pi * (times - times[0]) / period
    else:
        nominal = np.zeros_like(times)
    longitude = np.unwrap(longitude - nominal) + nominal
    node = np.unwrap(node)

    meanIncl = float(np.mean(incl))
    phase = longitude - (1.0 - np.cos(meanIncl)) * (node - node[0])
    return phase, meanIncl


# gives the delta v (km/s) that removes a phase error along the orbit with
# two tangential burns, for a near-circular orbit.
#   a          semi-major axis (m), scalar or (S,)
#   phase      phase error to remove (rad), scalar or (S,)
#   duration   the time (s) over which the error is removed
# The phase of each satellite relative to the others is what keeps the
# Walker slots, so a satellite that drifts ahead or behind the others must
# be moved back. The first burn changes a a little, so that the mean
# motion n differs by dn = phase / duration and the error closes in the
# given time. The second burn restores a. With n^2 a^3 = mu:
#   da / a = -(2 / 3) dn / n
# and each tangential burn costs (v / 2) |da| / a with v = n a, so the two
# burns cost
#   dv = v |da| / a = (2 / 3) a |dn| = (2 / 3) a |phase| / duration
# A duration that is not positive gives 0 (nothing to remove in no time)
def phase_dv(a, phase, duration):
    a = np.asarray(a, dtype=float)
    phase = np.asarray(phase, dtype=float)
    duration = float(duration)
    if not duration > 0.0:
        return np.zeros(np.broadcast(a, phase).shape)
    return (2.0 / 3.0) * a * np.abs(phase) / duration / 1000


# step (rad) of the coarse search of best_common_turn(): 5 deg
TURN_GRID_STEP = np.radians(5.0)


# finds the turn about the lunar pole that is free for the whole design:
# the angle (rad) that gives the lowest total delta v of the valid
# satellites.
#   cost        a function of the turn angle that gives the delta v (S,) of
#               each satellite after its end orbit is turned back by this
#               angle
#   valid       (S,) boolean; only these satellites are added
#   candidates  angles that are tried first (for example 0 and the mean
#               node change of common_node_rotation())
# A turn of all the satellites together about the pole changes neither the
# Walker pattern nor the coverage, so every angle is free, and the cheapest
# one is used. The mean node change alone is not good enough: the Earth
# also turns the line of apsides of each orbit, and for an eccentric or a
# near-equatorial orbit this turn is often larger, and in another
# direction, than the turn of the node. A turn by the mean node change then
# adds an apsidal cost to every satellite.
# The search tries the candidates and a grid of TURN_GRID_STEP over the
# whole circle, then refines the best angle with a golden-section search
# within one grid step on each side. The result is never worse than a
# candidate, so with 0 as a candidate the common turn can only lower the
# delta v. No valid satellite gives 0
def best_common_turn(cost, valid, candidates=(0.0, )):
    valid = np.asarray(valid, dtype=bool)
    if not np.any(valid):
        return 0.0

    def total(angle):
        return float(np.sum(np.asarray(cost(angle))[valid]))

    angles = list(candidates) + list(
        np.arange(-np.pi, np.pi, TURN_GRID_STEP))
    values = [total(angle) for angle in angles]
    best = int(np.argmin(values))
    bestAngle, bestValue = float(angles[best]), values[best]

    # golden-section search in [best - step, best + step]
    ratio = (np.sqrt(5.0) - 1.0) / 2.0
    low, high = bestAngle - TURN_GRID_STEP, bestAngle + TURN_GRID_STEP
    x1 = high - ratio * (high - low)
    x2 = low + ratio * (high - low)
    f1, f2 = total(x1), total(x2)
    for _ in range(60):
        if f1 <= f2:
            high, x2, f2 = x2, x1, f1
            x1 = high - ratio * (high - low)
            f1 = total(x1)
        else:
            low, x1, f1 = x1, x2, f2
            x2 = low + ratio * (high - low)
            f2 = total(x2)
    refined = x1 if f1 <= f2 else x2
    refinedValue = min(f1, f2)
    if refinedValue < bestValue:
        bestAngle = refined
    # the same orientation as an angle from -pi to pi
    return float(np.arctan2(np.sin(bestAngle), np.cos(bestAngle)))


# converts a delta v for the time span of the run into a rate per year.
# dv (km/s, scalar or array) is the correction for the drift from the first
# to the last sample time; times (T,) are the sample times in seconds.
# Returns dv * YEAR / span in km/s per year, with span = t_end - t0, the
# time over which the drift is measured. This assumes that the drift
# continues at the same rate. Then a run of 28 days gives about twice the
# correction of a run of 14 days, and the same rate. The phase cost of
# correction_dv() is an exception: see there.
# With one sample only (span 0) nothing can drift, and the correction is
# returned as it is (0, or NaN for an invalid orbit). A NaN stays NaN
def per_year(dv, times):
    times = np.asarray(times, dtype=float)
    dv = np.asarray(dv, dtype=float)
    span = float(np.max(times) - np.min(times))
    if not span > 0.0:
        return dv
    return dv * (YEAR / span)


# computes the station-keeping delta v rate of each satellite, in km/s per
# year: the correction of correction_dv() for the run, converted with
# per_year(). The arguments are those of correction_dv(). For a drift at a
# constant rate the rate does not depend on simulation.duration, so the
# limits constraints.max_dv_per_year and results.max_dv_per_year are equally
# strict for every run length (except for the phase cost, which becomes
# smaller for a longer run; see correction_dv()).
# NaN (an orbit that is not a closed ellipse) stays NaN
def station_keeping_dv(times, inertial_pos, inertial_vel, periods, mu,
                       max_fraction):
    return per_year(correction_dv(times, inertial_pos, inertial_vel, periods,
                                  mu, max_fraction), times)


# computes the delta v (km/s) that puts each satellite back on its start
# orbit at the end of the run: the total correction for the drift from the
# first to the last sample time, not a rate (see station_keeping_dv()).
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
# The eccentricity is averaged as a vector, not only as its length, so the
# turn of the line of apsides is seen too. The mean e is the length of the
# mean vector. The length is extended linearly like a, and the direction
# turns at a constant rate like the normal. For a near-circular orbit the
# direction of the mean vector is not defined; the apsidal turn is then 0
# (its cost is about 0 anyway, because it is proportional to e).
# The satellites of a design are not independent. A turn of all the
# orbits together about the lunar pole keeps the Walker pattern and the
# coverage, so it needs no burn. The end orbit of every satellite (normal
# and eccentricity vector) is turned back about the pole by a common angle
# before calc_dv() compares it with the start orbit. Every common angle is
# free, so best_common_turn() takes the one with the lowest total delta v
# (0 and the mean node change are tried first). The inclination changes,
# and the node and apsidal changes of each orbit relative to the others,
# stay in the cost.
# The phase of each satellite along its orbit (phase_angles()) is averaged
# over the same windows and extended to the first and the last sample time
# like the other elements. Its drift is taken relative to the nominal
# motion of the initial orbit (2 pi span / period) and then relative to the
# mean drift of the constellation, because a common drift along the orbits
# keeps the satellites in their slots. The rest is the phase error of the
# satellite; phase_dv() gives the cost to remove it within the run, and
# this cost is added to calc_dv(). For a phase error that grows linearly in
# time, this cost for the run does not grow with the run, so its rate per
# year is smaller for a longer run.
# A satellite whose orbit is not a closed ellipse, or whose elements are
# NaN, is not used for the common turn or the mean phase drift, and its
# delta v stays NaN. For a design of one satellite the common turn and the
# mean phase drift are those of the satellite itself: its node drift and
# its phase drift cost nothing.
# The helpers are looked up as module globals at each call, so a test can
# still patch dv.calc_dv
def correction_dv(times, inertial_pos, inertial_vel, periods, mu,
                  max_fraction):
    times = np.asarray(times, dtype=float)
    nSats = inertial_pos.shape[1]
    startA, startE = np.empty(nSats), np.empty(nSats)
    endA, endE = np.empty(nSats), np.empty(nSats)
    startNormal, endNormal = np.empty((nSats, 3)), np.empty((nSats, 3))
    startEVector, endEVector = np.empty((nSats, 3)), np.empty((nSats, 3))
    phaseDrift, meanIncl = np.empty(nSats), np.empty(nSats)
    span = float(times[-1] - times[0])

    for j in range(nSats):
        a, _, i, hUnit = osculating_elements(inertial_pos[:, j],
                                             inertial_vel[:, j], mu)
        eVector = eccentricity_vector(inertial_pos[:, j], inertial_vel[:, j],
                                      mu)
        window = window_length(times, periods[j], max_fraction)
        first, last = averaging_windows(times, window)

        # mean elements over each window, with e from the mean vector
        startVector = np.mean(eVector[first], axis=0)
        endVector = np.mean(eVector[last], axis=0)
        e = np.linalg.norm(eVector, axis=-1)
        startMean = mean_elements(a[first], e[first], i[first], hUnit[first])
        endMean = mean_elements(a[last], e[last], i[last], hUnit[last])
        startMean = (startMean[0], np.linalg.norm(startVector), startMean[2],
                     startMean[3])
        endMean = (endMean[0], np.linalg.norm(endVector), endMean[2],
                   endMean[3])

        # mean elements at the first and at the last sample time
        c0, c1 = window_centres(times, first, last)
        startA[j], startE[j], _, startNormal[j] = extrapolate_elements(
            startMean, endMean, c0, c1, times[0])
        endA[j], endE[j], _, endNormal[j] = extrapolate_elements(
            startMean, endMean, c0, c1, times[-1])

        # direction of the eccentricity vector at the first and the last
        # sample time; no direction (a zero vector) gives a zero vector
        baseline = c1 - c0
        for target, t in ((startEVector, times[0]), (endEVector, times[-1])):
            s = (t - c0) / baseline if baseline > 0.0 else 0.0
            direction = turn_direction(startVector, endVector, s)
            target[j] = np.where(np.isfinite(direction), direction, 0.0)

        # phase drift from the first to the last sample time, from the two
        # window means and extended linearly like a, less the nominal motion
        # of the initial orbit
        phase, meanIncl[j] = phase_angles(times, inertial_pos[:, j],
                                          inertial_vel[:, j], mu, periods[j])
        if baseline > 0.0:
            drift = ((np.mean(phase[last]) - np.mean(phase[first])) * span /
                     baseline)
        else:
            drift = 0.0
        period = float(periods[j])
        if np.isfinite(period) and period > 0.0:
            drift -= 2.0 * np.pi * span / period
        phaseDrift[j] = drift

    # satellites that can be used for the common means
    with np.errstate(invalid="ignore"):
        valid = ((startA > 0) & (endA > 0) & (startE >= 0) & (startE < 1) &
                 (endE >= 0) & (endE < 1) &
                 np.all(np.isfinite(startNormal), axis=-1) &
                 np.all(np.isfinite(endNormal), axis=-1) &
                 np.isfinite(phaseDrift) & np.isfinite(meanIncl))

    # the delta v of each satellite after its end orbit (normal and
    # eccentricity vector) is turned back about the pole by `turn`. The
    # turn also moves each satellite along its orbit by turn cos(i) (see
    # phase_angles()); the rest of the phase drift is compared with the
    # mean of the constellation
    def cost(turn):
        normal = rotate_about_z(endNormal, -turn)
        eVector = rotate_about_z(endEVector, -turn)
        drift = phaseDrift - np.cos(meanIncl) * turn
        if np.any(valid):
            drift = drift - np.mean(drift[valid])
        return calc_dv(startA, startE, startNormal, endA, endE, normal, mu,
                       start_e_vector=startEVector,
                       end_e_vector=eVector) + phase_dv(
                           0.5 * (startA + endA), drift, span)

    turn = best_common_turn(
        cost, valid,
        candidates=(0.0, common_node_rotation(startNormal, endNormal, valid)))
    return cost(turn)
