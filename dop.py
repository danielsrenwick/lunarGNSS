"""Dilution of precision (DOP) computed with numpy.

The old version called the Orekit DOPComputer once per surface point per
time step (hundreds of thousands of Python -> Java calls per design) and,
if a call failed, left the DOP at 0, which is the best possible value.
This version takes the satellite positions at one instant in the Moon body
frame and computes the DOP for every surface point at the same time with
numpy.  The maths is the same as Orekit DOPComputer.compute():

  * a satellite is visible if its elevation is strictly greater than the
    minimum elevation,
  * each visible satellite gives one row of the matrix H, made of the unit
    line-of-sight vector in the local (east, north, up) frame and -1 for
    the receiver clock,
  * Q = inverse(H^T H), GDOP = sqrt(trace Q), HDOP = sqrt(Q00 + Q11).

Where the DOP cannot be computed (fewer than 4 visible satellites, a
singular H^T H, or bad input) the result is NaN, never 0.
No Orekit import is needed, so importing this module does not start a JVM.
"""
import numpy as np


# minimum number of visible satellites for a position + time solution
MIN_VISIBLE = 4


# computes the GDOP, HDOP and number of visible satellites at every surface
# point (station) for one instant
#   sat_pos      (T, 3) satellite positions in the Moon body frame, metres
#   station_pos  (P, 3) station positions in the Moon body frame, metres
#   station_enu  (P, 3, 3) local unit vectors of each station:
#                [p, 0] = east, [p, 1] = north, [p, 2] = up
#   min_elevation minimum elevation in radians
# returns gdop (P,), hdop (P,), n_visible (P,)
def compute_dop(sat_pos, station_pos, station_enu, min_elevation):
    station_pos = np.asarray(station_pos, dtype=float).reshape(-1, 3)
    P = station_pos.shape[0]
    gdop = np.full(P, np.nan)
    hdop = np.full(P, np.nan)
    n_visible = np.zeros(P, dtype=int)

    try:
        sat_pos = np.asarray(sat_pos, dtype=float).reshape(-1, 3)
        station_enu = np.asarray(station_enu, dtype=float).reshape(P, 3, 3)
        if P == 0 or sat_pos.shape[0] == 0:
            return gdop, hdop, n_visible

        with np.errstate(invalid="ignore", divide="ignore",
                         over="ignore"):
            # line of sight from every station to every satellite, (P, T, 3)
            los = sat_pos[np.newaxis, :, :] - station_pos[:, np.newaxis, :]
            # the same vectors in the local east, north, up axes of each
            # station (this is what Orekit TopocentricFrame does)
            losEnu = np.einsum("pij,ptj->pti", station_enu, los)
            rng = np.sqrt(np.einsum("pti,pti->pt", losEnu, losEnu))
            unit = losEnu / rng[:, :, np.newaxis]

            # elevation = angle above the local horizontal, as in Orekit
            # Vector3D.getDelta() = asin(up / range)
            elevation = np.arcsin(np.clip(unit[:, :, 2], -1.0, 1.0))
            # strict comparison as in DOPComputer; a NaN elevation (for
            # example a satellite whose propagation failed) is not visible
            visible = elevation > min_elevation
            visible &= np.all(np.isfinite(unit), axis=2)
            n_visible = visible.sum(axis=1).astype(int)

            # rows of H: [east, north, up, -1]; rows of satellites that are
            # not visible are set to zero so they add nothing to H^T H
            H = np.empty(unit.shape[:2] + (4,))
            H[:, :, :3] = unit
            H[:, :, 3] = -1.0
            H[~visible] = 0.0

            # normal matrix H^T H of every station, (P, 4, 4)
            HtH = np.einsum("pti,ptj->pij", H, H)

            # only stations with at least 4 visible satellites and a
            # non-singular H^T H get a DOP value, the others keep NaN
            ok = (n_visible >= MIN_VISIBLE) & _non_singular(HtH)
            if np.any(ok):
                Q = _batched_inverse(HtH[ok])
                diag = np.diagonal(Q, axis1=1, axis2=2)
                g = np.sqrt(diag.sum(axis=1))
                h = np.sqrt(diag[:, 0] + diag[:, 1])
                # a numerically bad inverse can give a negative or
                # infinite variance: that is a failure too, so NaN
                g[~np.isfinite(g)] = np.nan
                h[~np.isfinite(h)] = np.nan
                gdop[ok] = g
                hdop[ok] = h
    except Exception:
        # a failure must never look like a good result: all NaN
        gdop = np.full(P, np.nan)
        hdop = np.full(P, np.nan)

    return gdop, hdop, n_visible


# tells which of a stack of 4x4 matrices are non-singular
# The test is the same one numpy.linalg.matrix_rank uses: the smallest
# singular value must be larger than (largest singular value) x 4 x eps
def _non_singular(A):
    if A.shape[0] == 0:
        return np.zeros(0, dtype=bool)
    finite = np.all(np.isfinite(A), axis=(1, 2))
    result = np.zeros(A.shape[0], dtype=bool)
    if np.any(finite):
        s = np.linalg.svd(A[finite], compute_uv=False)
        tol = s[:, 0] * A.shape[-1] * np.finfo(float).eps
        result[finite] = s[:, -1] > tol
    return result


# inverts a stack of matrices in one call; if numpy still finds one of them
# singular, the matrices are inverted one at a time and the singular ones
# give NaN
def _batched_inverse(A):
    try:
        return np.linalg.inv(A)
    except np.linalg.LinAlgError:
        Q = np.full(A.shape, np.nan)
        for k in range(A.shape[0]):
            try:
                Q[k] = np.linalg.inv(A[k])
            except np.linalg.LinAlgError:
                pass
        return Q


# reduces an array of DOP values to one number for the optimiser
# Every NaN (a sample where the DOP could not be computed) is replaced by
# the penalty, then the result is the mean plus three times the population
# standard deviation (ddof=0) of all the values
def dop_statistic(values, penalty):
    values = np.asarray(values, dtype=float).reshape(-1)
    if values.size == 0:
        return float(penalty)
    values = np.where(np.isnan(values), penalty, values)
    return float(np.mean(values) + 3.0 * np.std(values))
