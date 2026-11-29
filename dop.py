"""Dilution of precision (DOP) computed with numpy.

The old version called the Orekit DOPComputer once per surface point per
time step (hundreds of thousands of Python -> Java calls per design) and,
if a call failed, left the DOP at 0, which is the best possible value.
This version takes the satellite positions at one instant in the Moon body
frame and computes the DOP for every surface point at the same time with
numpy. dop_series() does this for many instants and calculates the station
geometry only once. Matrix products (BLAS) give the line-of-sight vectors
and the normal matrices, which made the DOP 5 to 8 times faster than the
earlier einsum version.  The maths is the same as Orekit DOPComputer.compute():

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

# the singular test of _non_singular() (an SVD of each 4x4 normal matrix)
# cost as much as the rest of the DOP calculation. For a symmetric positive
# semi-definite matrix M with inverse Q, the condition number is at most
# trace(M) * trace(Q). If this product is below SCREEN_LIMIT, the matrix is
# far from the limit of _non_singular() (a condition number of about 1e15)
# and needs no SVD. Only the few matrices above it get the exact test
SCREEN_LIMIT = 1.0e12


# the station geometry that does not change with time, calculated once for
# a series of instants (see dop_series)
#   enu_rows     (3P, 3) the east, north and up vectors of every station,
#                one row each, so that one matrix product gives the local
#                coordinates of all the satellites at all the stations
#   station_enu  (P, 3) the position of each station in its own east,
#                north and up axes
def _prepare_stations(station_pos, station_enu):
    station_pos = np.asarray(station_pos, dtype=float).reshape(-1, 3)
    P = station_pos.shape[0]
    station_enu = np.asarray(station_enu, dtype=float).reshape(P, 3, 3)
    enu_rows = station_enu.reshape(3 * P, 3)
    station_local = np.einsum("pkj,pj->pk", station_enu, station_pos)
    return enu_rows, station_local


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
    try:
        geometry = _prepare_stations(station_pos, station_enu)
    except Exception:
        return np.full(P, np.nan), np.full(P, np.nan), np.zeros(P, dtype=int)
    return _dop_one(sat_pos, P, geometry, min_elevation)


# computes the DOP for a series of instants with the same stations
#   sat_pos_series  (K, T, 3) satellite positions at K instants (or a list
#                   of K arrays of shape (T_k, 3))
# returns gdop (K, P), hdop (K, P), n_visible (K, P)
# The result at each instant is the same as compute_dop() for that instant,
# but the station geometry is calculated only once
def dop_series(sat_pos_series, station_pos, station_enu, min_elevation):
    station_pos = np.asarray(station_pos, dtype=float).reshape(-1, 3)
    P = station_pos.shape[0]
    K = len(sat_pos_series)
    gdop = np.full((K, P), np.nan)
    hdop = np.full((K, P), np.nan)
    n_visible = np.zeros((K, P), dtype=int)
    try:
        geometry = _prepare_stations(station_pos, station_enu)
    except Exception:
        return gdop, hdop, n_visible
    for k in range(K):
        gdop[k], hdop[k], n_visible[k] = _dop_one(sat_pos_series[k], P,
                                                  geometry, min_elevation)
    return gdop, hdop, n_visible


# the DOP of all P stations at one instant, with the station geometry from
# _prepare_stations(). Where the DOP cannot be computed the result is NaN
def _dop_one(sat_pos, P, geometry, min_elevation):
    gdop = np.full(P, np.nan)
    hdop = np.full(P, np.nan)
    n_visible = np.zeros(P, dtype=int)

    try:
        enu_rows, station_local = geometry
        sat_pos = np.asarray(sat_pos, dtype=float).reshape(-1, 3)
        if P == 0 or sat_pos.shape[0] == 0:
            return gdop, hdop, n_visible

        with np.errstate(invalid="ignore", divide="ignore",
                         over="ignore"):
            # line of sight from every station to every satellite in the
            # local east, north, up axes of each station (this is what
            # Orekit TopocentricFrame does), (P, 3, T). The rotation is
            # linear, so ENU(sat - station) = ENU(sat) - ENU(station), and
            # ENU(sat) for all stations is one matrix product
            los = (enu_rows @ sat_pos.T).reshape(P, 3, -1)
            los -= station_local[:, :, np.newaxis]
            rng = np.sqrt(np.einsum("pit,pit->pt", los, los))
            unit = los / rng[:, np.newaxis, :]

            # elevation = angle above the local horizontal, as in Orekit
            # Vector3D.getDelta() = asin(up / range)
            elevation = np.arcsin(np.clip(unit[:, 2, :], -1.0, 1.0))
            # strict comparison as in DOPComputer; a NaN elevation (for
            # example a satellite whose propagation failed) is not visible
            visible = elevation > min_elevation
            visible &= np.all(np.isfinite(unit), axis=1)
            n_visible = visible.sum(axis=1).astype(int)

            # columns of H^T: [east, north, up, -1]; the columns of
            # satellites that are not visible are zero, so they add nothing
            # to H^T H
            Ht = np.empty((P, 4, unit.shape[2]))
            Ht[:, :3, :] = unit
            Ht[:, 3, :] = -1.0
            Ht = np.where(visible[:, np.newaxis, :], Ht, 0.0)

            # normal matrix H^T H of every station, (P, 4, 4)
            HtH = Ht @ Ht.transpose(0, 2, 1)

            # only stations with at least 4 visible satellites and a
            # non-singular H^T H get a DOP value, the others keep NaN
            ok = (n_visible >= MIN_VISIBLE) & np.all(np.isfinite(HtH),
                                                     axis=(1, 2))
            index = np.flatnonzero(ok)
            if index.size:
                Q = _batched_inverse(HtH[index])
                diag = np.diagonal(Q, axis1=1, axis2=2)
                trace = diag.sum(axis=1)
                # the cheap screen (see SCREEN_LIMIT); matrices that fail
                # it get the exact test of _non_singular()
                bound = np.trace(HtH[index], axis1=1, axis2=2) * trace
                doubt = ~(np.isfinite(bound) & (bound < SCREEN_LIMIT))
                good = np.ones(index.size, dtype=bool)
                if np.any(doubt):
                    good[doubt] = _non_singular(HtH[index[doubt]])
                g = np.sqrt(trace)
                h = np.sqrt(diag[:, 0] + diag[:, 1])
                # a numerically bad inverse can give a negative or
                # infinite variance: that is a failure too, so NaN
                g[~np.isfinite(g)] = np.nan
                h[~np.isfinite(h)] = np.nan
                gdop[index[good]] = g[good]
                hdop[index[good]] = h[good]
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
