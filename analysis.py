# Simulates one constellation design and returns its performance:
#   [3 sigma GDoP, 3 sigma HDoP, mean station-keeping delta v (km/s),
#    number of satellites]
# The steps are:
#   1. build the Moon, the surface sample points and the constellation
#   2. propagate every satellite with Orekit and store, at each sample time,
#      its position and velocity in the Moon inertial frame and its position
#      in the Moon body frame (numpy arrays)
#   3. compute the DOP of every surface point at every sample time in numpy
#      (dop.py) and take the 3 sigma value of each
#   4. compute the station-keeping delta v of every satellite from its mean
#      orbital elements at the start and at the end of the run (dv.py)
#
# The settings module is imported as "settings", because the design vector
# passed to constellationAnalysis() has always been called "config"
from collections import namedtuple
from math import radians

import numpy as np

import config as settings
import orekit_setup
import dop
import dv
from propagator import satellite
from constellation import constellation
from moon import moon

# the stored states of all the satellites at all the sample times
#   failed           True if the propagation could not be completed (an
#                    Orekit error, or a satellite below the lunar surface).
#                    This is an explicit flag: the old code used a 0 in the
#                    final orbital elements as a failure sentinel
#   reason           short text that says why the propagation failed
#   inertialPos      (T, S, 3) positions in the Moon inertial frame (m)
#   inertialVel      (T, S, 3) velocities in the Moon inertial frame (m/s)
#   bodyPos          (T, S, 3) positions in the Moon body frame (m)
PropagationResult = namedtuple(
    "PropagationResult",
    ["failed", "reason", "inertialPos", "inertialVel", "bodyPos"])


# the result given to the optimiser for a design whose simulation fails.
# Every objective gets the penalty, so the optimiser discards the design
def penalty_result():
    return [float(settings.PENALTY)] * 4


# converts an Orekit Vector3D into a tuple of three floats
def _xyz(vector):
    return (vector.getX(), vector.getY(), vector.getZ())


# propagates every satellite to every sample date and stores its state.
# Each propagator continues from the date it reached last, so propagating
# one satellite through all the dates costs the same as one long
# propagation. The propagation stops at the first failure
def propagateConstellation(satellites, dates, bodyFrame, minRadius):
    nDates = len(dates)
    nSats = len(satellites)
    inertialPos = np.full((nDates, nSats, 3), np.nan)
    inertialVel = np.full((nDates, nSats, 3), np.nan)
    bodyPos = np.full((nDates, nSats, 3), np.nan)

    for j, sat in enumerate(satellites):
        for k, date in enumerate(dates):
            try:
                state = sat.propagator.propagate(date)
                # position and velocity in the propagation frame, which is
                # the Moon inertial frame of the initial orbit
                pv = state.getPVCoordinates()
                position = _xyz(pv.getPosition())
                velocity = _xyz(pv.getVelocity())
                # position in the Moon body frame, which turns with the
                # Moon, as the surface points do
                bodyPosition = _xyz(
                    state.getPVCoordinates(bodyFrame).getPosition())
            except Exception as error:  # Orekit errors arrive as JavaError
                return PropagationResult(
                    True, "propagation failed: %s" % (error, ), inertialPos,
                    inertialVel, bodyPos)

            # a satellite below the mean equatorial radius has hit the Moon
            radius = np.linalg.norm(position)
            if not np.isfinite(radius) or radius < minRadius:
                return PropagationResult(
                    True, "satellite %d is below the lunar surface" % j,
                    inertialPos, inertialVel, bodyPos)

            inertialPos[k, j] = position
            inertialVel[k, j] = velocity
            bodyPos[k, j] = bodyPosition

    return PropagationResult(False, "", inertialPos, inertialVel, bodyPos)


# computes the 3 sigma GDoP and HDoP over all the surface points and all
# the sample times. bodyPos is (T, S, 3) in the Moon body frame.
# compute_dop() works on all the surface points at once (no Python loop
# over the points), and satellites below the elevation mask do not count
def dopStatistics(bodyPos, Moon, minElevation):
    nDates = bodyPos.shape[0]
    nPoints = Moon.stationPos.shape[0]
    GDoP = np.empty((nDates, nPoints))
    HDoP = np.empty((nDates, nPoints))

    for k in range(nDates):
        GDoP[k], HDoP[k], _ = dop.compute_dop(bodyPos[k], Moon.stationPos,
                                             Moon.stationEnu, minElevation)

    # a point that sees fewer than four satellites has a DOP of NaN. Each
    # NaN is replaced by the penalty (config.PENALTY) before the 3 sigma
    # value is taken, so the optimiser can identify and remove such designs
    threeSigGDoP = dop.dop_statistic(GDoP, settings.PENALTY)
    threeSigHDoP = dop.dop_statistic(HDoP, settings.PENALTY)
    return threeSigGDoP, threeSigHDoP


# computes the station-keeping delta v of each satellite (km/s).
# times (T,) are the sample times in seconds from the start, inertialPos
# and inertialVel are (T, S, 3), and periods (S,) is the initial orbital
# period of each satellite.
# The orbital elements are averaged over a window at the start and a window
# at the end of the run (mean elements), because the osculating elements at
# a single instant also contain the short-period oscillation within each
# orbit. Each window is one orbital period long, but not longer than
# config.DV_WINDOW_MAX_FRACTION of the run, so the two windows never
# overlap (see dv.window_length).
# The two window means belong to the window centres, which are only about
# (run - window) apart. The drift between them is therefore extended
# linearly to the first and the last sample time, so that the delta v of
# every design is measured over the whole run. Without this, a long period
# hid most of the drift (only 17 % of it was seen at a = 50,000 km), and
# the optimiser was pushed towards high orbits
def stationKeepingDv(times, inertialPos, inertialVel, periods, mu):
    times = np.asarray(times, dtype=float)
    nSats = inertialPos.shape[1]
    startA, startE = np.empty(nSats), np.empty(nSats)
    endA, endE = np.empty(nSats), np.empty(nSats)
    startNormal, endNormal = np.empty((nSats, 3)), np.empty((nSats, 3))

    for j in range(nSats):
        a, e, i, hUnit = dv.osculating_elements(inertialPos[:, j],
                                                inertialVel[:, j], mu)
        window = dv.window_length(times, periods[j],
                                  settings.DV_WINDOW_MAX_FRACTION)
        first, last = dv.averaging_windows(times, window)
        startMean = dv.mean_elements(a[first], e[first], i[first],
                                     hUnit[first])
        endMean = dv.mean_elements(a[last], e[last], i[last], hUnit[last])

        # mean elements at the first and at the last sample time
        c0, c1 = dv.window_centres(times, first, last)
        startA[j], startE[j], _, startNormal[j] = dv.extrapolate_elements(
            startMean, endMean, c0, c1, times[0])
        endA[j], endE[j], _, endNormal[j] = dv.extrapolate_elements(
            startMean, endMean, c0, c1, times[-1])

    return dv.calc_dv(startA, startE, startNormal, endA, endE, endNormal, mu)


# defines a function which handles the simulation of each constellation design
# config is the design vector: a (km), e, i (deg), aop (deg), s, p,
# f_fraction (see constellation.py)
def constellationAnalysis(config, stepSize, points):
    # starts Orekit in this process if that has not been done yet (the
    # worker processes of main.py do it in the pool initializer), and
    # attaches the current thread to the JVM
    orekit_setup.init_orekit()

    from org.orekit.time import AbsoluteDate, TimeScalesFactory

    # sets the initial date for propagation (config.INITIAL_DATE, UTC)
    year, month, day, hour, minute, second = settings.INITIAL_DATE
    initialDate = AbsoluteDate(int(year), int(month), int(day), int(hour),
                               int(minute), float(second),
                               TimeScalesFactory.getUTC())

    # creates the moon object. See moon.py
    Moon = moon()
    # defines the points on the Lunar surface at which the dilution of
    # precision is calculated
    Moon.defineGroundstations(int(points), float(settings.STATION_ALTITUDE))

    constellations = constellation(config, Moon, initialDate)

    # the lunar gravity field is read once per process and shared by every
    # satellite (see orekit_setup.py)
    gravityProvider = orekit_setup.moon_gravity_provider()

    # creates a propagator for each satellite, set to its initial orbit
    satellites = [
        satellite(orbit, Moon, settings.SATELLITE_MASS, gravityProvider)
        for orbit in constellations.initialOrbit
    ]

    # the sample times (seconds from the start) at which the DOP is
    # calculated and the states are stored; the integrator chooses its own
    # steps between them
    times = np.arange(0.0, float(settings.DURATION), float(stepSize))
    dates = [initialDate.shiftedBy(float(dt)) for dt in times]

    states = propagateConstellation(satellites, dates, Moon.bodyFrame,
                                    float(Moon.eqRadius))
    if states.failed:
        return penalty_result()

    # dilution of precision with the elevation mask applied. See dop.py
    threeSigGDoP, threeSigHDoP = dopStatistics(
        states.bodyPos, Moon, radians(settings.MIN_ELEVATION_DEG))

    # station-keeping delta v of each satellite. The averaging period is
    # the Keplerian period of the initial orbit of each satellite
    # The semi-major axis is read from the orbit of the state:
    # SpacecraftState.getA() was removed in Orekit 13, but
    # SpacecraftState.getOrbit().getA() works in Orekit 10 to 13
    initialA = np.array(
        [sat.initialState.getOrbit().getA() for sat in satellites],
        dtype=float)
    periods = 2.0 * np.pi * np.sqrt(initialA**3 / Moon.mu)
    dvs = stationKeepingDv(times, states.inertialPos, states.inertialVel,
                           periods, Moon.mu)
    # calc_dv() gives NaN for an orbit that is no longer a closed ellipse;
    # such a satellite gets the penalty
    dvs = np.where(np.isnan(dvs), float(settings.PENALTY), dvs)
    meanDv = float(np.mean(dvs))

    return [
        float(threeSigGDoP),
        float(threeSigHDoP), meanDv,
        int(constellations.t)
    ]
