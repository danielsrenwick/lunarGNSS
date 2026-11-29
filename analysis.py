# Simulates one constellation design and returns its performance:
#   [3 sigma GDoP, 3 sigma HDoP, mean station-keeping delta v (km/s per
#    year), number of satellites]
# The steps are:
#   1. build the Moon, the surface sample points and the constellation
#   2. propagate every satellite with Orekit, one day at a time for all the
#      satellites, and store, at each sample time, its position and velocity
#      in the Moon inertial frame and its position in the Moon body frame
#      (numpy arrays)
#   3. compute the DOP of every surface point at every sample time in numpy
#      (dop.py) and take the 3 sigma value of each
#   4. compute the station-keeping delta v of every satellite from its mean
#      orbital elements at the start and at the end of the run (dv.py)
# Step 1 is orekit_tracks.build_tracks(), step 2 is
# simulation.propagate_constellation() and steps 3 and 4 are
# simulation.measure(). simulation.py is pure numpy and is tested without
# Orekit; this module only connects the three steps.
# designEvaluation() gives the full record of the design (an
# evaluation.EvalResult, which main.analyses returns to the optimiser);
# constellationAnalysis() gives only the four values above, as before.
# dop and dv are imported here only so that tests can reach them as
# analysis.dop and analysis.dv
#
# The settings module is imported as "settings", because the design vector
# passed to constellationAnalysis() has always been called "config"
from math import radians

import numpy as np

from config import settings
import orekit_setup
import orekit_tracks
import simulation
import evaluation
import dop
import dv
from constellation import constellation
from moon import moon

# simulates one constellation design and returns its four values:
#   [3 sigma GDoP, 3 sigma HDoP, mean delta v (km/s per year), t] (t an
#   int), or the penalty four times if the propagation failed
# These are the legacy values of the record of designEvaluation() (see
# evaluation.legacy_values), the same bit for bit as before the record
# existed (tests/test_golden.py)
def constellationAnalysis(config, stepSize, points):
    return evaluation.legacy_values(
        designEvaluation(config, stepSize, points),
        settings.constraints.penalty)


# simulates one constellation design and returns its
# evaluation.EvalResult: OK or PARTIAL with the measurements, or
# PROPAGATION_FAILED with the reason. An exception (a Java exception
# outside the propagation loop, or a Python bug) is not caught here;
# main.analyses() records it
# config is the design vector: a (km), e, i (deg), aop (deg), s, p,
# f_fraction (see constellation.py)
# This function is the composition root of one simulation: it reads the
# settings once and passes the values to the functions below, which do not
# read the settings themselves. It has three steps:
#   1. orekit_tracks.build_tracks()           the Orekit objects
#   2. simulation.propagate_constellation()   the states at the sample times
#   3. simulation.measure()                   the objectives and the
#                                             raw measurements
# The functions are called through their modules, so a test can replace
# each step
def designEvaluation(config, stepSize, points):
    run = settings.simulation
    penalty = settings.constraints.penalty

    # starts Orekit in this process if that has not been done yet (the
    # worker processes of main.py do it in the pool initializer), and
    # attaches the current thread to the JVM
    orekit_setup.init_orekit(settings.orekit.jvm_max_heap,
                             **orekit_setup.data_paths(settings))

    from org.orekit.time import AbsoluteDate, TimeScalesFactory

    # sets the initial date for propagation (simulation.initial_date of the
    # settings file, a UTC datetime)
    start = run.initial_date
    initialDate = AbsoluteDate(start.year, start.month, start.day, start.hour,
                               start.minute,
                               start.second + start.microsecond / 1.0e6,
                               TimeScalesFactory.getUTC())

    # creates the moon object. See moon.py
    Moon = moon(settings.moon.flattening)
    # defines the points on the Lunar surface at which the dilution of
    # precision is calculated
    Moon.defineGroundstations(int(points), float(run.station_altitude))

    constellations = constellation(config, Moon, initialDate)

    # the lunar gravity field is read once per process and shared by every
    # satellite (see orekit_setup.py)
    gravityProvider = orekit_setup.moon_gravity_provider(
        settings.gravity.degree, settings.gravity.order,
        settings.gravity.file_pattern)

    # the sample times (seconds from the start) at which the DOP is
    # calculated and the states are stored; the integrator chooses its own
    # steps between them
    times = np.arange(0.0, float(run.duration), float(stepSize))

    # a propagator for each satellite, set to its initial orbit, and the
    # sample dates (see orekit_tracks.build_tracks)
    spacecraft = settings.satellite
    built = orekit_tracks.build_tracks(
        constellations.initialOrbit, Moon, initialDate, times,
        spacecraft.mass, gravityProvider, integrator=settings.integrator,
        srpArea=spacecraft.srp_area, srpCr=spacecraft.srp_cr,
        events=settings.events, srp=spacecraft.srp)

    states = simulation.propagate_constellation(
        built.tracks, len(built.dates), built.rotations, float(Moon.eqRadius),
        run.propagation_chunk_samples)
    if states.failed:
        return evaluation.propagation_failed(states, constellations.t)

    # the semi-major axis of each initial orbit, for the orbital period in
    # the fit of the delta v
    initialA = np.array([track.initial_sma for track in built.tracks],
                        dtype=float)
    measurements = simulation.measure(
        states, initialA, times, Moon, Moon.mu, constellations.t,
        min_elevation=radians(run.min_elevation_deg), penalty=penalty,
        harmonics=settings.delta_v.harmonics)
    return evaluation.measured(measurements, states)
