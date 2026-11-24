"""Starts Orekit (the Java virtual machine) and loads the shared Orekit data.

Every process that runs a simulation must call init_orekit() once before it
uses any Orekit class. In main.py this happens in the initializer of each
worker process of the multiprocessing pool, so each worker starts one JVM
and keeps it for all the designs it simulates.

Importing this module does NOT start the JVM: all Orekit imports happen
inside the functions. This keeps modules such as dataPrep.py, which only
read results, free of Java.

The module also hides two differences between Orekit versions:
    - PositionAngle (Orekit 10 and 11) was renamed PositionAngleType in
      Orekit 12; use orekit_setup.PositionAngle for either one
    - SolarRadiationPressure takes the equatorial radius of the central body
      in Orekit 10 and 11, but the body ellipsoid in Orekit 12; use
      make_srp() for either one
"""
import os
import re

import config

# process id of the process in which init_orekit() has finished, so that a
# second call in the same process does nothing (None = not yet initialised)
_initialised_pid = None

# lunar gravity field providers already loaded in this process, keyed by
# (degree, order), so that the gravity file is read only once per process
_gravity_providers = {}


# forgets the per-process state of this module. Only the tests need this,
# to start each test from a clean (fake) Orekit
def reset():
    global _initialised_pid
    _initialised_pid = None
    _gravity_providers.clear()


# checks that the data files Orekit needs are present, and raises a
# FileNotFoundError with a clear message if they are not. This does not need
# the JVM, so main.py can call it before it starts the worker processes
def check_data_files():
    if not os.path.isfile(config.OREKIT_DATA):
        raise FileNotFoundError(
            "Orekit data archive not found: %s (see config.OREKIT_DATA)" %
            config.OREKIT_DATA)

    if not os.path.isdir(config.GRAVITY_DATA_DIR):
        raise FileNotFoundError(
            "lunar gravity field folder not found: %s "
            "(see config.GRAVITY_DATA_DIR)" % config.GRAVITY_DATA_DIR)

    pattern = re.compile(config.GRAVITY_FILE_PATTERN)
    if not any(pattern.match(name)
               for name in os.listdir(config.GRAVITY_DATA_DIR)):
        raise FileNotFoundError(
            "no lunar gravity field file matching %r in %s "
            "(see config.GRAVITY_FILE_PATTERN)" %
            (config.GRAVITY_FILE_PATTERN, config.GRAVITY_DATA_DIR))


# starts the JVM (once per process) and loads the Orekit data:
#   - the Orekit data archive (config.OREKIT_DATA) for time scales, Earth
#     orientation and planetary ephemerides
#   - the folder with the lunar gravity field (config.GRAVITY_DATA_DIR)
# The maximum Java heap of each process is capped by max_heap (for example
# "2048m"), so that many worker processes do not exhaust the memory
# Calling it again in the same process only attaches the current thread
def init_orekit(max_heap=None):
    global _initialised_pid

    if max_heap is None:
        max_heap = config.JVM_MAX_HEAP

    import orekit

    if _initialised_pid == os.getpid():
        # already done in this process: the calling thread still needs to
        # be attached to the JVM before it can use Orekit
        attach_thread()
        return orekit.getVMEnv()

    check_data_files()

    # starts the JVM unless something else in this process has already
    # started it (a JVM can only be started once per process)
    env = orekit.getVMEnv()
    if env is None:
        if max_heap:
            env = orekit.initVM(maxheap=max_heap)
        else:
            env = orekit.initVM()
    else:
        env.attachCurrentThread()

    from orekit.pyhelpers import setup_orekit_curdir
    from java.io import File
    from org.orekit.data import DataContext, DirectoryCrawler

    # setup_orekit_curdir() removes all existing data providers and adds
    # one for the Orekit data archive, so the lunar gravity folder must be
    # added AFTER it, or it would be removed again
    setup_orekit_curdir(config.OREKIT_DATA)
    manager = DataContext.getDefault().getDataProvidersManager()
    manager.addProvider(DirectoryCrawler(File(config.GRAVITY_DATA_DIR)))

    _initialised_pid = os.getpid()
    return env


# attaches the calling thread to the JVM. Each Python thread must do this
# once before it uses Orekit
def attach_thread():
    import orekit
    env = orekit.getVMEnv()
    if env is None:
        raise RuntimeError("the JVM is not running: call init_orekit() first")
    env.attachCurrentThread()


# returns the lunar gravity field (GRGM1200A, truncated to the given degree
# and order) as an Orekit NormalizedSphericalHarmonicsProvider
# Before this fix the default Orekit reader was used, which loaded the
# EIGEN-6S EARTH gravity field from orekit-data.zip and applied it around
# the Moon. Now all default readers are removed and only an ICGEM reader for
# the lunar file (config.GRAVITY_FILE_PATTERN) is registered
# The provider is loaded once per process and then reused by every
# satellite, so the file is not read again for each satellite
def moon_gravity_provider(degree=None, order=None):
    if degree is None:
        degree = config.GRAVITY_DEGREE
    if order is None:
        order = config.GRAVITY_ORDER
    key = (int(degree), int(order))

    if key in _gravity_providers:
        return _gravity_providers[key]

    # makes sure that the JVM runs and the data folders are registered
    init_orekit()

    from org.orekit.forces.gravity.potential import (
        GravityFieldFactory,
        ICGEMFormatReader, )

    # missingCoefficientsAllowed = False: Orekit raises an error if the file
    # does not hold every coefficient up to the requested degree and order,
    # instead of silently setting them to zero
    GravityFieldFactory.clearPotentialCoefficientsReaders()
    GravityFieldFactory.addPotentialCoefficientsReader(
        ICGEMFormatReader(config.GRAVITY_FILE_PATTERN, False))

    provider = GravityFieldFactory.getNormalizedProvider(key[0], key[1])
    _gravity_providers[key] = provider
    return provider


# converts a row of numbers (for example one row of the double[][] that
# NumericalPropagator.tolerances() returns) into a Java double[]
# In JCC Python the rows of a double[][] usually come back as generic Java
# objects that must be cast before they can be passed to a Java method that
# expects double[]. If JArray_double is not available the row is passed on
# unchanged
def double_array(values):
    import orekit
    jarray = getattr(orekit, "JArray_double", None)
    if jarray is None:
        return values
    return jarray.cast_(values)


# returns the Orekit class that names the type of anomaly of an orbit
# (MEAN, TRUE or ECCENTRIC): PositionAngle in Orekit 10 and 11,
# PositionAngleType in Orekit 12 and later
def position_angle():
    try:
        from org.orekit.orbits import PositionAngle
    except ImportError:
        from org.orekit.orbits import PositionAngleType as PositionAngle
    return PositionAngle


# lets other modules write "orekit_setup.PositionAngle.MEAN" without
# importing Orekit when this module is imported (PEP 562)
def __getattr__(name):
    if name == "PositionAngle":
        return position_angle()
    raise AttributeError("module %r has no attribute %r" % (__name__, name))


# builds the solar radiation pressure force model for a satellite with a
# cross-section area (m^2) and radiation pressure coefficient cr, with the
# Moon as the body that can eclipse the Sun
# Orekit 10 and 11 take the equatorial radius of the Moon; Orekit 12 and
# later take the Moon ellipsoid. The first form is tried first
def make_srp(sun, moon, area, cr):
    from org.orekit.forces.radiation import (
        SolarRadiationPressure,
        IsotropicRadiationSingleCoefficient, )

    spacecraft = IsotropicRadiationSingleCoefficient(float(area), float(cr))

    try:
        return SolarRadiationPressure(sun, float(moon.eqRadius), spacecraft)
    except Exception as error:  # JCC raises InvalidArgsError
        try:
            return SolarRadiationPressure(sun, moon.oneAxisEllipsoid,
                                          spacecraft)
        except Exception:
            # neither form works: report the error of the Orekit 10/11 form
            raise error
