"""Starts Orekit (the Java virtual machine) and loads the shared Orekit data.

Every process that runs a simulation must call init_orekit() once before it
uses any Orekit class. In main.py this happens in the initializer of each
worker process of the multiprocessing pool, so each worker starts one JVM
and keeps it for all the designs it simulates.

Importing this module does NOT start the JVM: all Orekit imports happen
inside the functions. This keeps modules such as dataPrep.py, which only
read results, free of Java.

Orekit 13 is used through the package orekit-jpype from PyPI (see
pyproject.toml). The package jdk4py brings the Java runtime (Java 25) for
it. orekit_jpype.initVM() imports jpype.imports, so that the other modules
can import the Java classes as Python modules ("from org.orekit.bodies
import ...") after init_orekit()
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
# "2048m"), given to the JVM as the option -Xmx..., so that many worker
# processes do not exhaust the memory
# Calling it again in the same process only attaches the current thread
def init_orekit(max_heap=None):
    global _initialised_pid

    if max_heap is None:
        max_heap = config.JVM_MAX_HEAP

    if _initialised_pid == os.getpid():
        # already done in this process: the calling thread still needs to
        # be attached to the JVM before it can use Orekit
        attach_thread()
        return

    check_data_files()
    _start_jvm(max_heap)

    from java.io import File
    from org.orekit.data import DataContext, DirectoryCrawler
    from orekit_jpype.pyhelpers import setup_orekit_curdir

    # setup_orekit_curdir() removes all existing data providers and adds
    # one for the Orekit data archive, so the lunar gravity folder must be
    # added AFTER it, or it would be removed again. from_pip_library=False
    # makes sure that it loads this archive and not the "orekitdata" pip
    # package
    setup_orekit_curdir(config.OREKIT_DATA, from_pip_library=False)
    manager = DataContext.getDefault().getDataProvidersManager()
    manager.addProvider(DirectoryCrawler(File(config.GRAVITY_DATA_DIR)))

    _initialised_pid = os.getpid()


# starts the JVM with orekit-jpype unless something else in this process
# has already started it (a JVM can only be started once per process).
# orekit_jpype.initVM() puts the Orekit and Hipparchus jars on the class
# path and imports jpype.imports, so that "from org.orekit... import ..."
# works afterwards
def _start_jvm(max_heap):
    import jpype
    import orekit_jpype

    if jpype.isJVMStarted():
        # the JVM options cannot change any more; initVM() then only adds
        # the Orekit converters of orekit-jpype
        orekit_jpype.initVM()
        return

    _use_bundled_java()
    # vmargs is a comma separated list of JVM options
    orekit_jpype.initVM(vmargs=",".join(jvm_options(max_heap)))


# JPype loads its native library from Java code that has no module name.
# Java 24 and later print a warning ("A restricted method in
# java.lang.System has been called") in each process that does this, unless
# the JVM is told that such code may use native access
NATIVE_ACCESS_OPTION = "--enable-native-access=ALL-UNNAMED"


# the options given to the JVM: native access for JPype, and the heap cap
# -Xmx<max_heap> unless max_heap is empty
def jvm_options(max_heap):
    options = [NATIVE_ACCESS_OPTION]
    if max_heap:
        options.append("-Xmx%s" % max_heap)
    return options


# makes JPype use the Java runtime of the package jdk4py (a dependency in
# pyproject.toml), by setting JAVA_HOME for this process (and the processes
# it starts). jdk4py wins over a JAVA_HOME that is already set: every
# worker and every computer then runs the same pinned Java version, and a
# JAVA_HOME that points to an old Java (JPype 1.7 needs Java 11 or later)
# cannot stop the simulation. Without jdk4py, JPype looks for a Java
# runtime with the JAVA_HOME that is already set, and then in the usual
# system folders. Note: orekit_jpype.initVM() always asks JPype for the
# default JVM path (for a log message), so JAVA_HOME must point to a Java
# runtime even if the JVM path were given directly
# Returns the Java home folder of jdk4py, or None if jdk4py is not used
def _use_bundled_java():
    try:
        import jdk4py
    except ImportError:
        return None
    home = str(jdk4py.JAVA_HOME)
    os.environ["JAVA_HOME"] = home
    return home


# attaches the calling thread to the JVM. Each Python thread must do this
# once before it uses Orekit. JPype also attaches a thread automatically
# (as a daemon thread) when it first calls Java, so this only attaches it
# in the same way earlier
def attach_thread():
    import jpype
    if not jpype.isJVMStarted():
        raise RuntimeError("the JVM is not running: call init_orekit() first")
    thread = jpype.JClass("java.lang.Thread")
    if not thread.isAttached():
        thread.attachAsDaemon()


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


# returns the absolute and relative integrator tolerances (a two row
# double[][]) for a position error dP (metres) on the given orbit, in
# the coordinates of orbitType. Each row is a Java double[] that can be
# given directly to the integrator
# NumericalPropagator.tolerances() is deprecated in Orekit 13, so the
# default ToleranceProvider gives the same values instead
def integrator_tolerances(dP, orbit, orbitType):
    from org.orekit.propagation import ToleranceProvider
    provider = ToleranceProvider.getDefaultToleranceProvider(float(dP))
    return provider.getTolerances(orbit, orbitType)


# builds the solar radiation pressure force model for a satellite with a
# cross-section area (m^2) and radiation pressure coefficient cr, with the
# Moon ellipsoid as the body that can eclipse the Sun
def make_srp(sun, moon, area, cr):
    from org.orekit.forces.radiation import (
        SolarRadiationPressure,
        IsotropicRadiationSingleCoefficient, )

    spacecraft = IsotropicRadiationSingleCoefficient(float(area), float(cr))
    return SolarRadiationPressure(sun, moon.oneAxisEllipsoid, spacecraft)
