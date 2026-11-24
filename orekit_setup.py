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

from config import settings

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
    _interval_classes.clear()


# the paths of the data files that Orekit needs, from a Settings object
# (see config.py), as the keyword arguments of check_data_files() and
# init_orekit(): the Orekit data archive, the folder with the lunar gravity
# field and the name pattern of the gravity file in that folder
def data_paths(source_settings):
    return {
        "data_file": source_settings.orekit.data_file,
        "gravity_dir": source_settings.gravity.data_dir,
        "file_pattern": source_settings.gravity.file_pattern,
    }


# checks that the data files Orekit needs are present, and raises a
# FileNotFoundError with a clear message if they are not. This does not need
# the JVM, so main.py can call it before it starts the worker processes
# The paths are those of data_paths(); source is the settings file that the
# messages refer to. Each path that is None is read from the settings here,
# for old callers only. A source of None is read from the settings only
# when there is a message to give
def check_data_files(data_file=None, gravity_dir=None, file_pattern=None,
                     source=None):
    if data_file is None:
        data_file = settings.orekit.data_file
    if gravity_dir is None:
        gravity_dir = settings.gravity.data_dir
    if file_pattern is None:
        file_pattern = settings.gravity.file_pattern

    def where():
        return settings.source if source is None else source

    if not os.path.isfile(data_file):
        raise FileNotFoundError(
            "Orekit data archive not found: %s (see orekit.data_file in %s)" %
            (data_file, where()))

    if not os.path.isdir(gravity_dir):
        raise FileNotFoundError(
            "lunar gravity field folder not found: %s "
            "(see gravity.data_dir in %s)" % (gravity_dir, where()))

    pattern = re.compile(file_pattern)
    if not any(pattern.match(name) for name in os.listdir(gravity_dir)):
        raise FileNotFoundError(
            "no lunar gravity field file matching %r in %s "
            "(see gravity.file_pattern in %s)" %
            (file_pattern, gravity_dir, where()))


# starts the JVM (once per process) and loads the Orekit data:
#   - the Orekit data archive (settings.orekit.data_file) for time scales, Earth
#     orientation and planetary ephemerides
#   - the folder with the lunar gravity field (settings.gravity.data_dir)
# The maximum Java heap of each process is capped by max_heap (for example
# "2048m"), given to the JVM as the option -Xmx..., so that many worker
# processes do not exhaust the memory
# data_file, gravity_dir and file_pattern are the paths of data_paths()
# Calling it again in the same process only attaches the current thread
# Each argument that is None is read from the settings here. The worker
# processes of main.py call it without arguments, as the pool initializer,
# and get the settings file through the environment (see config.py)
def init_orekit(max_heap=None, data_file=None, gravity_dir=None,
                file_pattern=None):
    global _initialised_pid

    if _initialised_pid == os.getpid():
        # already done in this process: the calling thread still needs to
        # be attached to the JVM before it can use Orekit. The arguments
        # are not needed then, so the settings are not read
        attach_thread()
        return

    if max_heap is None:
        max_heap = settings.orekit.jvm_max_heap
    if data_file is None:
        data_file = settings.orekit.data_file
    if gravity_dir is None:
        gravity_dir = settings.gravity.data_dir

    check_data_files(data_file, gravity_dir, file_pattern)
    _start_jvm(max_heap)

    from java.io import File
    from org.orekit.data import DataContext, DirectoryCrawler
    from orekit_jpype.pyhelpers import setup_orekit_curdir

    # setup_orekit_curdir() removes all existing data providers and adds
    # one for the Orekit data archive, so the lunar gravity folder must be
    # added AFTER it, or it would be removed again. from_pip_library=False
    # makes sure that it loads this archive and not the "orekitdata" pip
    # package
    setup_orekit_curdir(data_file, from_pip_library=False)
    manager = DataContext.getDefault().getDataProvidersManager()
    manager.addProvider(DirectoryCrawler(File(gravity_dir)))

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
# the lunar file (file_pattern, gravity.file_pattern of the settings file)
# is registered
# The provider is loaded once per process and then reused by every
# satellite, so the file is not read again for each satellite
# Each argument that is None is read from the settings here, for old
# callers only
def moon_gravity_provider(degree=None, order=None, file_pattern=None):
    if degree is None:
        degree = settings.gravity.degree
    if order is None:
        order = settings.gravity.order
    if file_pattern is None:
        file_pattern = settings.gravity.file_pattern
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
        ICGEMFormatReader(file_pattern, False))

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


# solar radiation flux constant of Orekit (N/m^2 at the reference distance,
# times the square of that distance). It is the Orekit default; it is given
# here because the constructor that takes the eclipse detection settings
# also needs it
SOLAR_FLUX_PRESSURE = 4.56e-6  # N/m^2 at 1 AU
SOLAR_FLUX_DISTANCE = 149597870000.0  # m
SOLAR_FLUX_REFERENCE = SOLAR_FLUX_PRESSURE * SOLAR_FLUX_DISTANCE**2


# builds the solar radiation pressure force model for a satellite with a
# cross-section area (m^2) and radiation pressure coefficient cr. The Moon,
# a sphere of its equatorial radius, can eclipse the Sun, and the Sun is a
# disc of radius Constants.SUN_RADIUS, so the model also gives penumbra
# ConicallyShadowedLightFluxModel assumes that the occulting body (the Moon)
# is at the origin of the propagation frame. This is true here, because
# every orbit is in the Moon inertial frame (see constellation.py)
# The old model, SolarRadiationPressure with the Moon ellipsoid, was the most
# expensive force model. The spherical Moon gave the same objectives to
# 1e-7 and is faster. RadiationPressureModel also gives eclipse detectors to
# the integrator, so the steps stop at the shadow boundaries. Their check
# interval and accuracy are eclipse_max_check and eclipse_threshold of
# events (the events section of the settings file, see config.py; None
# reads that section here, for old callers only)
def make_srp(sun, moon, area, cr, events=None):
    from org.orekit.forces.radiation import (
        RadiationPressureModel,
        ConicallyShadowedLightFluxModel,
        IsotropicRadiationSingleCoefficient, )
    from org.orekit.propagation.events import EventDetectionSettings
    from org.orekit.utils import Constants

    if events is None:
        events = settings.events
    spacecraft = IsotropicRadiationSingleCoefficient(float(area), float(cr))
    detection = EventDetectionSettings(float(events.eclipse_max_check),
                                       float(events.eclipse_threshold),
                                       int(events.eclipse_max_iterations))
    flux = ConicallyShadowedLightFluxModel(float(SOLAR_FLUX_REFERENCE),
                                           float(Constants.SUN_RADIUS), sun,
                                           float(moon.eqRadius), detection)
    return RadiationPressureModel(flux, spacecraft)


# the classes made by _crash_interval_class(), one for each process (JPype
# can only make a class that implements a Java interface after the JVM has
# started)
_interval_classes = {}


# returns the shortest time (s) in which a satellite at distance r (m) from
# the centre of the Moon, with speed squared v2 (m^2/s^2), can reach the
# sphere of the given radius. With two-body motion the speed at that radius
# is at most sqrt(v2 + 2 mu (1/radius - 1/r)), so the satellite needs at
# least (r - radius) / that speed to get there. The result is never less
# than minimum (default: events.crash_min_check of the settings file)
def time_to_surface(r, v2, mu, radius, minimum=None):
    if minimum is None:
        minimum = settings.events.crash_min_check
    gain = 2.0 * mu * max(0.0, 1.0 / radius - 1.0 / r)
    speed = (v2 + gain)**0.5
    if speed <= 0.0:
        return float(minimum)
    return max(float(minimum), (r - radius) / speed)


# makes (once per process) the Python class that Orekit calls to get the
# time to the next check of the crash detector (an AdaptableInterval)
def _crash_interval_class():
    if os.getpid() in _interval_classes:
        return _interval_classes[os.getpid()]

    from jpype import JImplements, JOverride

    @JImplements("org.orekit.propagation.events.intervals.AdaptableInterval")
    class TimeToSurfaceInterval(object):
        def __init__(self, mu, radius, minimum):
            self.mu = float(mu)
            self.radius = float(radius)
            self.minimum = minimum

        @JOverride
        def currentInterval(self, state, isForward):
            pv = state.getPVCoordinates()
            return time_to_surface(pv.getPosition().getNorm(),
                                   pv.getVelocity().getNormSq(), self.mu,
                                   self.radius, self.minimum)

    _interval_classes[os.getpid()] = TimeToSurfaceInterval
    return TimeToSurfaceInterval


# builds an event detector that stops the propagation when the satellite
# goes below the mean equatorial radius of the Moon. This is the same limit
# that simulation.propagate_constellation() checks at each sample time. The
# sphere is in the Moon inertial frame, so the detector needs no rotation
# to the body frame. Without it, a satellite could pass below the surface
# between two sample times and come out again, and the conical shadow model
# (see make_srp) does not stop with an error as the old ellipsoid model did
# The time between two checks is time_to_surface() of the satellite, so no
# pass below the surface can occur between two checks (with two-body
# motion). Far from the Moon there are few checks. A fixed interval of 60 s
# made the propagation 26 % slower; this interval costs approximately 7 %
# events is the events section of the settings file (see config.py), with
# crash_min_check and crash_threshold; None reads that section here, for
# old callers only
def make_crash_detector(moon, events=None):
    if events is None:
        events = settings.events
    from org.orekit.bodies import OneAxisEllipsoid
    from org.orekit.propagation.events import AltitudeDetector
    from org.orekit.propagation.events.handlers import StopOnEvent

    sphere = OneAxisEllipsoid(float(moon.eqRadius), 0.0, moon.inertialFrame)
    interval = _crash_interval_class()(moon.mu, moon.eqRadius,
                                       events.crash_min_check)
    detector = AltitudeDetector(0.0, sphere).withMaxCheck(interval)
    detector = detector.withThreshold(float(events.crash_threshold))
    return detector.withHandler(StopOnEvent())
