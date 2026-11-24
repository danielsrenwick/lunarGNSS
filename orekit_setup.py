"""Starts Orekit (the Java virtual machine) and loads the shared Orekit data.

Every process that runs a simulation must call init_orekit() once before it
uses any Orekit class. In main.py this happens in the initializer of each
worker process of the multiprocessing pool, so each worker starts one JVM
and keeps it for all the designs it simulates.

Importing this module does NOT start the JVM: all Orekit imports happen
inside the functions. This keeps modules such as dataPrep.py, which only
read results, free of Java.

Two Python wrappers of Orekit are supported (config.OREKIT_BACKEND):
    - "jcc": the JCC package "orekit" from conda-forge (Orekit 10.3 in
      environment.yml). This is the original set-up of the project
    - "jpype": the package "orekit-jpype" from PyPI (Orekit 13), which uv
      can install. The package jdk4py (in pyproject.toml) brings a Java
      runtime for it
The default "auto" uses the JCC package if it can be imported, and
orekit-jpype if not. backend() tells which one is in use. Only this module
knows about the two wrappers: the other modules import the Java classes
("from org.orekit.bodies import ...") in the same way for both

The module also hides some differences between Orekit versions:
    - PositionAngle (Orekit 10 and 11) was renamed PositionAngleType in
      Orekit 12; use orekit_setup.PositionAngle for either one
    - SolarRadiationPressure takes the equatorial radius of the central body
      in Orekit 10 and 11, but the body ellipsoid in Orekit 12; use
      make_srp() for either one
    - NumericalPropagator.tolerances() is deprecated in Orekit 13, which
      has ToleranceProvider instead; use integrator_tolerances() for either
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

# the Orekit wrapper in use ("jcc" or "jpype"), chosen by backend() the
# first time it is needed (None = not yet chosen)
_backend = None

# the values that config.OREKIT_BACKEND can have
BACKENDS = ("auto", "jcc", "jpype")


# forgets the per-process state of this module. Only the tests need this,
# to start each test from a clean (fake) Orekit
def reset():
    global _initialised_pid, _backend
    _initialised_pid = None
    _backend = None
    _gravity_providers.clear()


# True if the JCC package "orekit" (conda-forge) can be imported. The
# package must have initVM() and getVMEnv(), so that an unrelated module
# called "orekit" is not taken for it (orekit-jpype has no module called
# "orekit": its module is "orekit_jpype")
def _jcc_available():
    try:
        import orekit
    except ImportError:
        return False
    return hasattr(orekit, "initVM") and hasattr(orekit, "getVMEnv")


# True if the PyPI package orekit-jpype can be imported. Importing it also
# imports JPype, but it does not start the JVM
def _jpype_available():
    try:
        import orekit_jpype  # noqa: F401
    except ImportError:
        return False
    return True


# chooses the Orekit wrapper from choice (the value of config.OREKIT_BACKEND)
# and returns "jcc" or "jpype". Raises ImportError with a clear message if
# the requested wrapper (or, for "auto", either wrapper) is not installed
def _select_backend(choice):
    choice = str(choice if choice is not None else "auto").strip().lower()
    if choice not in BACKENDS:
        raise ValueError(
            "config.OREKIT_BACKEND must be one of %s, not %r" %
            (", ".join(repr(b) for b in BACKENDS), choice))

    if choice in ("auto", "jcc"):
        if _jcc_available():
            return "jcc"
        if choice == "jcc":
            raise ImportError(
                "config.OREKIT_BACKEND is 'jcc', but the JCC package "
                "'orekit' cannot be imported. Create the conda environment "
                "from environment.yml, or set config.OREKIT_BACKEND to "
                "'jpype' or 'auto'")

    if _jpype_available():
        return "jpype"
    if choice == "jpype":
        raise ImportError(
            "config.OREKIT_BACKEND is 'jpype', but the package orekit-jpype "
            "cannot be imported. Install it with 'uv sync', or set "
            "config.OREKIT_BACKEND to 'jcc' or 'auto'")
    raise ImportError(
        "no Orekit Python wrapper found: install orekit-jpype with "
        "'uv sync' (pyproject.toml), or the JCC package 'orekit' with "
        "conda (environment.yml)")


# returns the Orekit wrapper in use in this process: "jcc" or "jpype"
# (see config.OREKIT_BACKEND). The choice is made once per process. It does
# not start the JVM, so main.py can log it before it starts the workers
def backend():
    global _backend
    if _backend is None:
        _backend = _select_backend(config.OREKIT_BACKEND)
    return _backend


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
# "2048m"), so that many worker processes do not exhaust the memory. JCC
# takes it as initVM(maxheap=...), orekit-jpype as the JVM option -Xmx...
# Calling it again in the same process only attaches the current thread
# Returns the JCC JVM env, or None with orekit-jpype (JPype has no env
# object)
def init_orekit(max_heap=None):
    global _initialised_pid

    if max_heap is None:
        max_heap = config.JVM_MAX_HEAP

    if _initialised_pid == os.getpid():
        # already done in this process: the calling thread still needs to
        # be attached to the JVM before it can use Orekit
        attach_thread()
        return _vm_env()

    check_data_files()

    if backend() == "jcc":
        env = _start_jcc(max_heap)
    else:
        env = _start_jpype(max_heap)

    from java.io import File
    from org.orekit.data import DataContext, DirectoryCrawler

    # setup_orekit_curdir() removes all existing data providers and adds
    # one for the Orekit data archive, so the lunar gravity folder must be
    # added AFTER it, or it would be removed again (the same is true for
    # the JCC and the orekit-jpype version of setup_orekit_curdir)
    _setup_orekit_curdir(config.OREKIT_DATA)
    manager = DataContext.getDefault().getDataProvidersManager()
    manager.addProvider(DirectoryCrawler(File(config.GRAVITY_DATA_DIR)))

    _initialised_pid = os.getpid()
    return env


# returns the JCC JVM env, or None with orekit-jpype
def _vm_env():
    if backend() == "jcc":
        import orekit
        return orekit.getVMEnv()
    return None


# starts the JVM with JCC unless something else in this process has
# already started it (a JVM can only be started once per process)
def _start_jcc(max_heap):
    import orekit
    env = orekit.getVMEnv()
    if env is None:
        if max_heap:
            env = orekit.initVM(maxheap=max_heap)
        else:
            env = orekit.initVM()
    else:
        env.attachCurrentThread()
    return env


# starts the JVM with orekit-jpype unless something else in this process
# has already started it. orekit_jpype.initVM() puts the Orekit and
# Hipparchus jars on the class path and imports jpype.imports, so that
# "from org.orekit... import ..." works afterwards, as with JCC
def _start_jpype(max_heap):
    import jpype
    import orekit_jpype

    if jpype.isJVMStarted():
        # the JVM options cannot change any more; initVM() then only adds
        # the Orekit converters of orekit-jpype
        orekit_jpype.initVM()
        return None

    _use_bundled_java()
    if max_heap:
        # vmargs is a comma separated list of JVM options
        orekit_jpype.initVM(vmargs="-Xmx%s" % max_heap)
    else:
        orekit_jpype.initVM()
    return None


# makes JPype use the Java runtime of the package jdk4py (a dependency in
# pyproject.toml where jdk4py 21+ exists), if it is installed, by setting
# JAVA_HOME for this process (and the processes it starts). jdk4py wins
# over a JAVA_HOME that is already set. Without jdk4py, JPype looks
# for a Java runtime with the JAVA_HOME that is already set, and then in
# the usual system folders. Note: orekit_jpype.initVM() always asks JPype
# for the default JVM path (for a log message), so JAVA_HOME must point to
# a Java runtime even if the JVM path were given directly
# A jdk4py runtime that does not have the Java module jdk.zipfs (for
# example jdk4py 17.0.3, the last version for Python 3.8) is not used:
# JPype needs jdk.zipfs and fails with "FileSystemNotFoundException: Unable
# to find filesystem for jar" at the first Java import. JPype then uses the
# JAVA_HOME of the user (or the system folders) instead
# Returns the Java home folder of jdk4py, or None if jdk4py is not used
def _use_bundled_java():
    try:
        import jdk4py
    except Exception:  # ImportError, or an error in an unsupported Python
        return None
    home = str(jdk4py.JAVA_HOME)
    if not _has_zipfs(home):
        return None
    os.environ["JAVA_HOME"] = home
    return home


# True if the Java runtime in the folder home has the module jdk.zipfs, as
# the MODULES line of its "release" file tells. If there is no release file
# (or it has no MODULES line), the runtime is used: only a runtime that is
# known to be incomplete is refused
def _has_zipfs(home):
    try:
        with open(os.path.join(home, "release")) as handle:
            text = handle.read()
    except (IOError, OSError):
        return True
    match = re.search(r'^MODULES\s*=\s*"?([^"\n]*)"?\s*$', text, re.M)
    if match is None:
        return True
    return "jdk.zipfs" in match.group(1).split()


# loads the Orekit data archive with the setup_orekit_curdir() helper of
# the wrapper in use. Both versions remove all the data providers first
# and then add one for the archive. from_pip_library=False makes sure that
# orekit-jpype loads this archive and not the "orekitdata" pip package
def _setup_orekit_curdir(path):
    if backend() == "jcc":
        from orekit.pyhelpers import setup_orekit_curdir
        setup_orekit_curdir(path)
    else:
        from orekit_jpype.pyhelpers import setup_orekit_curdir
        setup_orekit_curdir(path, from_pip_library=False)


# attaches the calling thread to the JVM. Each Python thread must do this
# once before it uses Orekit. JPype also attaches a thread automatically
# (as a daemon thread) when it first calls Java, so with orekit-jpype this
# only attaches it in the same way earlier
def attach_thread():
    if backend() == "jcc":
        import orekit
        env = orekit.getVMEnv()
        if env is None:
            raise RuntimeError(
                "the JVM is not running: call init_orekit() first")
        env.attachCurrentThread()
        return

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


# converts a row of numbers (for example one row of the double[][] that
# integrator_tolerances() returns) into a Java double[]
# In JCC Python the rows of a double[][] usually come back as generic Java
# objects that must be cast before they can be passed to a Java method that
# expects double[]. If JArray_double is not available the row is passed on
# unchanged
# In JPype the rows are already Java double[] arrays and are passed on
# unchanged; other sequences are copied into a new double[]
def double_array(values):
    if backend() == "jcc":
        import orekit
        jarray = getattr(orekit, "JArray_double", None)
        if jarray is None:
            return values
        return jarray.cast_(values)

    import jpype
    if isinstance(values, jpype.JArray):
        return values
    return jpype.JArray(jpype.JDouble)([float(v) for v in values])


# returns the absolute and relative integrator tolerances (a two row
# double[][]) for a position error dP (metres) on the given orbit, in
# the coordinates of orbitType
# Orekit 13 deprecates NumericalPropagator.tolerances() and gives the same
# values through ToleranceProvider.getDefaultToleranceProvider(dP). Orekit
# 10 to 12 have no ToleranceProvider, so the old method is used there
def integrator_tolerances(dP, orbit, orbitType):
    try:
        from org.orekit.propagation import ToleranceProvider
    except ImportError:
        from org.orekit.propagation.numerical import NumericalPropagator
        return NumericalPropagator.tolerances(float(dP), orbit, orbitType)
    provider = ToleranceProvider.getDefaultToleranceProvider(float(dP))
    return provider.getTolerances(orbit, orbitType)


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
    except Exception as error:  # InvalidArgsError (JCC), TypeError (JPype)
        try:
            return SolarRadiationPressure(sun, moon.oneAxisEllipsoid,
                                          spacecraft)
        except Exception:
            # neither form works: report the error of the Orekit 10/11 form
            raise error
