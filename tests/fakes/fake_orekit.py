"""A fake of Orekit 13 through the PyPI package orekit-jpype, for tests.

The fake puts plain Python modules into sys.modules under the names that
orekit-jpype and JPype give (orekit_jpype, orekit_jpype.pyhelpers, jpype,
jpype.imports, jdk4py, java.io, org.orekit.data, ...), so production code
that does "from org.orekit.bodies import OneAxisEllipsoid" gets a fake class
instead. No JVM is started and no Orekit installation is needed. The fake
does not model any physics beyond simple two-body Kepler motion.

Usage with pytest
-----------------
    from fakes.fake_orekit import install_fake_orekit

    def test_something(monkeypatch):
        world = install_fake_orekit(monkeypatch)
        ...
        assert world.calls_to("orekit_jpype.initVM")[0].kwargs == {
            "vmargs": "-Xmx2048m"}

install_fake_orekit(monkeypatch) installs the modules with
monkeypatch.setitem(sys.modules, ...), so pytest removes them again after the
test. It also calls orekit_setup.reset() (when orekit_setup is importable) so
that the per-process cache of orekit_setup starts empty, and it saves
JAVA_HOME and removes it (monkeypatch restores it after the test), because
orekit_setup sets it. Outside pytest use the context manager:

    with fake_orekit() as world:
        ...

install_fake_orekit(monkeypatch, jdk4py=False) installs no jdk4py: the
module is set to None in sys.modules, so "import jdk4py" raises ImportError
even if the real package is installed in the test interpreter.

The fake follows the Orekit 13 API:
    - org.orekit.orbits has PositionAngleType (no PositionAngle)
    - SolarRadiationPressure(sun, ellipsoid: OneAxisEllipsoid, spacecraft)
    - SpacecraftState has no getA(), getE(), getI(), getMu() or
      getKeplerianPeriod() (use getOrbit())
    - org.orekit.propagation has ToleranceProvider, whose getTolerances()
      gives a double[][] with Java double[] rows (fake JArray of JDouble);
      NumericalPropagator.tolerances() still exists but is deprecated
A constructor called with the wrong argument types raises TypeError, as
JPype does when no Java overload matches. Java exceptions are JException.

The world object (FakeOrekitWorld)
----------------------------------
install_fake_orekit() returns the world. It holds all state and records every
call, so tests can assert behaviour:

    world.calls                 list of Call(name, args, kwargs, result), in order
    world.calls_to(name)        the calls with that name, for example
                                "orekit_jpype.initVM",
                                "orekit_jpype.pyhelpers.setup_orekit_curdir",
                                "GravityFieldFactory.getNormalizedProvider",
                                "ToleranceProvider.getTolerances",
                                "NumericalPropagator.tolerances",
                                "NumericalPropagator.propagate",
                                "Thread.attachAsDaemon", "JArray.create"
                                Every constructor is recorded under the class
                                name, e.g. "DormandPrince853Integrator".
    world.instances(name)       the objects built by constructor `name`
    world.attach_count          number of Thread.attachAsDaemon() calls
    world.data_manager          the default DataProvidersManager; .providers
                                is the list of registered crawlers
    world.gravity_readers       the readers registered with GravityFieldFactory
    world.provider_loads        number of getNormalizedProvider() calls
    world.jvm_started           True after orekit_jpype.initVM() (jpype.isJVMStarted())
    world.jvm_options           the JVM options given when the JVM started
    world.jpype_attached        idents of the threads attached to the fake JVM;
                                orekit_jpype.initVM() attaches the calling thread
    world.java_home_at_start    JAVA_HOME when orekit_jpype.initVM() started the JVM
    world.jdk4py_home           the fake jdk4py.JAVA_HOME
    world.has_jdk4py            False if jdk4py is not installed

Hooks (attributes you may set to extend behaviour):

    world.propagate_hook        None, or f(propagator, date) -> SpacecraftState.
                                Default: two-body Kepler motion of the initial
                                orbit to the date. The hook reads the start
                                state with propagator.getInitialState(). A
                                state before the target date acts as a stop
                                by an event detector.
    world.frame_transform_hook  None, or f(pv, from_frame, to_frame, date) -> pv.
                                Default: every fake frame is identical (no rotation),
                                so positions are returned unchanged.
    world.propagate_error       None, or an exception instance that
                                NumericalPropagator.propagate() raises.

Objects
-------
    FakeFrame(name)                      getName(), getTransformTo(other, date)
    AbsoluteDate(y, mo, d, h, mi, s, scale) / AbsoluteDate(seconds=...)
                                         shiftedBy(dt), durationFrom(other), seconds
    KeplerianOrbit(a, e, i, pa, raan, anomaly, PositionAngleType.X, frame, date, mu)
                                         getA(), getE(), getI(), getPerigeeArgument(),
                                         getRightAscensionOfAscendingNode(),
                                         getMeanAnomaly(), getTrueAnomaly(), getKeplerianPeriod(),
                                         getPVCoordinates([frame]), shiftedBy(dt), getDate(), getFrame()
    SpacecraftState(orbit[, mass])       getOrbit(), getMass(), getDate(), getFrame(),
                                         getPVCoordinates([frame]), getPosition([frame])
    PVCoordinates(position, velocity)    getPosition(), getVelocity() (Vector3D)
    Vector3D(x, y, z)                    getX(), getY(), getZ(), getNorm(), toArray()
    NumericalPropagator(integrator)      integrator, orbit_type, initial_state, force_models,
                                         event_detectors, setOrbitType, setInitialState,
                                         getInitialState, addForceModel, getAllForceModels,
                                         addEventDetector, getEventDetectors,
                                         getEphemerisGenerator(), propagate(*dates).
                                         As in Orekit, the state reached by propagate()
                                         becomes the new initial state.
    getEphemerisGenerator().getGeneratedEphemeris()
                                         the trajectory of the last propagate() call:
                                         getMinDate(), getMaxDate(), propagate(date)
                                         (JException outside the range; recorded
                                         as "Ephemeris.propagate")
    Frame.getStaticTransformTo(other, date).getRotation().getMatrix()
                                         3x3 rotation from world.frame_transform_hook
                                         (identity by default)
    RadiationPressureModel(flux, spacecraft),
    ConicallyShadowedLightFluxModel([kRef,] occultedRadius, occultedBody, occultingRadius
                                    [, EventDetectionSettings(maxCheck, threshold, maxIter)]),
    FrameAlignedProvider(frame), NumericalPropagator.setAttitudeProvider(provider),
    AltitudeDetector(altitude, bodyShape).withMaxCheck(interval).withThreshold(t)
                                         .withHandler(StopOnEvent())
    jpype.JImplements(interface), jpype.JOverride: mark a Python class as a Java
                                         interface implementation
    ToleranceProvider.getDefaultToleranceProvider(dP).getTolerances(orbit, orbitType)
                                         returns [[dP]*6 + [0.001], [1e-9]*7]  (fake double[] rows)

Extending: add classes to the modules in FakeOrekitWorld._build_modules(),
or add attributes to world.modules["org.orekit.xxx"] after installing.
"""
import contextlib
import math
import sys
import types
from collections import namedtuple
from datetime import datetime

# the world that is currently installed (set by install_fake_orekit or
# fake_orekit). The fake classes find their world through this global
CURRENT_WORLD = None

Call = namedtuple("Call", ["name", "args", "kwargs", "result"])

# J2000 epoch used as the zero of the fake time scale
_J2000 = datetime(2000, 1, 1, 12, 0, 0)


def world():
    if CURRENT_WORLD is None:
        raise RuntimeError("no fake Orekit installed")
    return CURRENT_WORLD


def _record(name, args=(), kwargs=None, result=None, instance=None):
    return world().record(name, args, kwargs, result, instance)


# ---------------------------------------------------------------------------
# Java exceptions
# ---------------------------------------------------------------------------
class JException(Exception):
    """Stands in for jpype.JException: JPype raises Java exceptions as it."""


# ---------------------------------------------------------------------------
# orekit-jpype / JPype / jdk4py
# ---------------------------------------------------------------------------
def jpype_initVM(vmargs=None, additional_classpaths=None, jvmpath=None):
    """Stands in for orekit_jpype.initVM(); the same keyword arguments."""
    import os
    import threading
    w = world()
    kwargs = {}
    if vmargs is not None:
        kwargs["vmargs"] = vmargs
    if additional_classpaths is not None:
        kwargs["additional_classpaths"] = additional_classpaths
    if jvmpath is not None:
        kwargs["jvmpath"] = jvmpath
    _record("orekit_jpype.initVM", (), kwargs)
    if not w.jvm_started:
        # as the real one: options only count when the JVM starts, and the
        # thread that starts the JVM is attached to it
        w.jvm_started = True
        w.java_home_at_start = os.environ.get("JAVA_HOME")
        w.jvm_options = [a.strip() for a in (vmargs or "").split(",")
                         if a.strip()]
        w.jpype_attached.add(threading.current_thread().ident)


def jpype_isJVMStarted():
    return world().jvm_started


class FakeJavaThread(object):
    """Stands in for java.lang.Thread with the JPype customisations."""

    @staticmethod
    def isAttached():
        import threading
        w = world()
        return (w.jvm_started and
                threading.current_thread().ident in w.jpype_attached)

    @staticmethod
    def attachAsDaemon():
        import threading
        w = world()
        if not w.jvm_started:
            raise RuntimeError("JVM is not running")
        w.attach_count += 1
        w.jpype_attached.add(threading.current_thread().ident)
        _record("Thread.attachAsDaemon")


def jpype_JClass(name):
    if name == "java.lang.Thread":
        return FakeJavaThread
    raise TypeError("fake JPype has no class %r" % name)


class JDouble(float):
    """Stands in for jpype.JDouble (the Java type double)."""


class JArray(list):
    """Stands in for jpype.JArray.

    JArray(JDouble) returns the type double[]; calling that type with a
    sequence makes a Java array (here a list). isinstance(x, JArray) is True
    for every fake Java array, as in JPype.
    """
    component = None

    def __new__(cls, *args):
        if cls is JArray:
            # JArray(component) -> the array type
            component = args[0]
            return type("JArray_%s" % component.__name__, (JArray, ),
                        {"component": component})
        return list.__new__(cls)

    def __init__(self, values=()):
        list.__init__(self, (float(v) for v in values))
        _record("JArray.create", (values, ), None, self)


def jpype_setup_orekit_curdir(filename="orekit-data.zip",
                              from_pip_library=False):
    """Same steps as orekit_jpype.pyhelpers.setup_orekit_curdir() (13.1).

    With from_pip_library=False it calls setup_orekit_data(), which removes
    every data provider and then adds one for the file or folder.
    """
    import os
    _record("orekit_jpype.pyhelpers.setup_orekit_curdir", (filename, ),
            {"from_pip_library": from_pip_library})
    if from_pip_library:
        # the real one would load the "orekitdata" pip package instead
        world().loaded_pip_orekitdata = True
        return
    manager = DataContext.getDefault().getDataProvidersManager()
    manager.clearProviders()
    manager.clearLoadedDataNames()
    manager.resetFiltersToDefault()
    if not os.path.exists(filename):
        raise FileNotFoundError(filename)
    datafile = File(filename)
    if os.path.isdir(filename):
        manager.addProvider(DirectoryCrawler(datafile))
    else:
        manager.addProvider(ZipJarCrawler(datafile))


# ---------------------------------------------------------------------------
# Generic recorded Java object
# ---------------------------------------------------------------------------
class FakeJavaObject(object):
    """Base class: the constructor records its arguments in the world."""

    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs
        _record(type(self).__name__, args, kwargs, self, instance=self)


# ---------------------------------------------------------------------------
# java.io, java.util
# ---------------------------------------------------------------------------
class File(FakeJavaObject):
    def __init__(self, path):
        FakeJavaObject.__init__(self, path)
        self.path = str(path)

    def getAbsolutePath(self):
        return self.path

    def getPath(self):
        return self.path

    def exists(self):
        import os
        return os.path.exists(self.path)

    def isDirectory(self):
        import os
        return os.path.isdir(self.path)


class Arrays(object):
    @staticmethod
    def asList(values):
        return list(values)


# ---------------------------------------------------------------------------
# org.orekit.data
# ---------------------------------------------------------------------------
class DirectoryCrawler(FakeJavaObject):
    def __init__(self, root):
        FakeJavaObject.__init__(self, root)
        self.root = root


class ZipJarCrawler(FakeJavaObject):
    def __init__(self, archive):
        FakeJavaObject.__init__(self, archive)
        self.archive = archive


class FakeDataProvidersManager(object):
    def __init__(self):
        self.providers = []

    def addProvider(self, provider):
        _record("DataProvidersManager.addProvider", (provider, ))
        self.providers.append(provider)

    def clearProviders(self):
        _record("DataProvidersManager.clearProviders")
        del self.providers[:]

    def clearLoadedDataNames(self):
        _record("DataProvidersManager.clearLoadedDataNames")

    def resetFiltersToDefault(self):
        _record("DataProvidersManager.resetFiltersToDefault")

    def getProviders(self):
        return list(self.providers)


class FakeDataContext(object):
    def __init__(self, manager):
        self.manager = manager

    def getDataProvidersManager(self):
        return self.manager


class DataContext(object):
    @staticmethod
    def getDefault():
        return world().data_context


# ---------------------------------------------------------------------------
# org.orekit.forces.gravity.potential
# ---------------------------------------------------------------------------
class ICGEMFormatReader(FakeJavaObject):
    def __init__(self, supportedNames, missingCoefficientsAllowed, *rest):
        FakeJavaObject.__init__(self, supportedNames,
                                missingCoefficientsAllowed, *rest)
        self.supportedNames = supportedNames
        self.missingCoefficientsAllowed = missingCoefficientsAllowed

    def getSupportedNames(self):
        return self.supportedNames


class FakeNormalizedProvider(object):
    def __init__(self, degree, order, readers):
        self.degree = degree
        self.order = order
        # the readers registered when the provider was loaded
        self.readers = list(readers)

    def getMaxDegree(self):
        return self.degree

    def getMaxOrder(self):
        return self.order

    def getMu(self):
        return 4.9028001224453001e12

    def getAe(self):
        return 1738000.0


class GravityFieldFactory(object):
    ICGEM_FILENAME = "^(.*\\.gfc)|(g(\\d)+_eigen[-_](\\w)+_coef)$"

    @staticmethod
    def clearPotentialCoefficientsReaders():
        _record("GravityFieldFactory.clearPotentialCoefficientsReaders")
        del world().gravity_readers[:]

    @staticmethod
    def addPotentialCoefficientsReader(reader):
        _record("GravityFieldFactory.addPotentialCoefficientsReader",
                (reader, ))
        world().gravity_readers.append(reader)

    @staticmethod
    def getNormalizedProvider(degree, order):
        w = world()
        w.provider_loads += 1
        provider = FakeNormalizedProvider(degree, order, w.gravity_readers)
        _record("GravityFieldFactory.getNormalizedProvider", (degree, order),
                None, provider)
        return provider


# ---------------------------------------------------------------------------
# org.orekit.forces.gravity, org.orekit.forces.radiation
# ---------------------------------------------------------------------------
class HolmesFeatherstoneAttractionModel(FakeJavaObject):
    def __init__(self, centralBodyFrame, provider):
        FakeJavaObject.__init__(self, centralBodyFrame, provider)
        self.frame = centralBodyFrame
        self.provider = provider


class ThirdBodyAttraction(FakeJavaObject):
    def __init__(self, body):
        FakeJavaObject.__init__(self, body)
        self.body = body


class Relativity(FakeJavaObject):
    def __init__(self, gm):
        FakeJavaObject.__init__(self, gm)
        self.gm = gm


class IsotropicRadiationSingleCoefficient(FakeJavaObject):
    def __init__(self, crossSection, cr):
        FakeJavaObject.__init__(self, crossSection, cr)
        self.crossSection = crossSection
        self.cr = cr


class SolarRadiationPressure(FakeJavaObject):
    """Accepts only the Orekit 13 form (sun, OneAxisEllipsoid, spacecraft)."""

    def __init__(self, sun, body, spacecraft):
        if not isinstance(body, OneAxisEllipsoid):
            _record("SolarRadiationPressure.rejected", (sun, body, spacecraft))
            raise TypeError("No matching overloads found for "
                            "SolarRadiationPressure(%r, %r, %r)" %
                            (sun, body, spacecraft))
        FakeJavaObject.__init__(self, sun, body, spacecraft)
        self.sun = sun
        self.body = body
        self.spacecraft = spacecraft


class ConicallyShadowedLightFluxModel(FakeJavaObject):
    """Orekit 13: (occultedBodyRadius, occultedBody, occultingBodyRadius) or
    (kRef, occultedBodyRadius, occultedBody, occultingBodyRadius
    [, eventDetectionSettings])."""

    def __init__(self, *args):
        if len(args) == 3:
            kRef = None
            occultedBodyRadius, occultedBody, occultingBodyRadius = args
            settings = None
        elif len(args) in (4, 5):
            kRef, occultedBodyRadius, occultedBody, occultingBodyRadius = \
                args[:4]
            settings = args[4] if len(args) == 5 else None
            if settings is not None and not isinstance(
                    settings, EventDetectionSettings):
                raise TypeError("No matching overloads found for "
                                "ConicallyShadowedLightFluxModel")
        else:
            raise TypeError("No matching overloads found for "
                            "ConicallyShadowedLightFluxModel")
        numbers = [occultedBodyRadius, occultingBodyRadius]
        if kRef is not None:
            numbers.append(kRef)
        for value in numbers:
            if not isinstance(value, (int, float)):
                raise TypeError("No matching overloads found for "
                                "ConicallyShadowedLightFluxModel")
        FakeJavaObject.__init__(self, *args)
        self.kRef = None if kRef is None else float(kRef)
        self.occultedBodyRadius = float(occultedBodyRadius)
        self.occultedBody = occultedBody
        self.occultingBodyRadius = float(occultingBodyRadius)
        self.eventDetectionSettings = settings

    def getEventDetectionSettings(self):
        return self.eventDetectionSettings


class RadiationPressureModel(FakeJavaObject):
    def __init__(self, lightFluxModel, spacecraft):
        FakeJavaObject.__init__(self, lightFluxModel, spacecraft)
        self.lightFluxModel = lightFluxModel
        self.spacecraft = spacecraft


# ---------------------------------------------------------------------------
# org.orekit.propagation.events
# ---------------------------------------------------------------------------
class StopOnEvent(FakeJavaObject):
    pass


class EventDetectionSettings(FakeJavaObject):
    """Orekit 13: (maxCheck, threshold, maxIter)."""

    def __init__(self, maxCheck, threshold, maxIter):
        if not isinstance(maxIter, int):
            raise TypeError("No matching overloads found for "
                            "EventDetectionSettings")
        FakeJavaObject.__init__(self, maxCheck, threshold, maxIter)
        self.maxCheck = float(maxCheck)
        self.threshold = float(threshold)
        self.maxIter = maxIter

    def getThreshold(self):
        return self.threshold

    def getMaxIterationCount(self):
        return self.maxIter


class FrameAlignedProvider(FakeJavaObject):
    def __init__(self, frame):
        FakeJavaObject.__init__(self, frame)
        self.frame = frame


class AltitudeDetector(FakeJavaObject):
    """Orekit 13: (altitude, bodyShape), (maxCheck, altitude, bodyShape) or
    (maxCheck, threshold, altitude, bodyShape). The with...() methods give a
    copy, as in Orekit. The fake never triggers it; a propagate_hook can
    return a state before the target date to act as a stop."""

    def __init__(self, *args):
        FakeJavaObject.__init__(self, *args)
        if len(args) == 2:
            altitude, bodyShape = args
            maxCheck, threshold = 600.0, 1.0e-6
        elif len(args) == 3:
            maxCheck, altitude, bodyShape = args
            threshold = 1.0e-6
        elif len(args) == 4:
            maxCheck, threshold, altitude, bodyShape = args
        else:
            raise TypeError("No matching overloads found for AltitudeDetector")
        self.maxCheck = maxCheck
        self.threshold = float(threshold)
        self.altitude = float(altitude)
        self.bodyShape = bodyShape
        self.handler = None

    def _copy(self, **changes):
        copy = AltitudeDetector(self.altitude, self.bodyShape)
        copy.maxCheck, copy.threshold = self.maxCheck, self.threshold
        copy.handler = self.handler
        for key, value in changes.items():
            setattr(copy, key, value)
        return copy

    def withMaxCheck(self, maxCheck):
        return self._copy(maxCheck=maxCheck)

    def withThreshold(self, threshold):
        return self._copy(threshold=float(threshold))

    def withHandler(self, handler):
        return self._copy(handler=handler)


def jpype_JImplements(interface):
    """Fake jpype.JImplements: marks the class with the interface name."""
    def decorate(cls):
        cls._fake_java_interface = interface
        return cls
    return decorate


def jpype_JOverride(function):
    return function


# ---------------------------------------------------------------------------
# Geometry: Vector3D, PVCoordinates, frames
# ---------------------------------------------------------------------------
class Vector3D(object):
    def __init__(self, x, y, z):
        self.x, self.y, self.z = float(x), float(y), float(z)

    def getX(self):
        return self.x

    def getY(self):
        return self.y

    def getZ(self):
        return self.z

    def getNorm(self):
        return math.sqrt(self.x**2 + self.y**2 + self.z**2)

    def getNormSq(self):
        return self.x**2 + self.y**2 + self.z**2

    def toArray(self):
        return [self.x, self.y, self.z]

    def __repr__(self):
        return "Vector3D(%r, %r, %r)" % (self.x, self.y, self.z)


class PVCoordinates(object):
    def __init__(self, position, velocity=None):
        self.position = position
        self.velocity = velocity if velocity is not None else Vector3D(0, 0, 0)

    def getPosition(self):
        return self.position

    def getVelocity(self):
        return self.velocity


class FakeTransform(object):
    def __init__(self, source, target, date):
        self.source, self.target, self.date = source, target, date

    def transformPVCoordinates(self, pv):
        hook = world().frame_transform_hook
        if hook is None:
            return pv
        return hook(pv, self.source, self.target, self.date)

    def transformPosition(self, position):
        return self.transformPVCoordinates(PVCoordinates(position)).getPosition()


class FakeFrame(object):
    def __init__(self, name):
        self.name = name

    def getName(self):
        return self.name

    def getTransformTo(self, other, date):
        return FakeTransform(self, other, date)

    def getStaticTransformTo(self, other, date):
        _record("Frame.getStaticTransformTo", (self, other, date))
        return FakeStaticTransform(self, other, date)

    def __repr__(self):
        return "FakeFrame(%r)" % self.name


class FakeRotation(object):
    def __init__(self, matrix):
        self.matrix = matrix

    def getMatrix(self):
        return [list(row) for row in self.matrix]


class FakeStaticTransform(object):
    """The rotation part of a frame transform. The matrix is found by
    sending the three unit vectors through world.frame_transform_hook, so a
    hook that rotates positions gives the same rotation here."""

    def __init__(self, source, target, date):
        self.source, self.target, self.date = source, target, date

    def getRotation(self):
        columns = []
        for unit in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)):
            pv = _transform_pv(PVCoordinates(Vector3D(*unit)), self.source,
                               self.target, self.date)
            p = pv.getPosition()
            columns.append((p.x, p.y, p.z))
        return FakeRotation([[columns[j][i] for j in range(3)]
                             for i in range(3)])


def _transform_pv(pv, source, target, date):
    if target is None or target is source:
        return pv
    return FakeTransform(source, target, date).transformPVCoordinates(pv)


class FramesFactory(object):
    @staticmethod
    def getGCRF():
        return world().frame("GCRF")

    @staticmethod
    def getEME2000():
        return world().frame("EME2000")

    @staticmethod
    def getICRF():
        return world().frame("ICRF")


# ---------------------------------------------------------------------------
# org.orekit.time
# ---------------------------------------------------------------------------
class FakeTimeScale(object):
    def __init__(self, name):
        self.name = name

    def getName(self):
        return self.name


class TimeScalesFactory(object):
    @staticmethod
    def getUTC():
        return FakeTimeScale("UTC")

    @staticmethod
    def getTT():
        return FakeTimeScale("TT")


class AbsoluteDate(object):
    """Seconds since J2000 (time scale differences are ignored)."""

    def __init__(self, *args, **kwargs):
        if "seconds" in kwargs:
            self.seconds = float(kwargs["seconds"])
            return
        year, month, day, hour, minute, second = args[:6]
        whole = int(math.floor(second))
        moment = datetime(int(year), int(month), int(day), int(hour),
                          int(minute), whole)
        self.seconds = ((moment - _J2000).total_seconds() +
                        (float(second) - whole))

    def shiftedBy(self, dt):
        return AbsoluteDate(seconds=self.seconds + float(dt))

    def durationFrom(self, other):
        return self.seconds - other.seconds

    def __eq__(self, other):
        return isinstance(other, AbsoluteDate) and self.seconds == other.seconds

    def __ne__(self, other):
        return not self.__eq__(other)

    def __hash__(self):
        return hash(self.seconds)

    def __repr__(self):
        return "AbsoluteDate(seconds=%r)" % self.seconds


# ---------------------------------------------------------------------------
# org.orekit.orbits
# ---------------------------------------------------------------------------
class FakeEnumValue(object):
    def __init__(self, enum, name):
        self.enum, self.name = enum, name

    def toString(self):
        return self.name

    def __repr__(self):
        return "%s.%s" % (self.enum, self.name)


def _make_enum(name, values):
    cls = type(name, (object, ), {})
    for value in values:
        setattr(cls, value, FakeEnumValue(name, value))
    return cls


PositionAngleType = _make_enum("PositionAngleType",
                               ["MEAN", "TRUE", "ECCENTRIC"])
OrbitType = _make_enum("OrbitType",
                       ["CARTESIAN", "CIRCULAR", "EQUINOCTIAL", "KEPLERIAN"])


def _solve_kepler(mean_anomaly, e):
    E = mean_anomaly if e < 0.8 else math.pi
    for _ in range(100):
        delta = (E - e * math.sin(E) - mean_anomaly) / (1.0 - e * math.cos(E))
        E -= delta
        if abs(delta) < 1e-14:
            break
    return E


class KeplerianOrbit(FakeJavaObject):
    """Two-body Keplerian orbit. The anomaly is stored as a mean anomaly."""

    def __init__(self, a, e, i, pa, raan, anomaly, angleType, frame, date,
                 mu):
        FakeJavaObject.__init__(self, a, e, i, pa, raan, anomaly, angleType,
                                frame, date, mu)
        self.a, self.e, self.i = float(a), float(e), float(i)
        self.pa, self.raan = float(pa), float(raan)
        self.angleType = angleType
        self.frame, self.date, self.mu = frame, date, float(mu)
        name = getattr(angleType, "name", str(angleType))
        anomaly = float(anomaly)
        if name == "MEAN":
            self.meanAnomaly = anomaly
        elif name == "ECCENTRIC":
            self.meanAnomaly = anomaly - self.e * math.sin(anomaly)
        elif name == "TRUE":
            E = 2.0 * math.atan2(
                math.sqrt(1.0 - self.e) * math.sin(anomaly / 2.0),
                math.sqrt(1.0 + self.e) * math.cos(anomaly / 2.0))
            self.meanAnomaly = E - self.e * math.sin(E)
        else:
            raise TypeError("No matching overloads found for "
                            "KeplerianOrbit (anomaly type %r)" % (angleType, ))

    def getA(self):
        return self.a

    def getE(self):
        return self.e

    def getI(self):
        return self.i

    def getPerigeeArgument(self):
        return self.pa

    def getRightAscensionOfAscendingNode(self):
        return self.raan

    def getMeanAnomaly(self):
        return self.meanAnomaly

    def getEccentricAnomaly(self):
        return _solve_kepler(self.meanAnomaly, self.e)

    def getTrueAnomaly(self):
        E = self.getEccentricAnomaly()
        return 2.0 * math.atan2(
            math.sqrt(1.0 + self.e) * math.sin(E / 2.0),
            math.sqrt(1.0 - self.e) * math.cos(E / 2.0))

    def getKeplerianPeriod(self):
        return 2.0 * math.pi * math.sqrt(self.a**3 / self.mu)

    def getKeplerianMeanMotion(self):
        return math.sqrt(self.mu / self.a**3)

    def getDate(self):
        return self.date

    def getFrame(self):
        return self.frame

    def getMu(self):
        return self.mu

    def shiftedBy(self, dt):
        orbit = KeplerianOrbit.__new__(KeplerianOrbit)
        orbit.__dict__.update(self.__dict__)
        orbit.meanAnomaly = self.meanAnomaly + self.getKeplerianMeanMotion() * dt
        orbit.date = self.date.shiftedBy(dt) if self.date is not None else None
        return orbit

    def getPVCoordinates(self, frame=None, *rest):
        # frame may be given as getPVCoordinates(date, frame) as well
        if rest:
            frame = rest[0]
        nu = self.getTrueAnomaly()
        e = self.e
        p = self.a * (1.0 - e * e)
        r = p / (1.0 + e * math.cos(nu))
        rp = (r * math.cos(nu), r * math.sin(nu), 0.0)
        k = math.sqrt(self.mu / p)
        vp = (-k * math.sin(nu), k * (e + math.cos(nu)), 0.0)

        cO, sO = math.cos(self.raan), math.sin(self.raan)
        ci, si = math.cos(self.i), math.sin(self.i)
        cw, sw = math.cos(self.pa), math.sin(self.pa)
        # perifocal -> inertial rotation matrix R3(-raan) R1(-i) R3(-aop)
        m = ((cO * cw - sO * sw * ci, -cO * sw - sO * cw * ci, 0.0),
             (sO * cw + cO * sw * ci, -sO * sw + cO * cw * ci, 0.0),
             (sw * si, cw * si, 0.0))

        def rotate(v):
            return Vector3D(m[0][0] * v[0] + m[0][1] * v[1],
                            m[1][0] * v[0] + m[1][1] * v[1],
                            m[2][0] * v[0] + m[2][1] * v[1])

        pv = PVCoordinates(rotate(rp), rotate(vp))
        return _transform_pv(pv, self.frame, frame, self.date)


# ---------------------------------------------------------------------------
# org.orekit.propagation, org.orekit.propagation.numerical, hipparchus
# ---------------------------------------------------------------------------
class SpacecraftState(FakeJavaObject):
    """SpacecraftState of Orekit 13: no orbital element getters."""

    def __init__(self, orbit, mass=1000.0):
        FakeJavaObject.__init__(self, orbit, mass)
        self.orbit = orbit
        self.mass = mass

    def getOrbit(self):
        return self.orbit

    def getMass(self):
        return self.mass

    def getDate(self):
        return self.orbit.getDate()

    def getFrame(self):
        return self.orbit.getFrame()

    def getPVCoordinates(self, frame=None):
        return self.orbit.getPVCoordinates(frame)

    def getPosition(self, frame=None):
        return self.getPVCoordinates(frame).getPosition()


def _fake_tolerances(dP):
    """The tolerances as a double[][]: each row is a fake Java double[]."""
    row = JArray(JDouble)
    return [row([float(dP)] * 6 + [0.001]), row([1.0e-9] * 7)]


class FakeToleranceProvider(object):
    def __init__(self, dP):
        self.dP = float(dP)

    def getTolerances(self, orbit, orbitType, *rest):
        # the same values as the fake NumericalPropagator.tolerances()
        result = _fake_tolerances(self.dP)
        _record("ToleranceProvider.getTolerances",
                (self.dP, orbit, orbitType) + rest, None, result)
        return result


class ToleranceProvider(object):
    """org.orekit.propagation.ToleranceProvider (Orekit 13)."""

    @staticmethod
    def getDefaultToleranceProvider(dP):
        return FakeToleranceProvider(dP)


class NumericalPropagator(FakeJavaObject):
    def __init__(self, integrator):
        FakeJavaObject.__init__(self, integrator)
        self.integrator = integrator
        self.orbit_type = None
        self.initial_state = None
        self.force_models = []
        self.event_detectors = []
        self.ephemeris_generators = []
        self.attitude_provider = None

    @staticmethod
    def tolerances(dP, orbit, orbitType):
        # deprecated in Orekit 13: production code must not call it
        result = _fake_tolerances(dP)
        _record("NumericalPropagator.tolerances", (dP, orbit, orbitType),
                None, result)
        return result

    def setOrbitType(self, orbitType):
        self.orbit_type = orbitType

    def getOrbitType(self):
        return self.orbit_type

    def setInitialState(self, state):
        self.initial_state = state

    def getInitialState(self):
        return self.initial_state

    def addForceModel(self, model):
        self.force_models.append(model)

    def getAllForceModels(self):
        return list(self.force_models)

    def setAttitudeProvider(self, provider):
        self.attitude_provider = provider

    def getAttitudeProvider(self):
        return self.attitude_provider

    def addEventDetector(self, detector):
        self.event_detectors.append(detector)

    def getEventDetectors(self):
        return list(self.event_detectors)

    def getEphemerisGenerator(self):
        generator = FakeEphemerisGenerator(self)
        self.ephemeris_generators.append(generator)
        return generator

    def _state_at(self, date):
        w = world()
        if w.propagate_hook is not None:
            return w.propagate_hook(self, date)
        state = self.initial_state
        dt = date.durationFrom(state.getDate())
        return SpacecraftState(state.getOrbit().shiftedBy(dt), state.getMass())

    def propagate(self, *dates):
        # as in Orekit: the propagation starts from the initial state, and
        # the state reached becomes the new initial state, so the next call
        # continues from it. Each ephemeris generator gets the trajectory of
        # this call only
        w = world()
        _record("NumericalPropagator.propagate", dates)
        if w.propagate_error is not None:
            raise w.propagate_error
        start = self.initial_state
        final = self._state_at(dates[-1])
        for generator in self.ephemeris_generators:
            generator.ephemeris = FakeEphemeris(self, start, final)
        self.initial_state = final
        return final


class FakeEphemerisGenerator(object):
    def __init__(self, propagator):
        self.propagator = propagator
        self.ephemeris = None

    def getGeneratedEphemeris(self):
        if self.ephemeris is None:
            raise JException("no ephemeris generated yet")
        return self.ephemeris


class FakeEphemeris(object):
    """The trajectory of one fake propagation, from the state `start` to the
    state `final`. propagate(date) gives the state that the propagator
    would give at that date from `start` (the same hook or Kepler motion)."""

    def __init__(self, propagator, start, final):
        self.propagator = propagator
        self.start = start
        self.final = final

    def getMinDate(self):
        return self.start.getDate()

    def getMaxDate(self):
        return self.final.getDate()

    def propagate(self, date):
        _record("Ephemeris.propagate", (date, ))
        if (date.durationFrom(self.getMinDate()) < -1e-9
                or date.durationFrom(self.getMaxDate()) > 1e-9):
            raise JException("date %r is out of the ephemeris range" % date)
        saved = self.propagator.initial_state
        self.propagator.initial_state = self.start
        try:
            return self.propagator._state_at(date)
        finally:
            self.propagator.initial_state = saved


class DormandPrince853Integrator(FakeJavaObject):
    def __init__(self, minStep, maxStep, absTol, relTol):
        FakeJavaObject.__init__(self, minStep, maxStep, absTol, relTol)
        self.minStep, self.maxStep = minStep, maxStep
        self.absTol, self.relTol = absTol, relTol


class ClassicalRungeKuttaIntegrator(FakeJavaObject):
    def __init__(self, step):
        FakeJavaObject.__init__(self, step)
        self.step = step


# ---------------------------------------------------------------------------
# org.orekit.bodies, org.orekit.utils
# ---------------------------------------------------------------------------
class Constants(object):
    MOON_EQUATORIAL_RADIUS = 1737400.0
    WGS84_EARTH_EQUATORIAL_RADIUS = 6378137.0
    WGS84_EARTH_FLATTENING = 1.0 / 298.257223563
    JPL_SSD_MOON_GM = 4.902800066e12
    SUN_RADIUS = 6.957e8


class FakeCelestialBody(object):
    def __init__(self, name, gm):
        self.name = name
        self.gm = gm
        self.inertialFrame = FakeFrame(name + "/inertial")
        self.bodyFrame = FakeFrame(name + "/body")

    def getName(self):
        return self.name

    def getGM(self):
        return self.gm

    def getInertiallyOrientedFrame(self):
        return self.inertialFrame

    def getBodyOrientedFrame(self):
        return self.bodyFrame

    def getPVCoordinates(self, date, frame):
        return PVCoordinates(Vector3D(0, 0, 0))

    def __repr__(self):
        return "FakeCelestialBody(%r)" % self.name


class CelestialBodyFactory(object):
    @staticmethod
    def getMoon():
        return world().body("Moon", 4.9028001224453001e12)

    @staticmethod
    def getEarth():
        return world().body("Earth", 3.986004418e14)

    @staticmethod
    def getSun():
        return world().body("Sun", 1.32712440041e20)


class GeodeticPoint(object):
    def __init__(self, latitude, longitude, altitude):
        self.latitude = float(latitude)
        self.longitude = float(longitude)
        self.altitude = float(altitude)

    def getLatitude(self):
        return self.latitude

    def getLongitude(self):
        return self.longitude

    def getAltitude(self):
        return self.altitude


class OneAxisEllipsoid(FakeJavaObject):
    def __init__(self, ae, f, bodyFrame):
        FakeJavaObject.__init__(self, ae, f, bodyFrame)
        self.ae, self.f, self.bodyFrame = float(ae), float(f), bodyFrame

    def getEquatorialRadius(self):
        return self.ae

    def getFlattening(self):
        return self.f

    def getBodyFrame(self):
        return self.bodyFrame

    def transform(self, point):
        # same formula as Orekit OneAxisEllipsoid.transform(GeodeticPoint)
        e2 = self.f * (2.0 - self.f)
        g2 = (1.0 - self.f)**2
        sp, cp = math.sin(point.latitude), math.cos(point.latitude)
        n = self.ae / math.sqrt(1.0 - e2 * sp * sp)
        r = (n + point.altitude) * cp
        return Vector3D(r * math.cos(point.longitude),
                        r * math.sin(point.longitude),
                        (g2 * n + point.altitude) * sp)


# ---------------------------------------------------------------------------
# The world and installation
# ---------------------------------------------------------------------------
class FakeOrekitWorld(object):
    def __init__(self, jdk4py=True):
        self.has_jdk4py = bool(jdk4py)
        # fake JPype state
        self.jvm_started = False
        self.jvm_options = []
        self.jpype_attached = set()
        self.java_home_at_start = None
        self.jdk4py_home = "/fake/jdk4py/java-runtime"
        self.loaded_pip_orekitdata = False
        self.calls = []
        self._instances = {}
        self.attach_count = 0
        self.data_manager = FakeDataProvidersManager()
        self.data_context = FakeDataContext(self.data_manager)
        self.gravity_readers = []
        self.provider_loads = 0
        self.propagate_hook = None
        self.frame_transform_hook = None
        self.propagate_error = None
        self._frames = {}
        self._bodies = {}
        self.modules = self._build_modules()
    # -- recording --------------------------------------------------------
    def record(self, name, args=(), kwargs=None, result=None, instance=None):
        call = Call(name, tuple(args), dict(kwargs or {}), result)
        self.calls.append(call)
        if instance is not None:
            self._instances.setdefault(name, []).append(instance)
        return call

    def calls_to(self, name):
        return [call for call in self.calls if call.name == name]

    def instances(self, name):
        return list(self._instances.get(name, []))

    def call_names(self):
        return [call.name for call in self.calls]

    # -- shared singletons --------------------------------------------------
    def frame(self, name):
        if name not in self._frames:
            self._frames[name] = FakeFrame(name)
        return self._frames[name]

    def body(self, name, gm):
        if name not in self._bodies:
            self._bodies[name] = FakeCelestialBody(name, gm)
        return self._bodies[name]

    # -- modules ------------------------------------------------------------
    def _build_modules(self):
        def module(name, **attrs):
            mod = types.ModuleType(name)
            mod.__path__ = []  # lets "import a.b" treat it as a package
            for key, value in attrs.items():
                setattr(mod, key, value)
            return mod

        mods = {
            "jpype": module("jpype", isJVMStarted=jpype_isJVMStarted,
                            JClass=jpype_JClass, JArray=JArray,
                            JDouble=JDouble, JException=JException,
                            JImplements=jpype_JImplements,
                            JOverride=jpype_JOverride),
            "jpype.imports": module("jpype.imports"),
            "orekit_jpype": module("orekit_jpype", initVM=jpype_initVM,
                                   JArray=JArray, JDouble=JDouble),
            "orekit_jpype.pyhelpers": module(
                "orekit_jpype.pyhelpers",
                setup_orekit_curdir=jpype_setup_orekit_curdir),
        }
        if self.has_jdk4py:
            mods["jdk4py"] = module("jdk4py", JAVA_HOME=self.jdk4py_home)

        mods.update({
            "java": module("java"),
            "java.io": module("java.io", File=File),
            "java.util": module("java.util", Arrays=Arrays),
            "org": module("org"),
            "org.orekit": module("org.orekit"),
            "org.orekit.data": module("org.orekit.data",
                                      DataContext=DataContext,
                                      DirectoryCrawler=DirectoryCrawler,
                                      ZipJarCrawler=ZipJarCrawler),
            "org.orekit.forces": module("org.orekit.forces"),
            "org.orekit.forces.gravity": module(
                "org.orekit.forces.gravity",
                HolmesFeatherstoneAttractionModel=(
                    HolmesFeatherstoneAttractionModel),
                ThirdBodyAttraction=ThirdBodyAttraction,
                Relativity=Relativity),
            "org.orekit.forces.gravity.potential": module(
                "org.orekit.forces.gravity.potential",
                GravityFieldFactory=GravityFieldFactory,
                ICGEMFormatReader=ICGEMFormatReader),
            "org.orekit.forces.radiation": module(
                "org.orekit.forces.radiation",
                SolarRadiationPressure=SolarRadiationPressure,
                RadiationPressureModel=RadiationPressureModel,
                ConicallyShadowedLightFluxModel=(
                    ConicallyShadowedLightFluxModel),
                IsotropicRadiationSingleCoefficient=(
                    IsotropicRadiationSingleCoefficient)),
            "org.orekit.propagation": module(
                "org.orekit.propagation", SpacecraftState=SpacecraftState,
                ToleranceProvider=ToleranceProvider),
            "org.orekit.propagation.events": module(
                "org.orekit.propagation.events",
                AltitudeDetector=AltitudeDetector,
                EventDetectionSettings=EventDetectionSettings),
            "org.orekit.attitudes": module(
                "org.orekit.attitudes",
                FrameAlignedProvider=FrameAlignedProvider),
            "org.orekit.propagation.events.handlers": module(
                "org.orekit.propagation.events.handlers",
                StopOnEvent=StopOnEvent),
            "org.orekit.propagation.numerical": module(
                "org.orekit.propagation.numerical",
                NumericalPropagator=NumericalPropagator),
            "org.orekit.bodies": module(
                "org.orekit.bodies",
                CelestialBodyFactory=CelestialBodyFactory,
                OneAxisEllipsoid=OneAxisEllipsoid,
                GeodeticPoint=GeodeticPoint),
            "org.orekit.utils": module("org.orekit.utils",
                                       Constants=Constants,
                                       PVCoordinates=PVCoordinates),
            "org.orekit.orbits": module("org.orekit.orbits",
                                        KeplerianOrbit=KeplerianOrbit,
                                        OrbitType=OrbitType,
                                        PositionAngleType=PositionAngleType),
            "org.orekit.time": module("org.orekit.time",
                                      AbsoluteDate=AbsoluteDate,
                                      TimeScalesFactory=TimeScalesFactory),
            "org.orekit.frames": module("org.orekit.frames",
                                        FramesFactory=FramesFactory,
                                        Frame=FakeFrame,
                                        Transform=FakeTransform),
            "org.hipparchus": module("org.hipparchus"),
            "org.hipparchus.ode": module("org.hipparchus.ode"),
            "org.hipparchus.ode.nonstiff": module(
                "org.hipparchus.ode.nonstiff",
                DormandPrince853Integrator=DormandPrince853Integrator,
                ClassicalRungeKuttaIntegrator=ClassicalRungeKuttaIntegrator),
            "org.hipparchus.geometry": module("org.hipparchus.geometry"),
            "org.hipparchus.geometry.euclidean": module(
                "org.hipparchus.geometry.euclidean"),
            "org.hipparchus.geometry.euclidean.threed": module(
                "org.hipparchus.geometry.euclidean.threed",
                Vector3D=Vector3D),
        })

        # links each module to its parent, so "import org.orekit.data" and
        # then "org.orekit.data.DataContext" also work
        for name, mod in mods.items():
            if "." in name:
                parent, child = name.rsplit(".", 1)
                setattr(mods[parent], child, mod)
        return mods

    def blocked_modules(self):
        """Names of the modules that must fail to import."""
        return [] if self.has_jdk4py else ["jdk4py"]


def _reset_orekit_setup():
    module = sys.modules.get("orekit_setup")
    if module is not None and hasattr(module, "reset"):
        module.reset()


def install_fake_orekit(monkeypatch, jdk4py=True):
    """Installs a new fake Orekit for one pytest test and returns its world."""
    w = FakeOrekitWorld(jdk4py)
    this_module = sys.modules[__name__]
    monkeypatch.setattr(this_module, "CURRENT_WORLD", w)
    for name, mod in w.modules.items():
        monkeypatch.setitem(sys.modules, name, mod)
    for name in w.blocked_modules():
        monkeypatch.setitem(sys.modules, name, None)
    # orekit_setup sets JAVA_HOME for jdk4py: setenv() first makes
    # monkeypatch remember the value to restore, then it is removed
    monkeypatch.setenv("JAVA_HOME", "unset")
    monkeypatch.delenv("JAVA_HOME")
    _reset_orekit_setup()
    return w


@contextlib.contextmanager
def fake_orekit(jdk4py=True):
    """Context manager form of install_fake_orekit() (no pytest needed)."""
    import os
    global CURRENT_WORLD
    w = FakeOrekitWorld(jdk4py)
    saved_world = CURRENT_WORLD
    names = list(w.modules) + w.blocked_modules()
    missing = object()
    saved_modules = {name: sys.modules.get(name, missing) for name in names}
    saved_java_home = os.environ.get("JAVA_HOME")
    CURRENT_WORLD = w
    sys.modules.update(w.modules)
    for name in w.blocked_modules():
        sys.modules[name] = None
    os.environ.pop("JAVA_HOME", None)
    _reset_orekit_setup()
    try:
        yield w
    finally:
        for name, mod in saved_modules.items():
            if mod is missing:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = mod
        if saved_java_home is None:
            os.environ.pop("JAVA_HOME", None)
        else:
            os.environ["JAVA_HOME"] = saved_java_home
        CURRENT_WORLD = saved_world
        _reset_orekit_setup()
