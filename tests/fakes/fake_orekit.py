"""A fake of the JCC "orekit" package (Orekit + Hipparchus + the JVM) for tests.

The fake puts plain Python modules into sys.modules under the names that the
real JCC package uses (orekit, orekit.pyhelpers, java.io, org.orekit.data,
...), so production code that does "from org.orekit.bodies import
OneAxisEllipsoid" gets a fake class instead. No JVM is started and no Orekit
installation is needed. The fake does not model any physics beyond simple
two-body Kepler motion.

Usage with pytest
-----------------
    from fakes.fake_orekit import install_fake_orekit

    def test_something(monkeypatch):
        world = install_fake_orekit(monkeypatch)            # Orekit 10 API
        ...
        assert world.calls_to("orekit.initVM")[0].kwargs == {"maxheap": "2048m"}

install_fake_orekit(monkeypatch, version=10) installs the modules with
monkeypatch.setitem(sys.modules, ...), so pytest removes them again after the
test. It also calls orekit_setup.reset() (when orekit_setup is importable) so
that the per-process cache of orekit_setup starts empty. Outside pytest use
the context manager:

    with fake_orekit(version=12) as world:
        ...

version selects the API differences that the production code handles:
    10 or 11  org.orekit.orbits.PositionAngle exists;
              SolarRadiationPressure(sun, equatorialRadius: float, spacecraft)
    12        only org.orekit.orbits.PositionAngleType exists;
              SolarRadiationPressure(sun, ellipsoid: OneAxisEllipsoid, spacecraft)
A constructor called with the wrong argument types raises
orekit.InvalidArgsError, as JCC does.

The world object (FakeOrekitWorld)
----------------------------------
install_fake_orekit() returns the world. It holds all state and records every
call, so tests can assert behaviour:

    world.calls                 list of Call(name, args, kwargs, result), in order
    world.calls_to(name)        the calls with that name, for example
                                "orekit.initVM", "orekit.pyhelpers.setup_orekit_curdir",
                                "GravityFieldFactory.getNormalizedProvider",
                                "NumericalPropagator.tolerances",
                                "NumericalPropagator.propagate"
                                Every constructor is recorded under the class
                                name, e.g. "DormandPrince853Integrator".
    world.instances(name)       the objects built by constructor `name`
    world.env                   the fake JVM env (None until initVM())
    world.attach_count          number of attachCurrentThread() calls
    world.data_manager          the default DataProvidersManager; .providers
                                is the list of registered crawlers
    world.gravity_readers       the readers registered with GravityFieldFactory
    world.provider_loads        number of getNormalizedProvider() calls
    world.version               the API version that was installed
    world.has_jarray            set to False before use to remove
                                orekit.JArray_double (see install_fake_orekit)

Hooks (attributes you may set to extend behaviour):

    world.propagate_hook        None, or f(propagator, *dates) -> SpacecraftState.
                                Default: two-body Kepler motion of the initial
                                orbit to the last date.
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
    KeplerianOrbit(a, e, i, pa, raan, anomaly, PositionAngle.X, frame, date, mu)
                                         getA(), getE(), getI(), getPerigeeArgument(),
                                         getRightAscensionOfAscendingNode(),
                                         getMeanAnomaly(), getTrueAnomaly(), getKeplerianPeriod(),
                                         getPVCoordinates([frame]), shiftedBy(dt), getDate(), getFrame()
    SpacecraftState(orbit[, mass])       getA(), getE(), getI(), getOrbit(), getMass(),
                                         getDate(), getFrame(), getPVCoordinates([frame])
    PVCoordinates(position, velocity)    getPosition(), getVelocity() (Vector3D)
    Vector3D(x, y, z)                    getX(), getY(), getZ(), getNorm(), toArray()
    NumericalPropagator(integrator)      integrator, orbit_type, initial_state, force_models,
                                         setOrbitType, setInitialState, getInitialState,
                                         addForceModel, getAllForceModels, propagate(*dates)
    NumericalPropagator.tolerances(dP, orbit, orbitType)
                                         returns [[dP]*6 + [0.001], [1e-9]*7]  (lists of floats)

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
# JCC / JVM
# ---------------------------------------------------------------------------
class InvalidArgsError(Exception):
    """Raised by JCC when no Java overload matches the Python arguments."""


class JavaError(Exception):
    """Raised by JCC when Java throws an exception."""


class FakeVMEnv(object):
    def attachCurrentThread(self, *args):
        w = world()
        w.attach_count += 1
        _record("env.attachCurrentThread", args)


def initVM(*args, **kwargs):
    w = world()
    if w.env is not None:
        raise ValueError("JVM is already running, options are ineffective")
    w.env = FakeVMEnv()
    _record("orekit.initVM", args, kwargs, w.env)
    return w.env


def getVMEnv():
    return world().env


class JArray_double(list):
    """Stands in for orekit.JArray_double; cast_() marks the values as cast."""

    @staticmethod
    def cast_(values):
        result = JArray_double(float(v) for v in values)
        _record("JArray_double.cast_", (values, ), None, result)
        return result


def setup_orekit_curdir(filename="orekit-data.zip"):
    """Same steps as the real orekit.pyhelpers.setup_orekit_curdir()."""
    _record("orekit.pyhelpers.setup_orekit_curdir", (filename, ))
    manager = DataContext.getDefault().getDataProvidersManager()
    datafile = File(filename)
    if filename.endswith(".zip"):
        crawler = ZipJarCrawler(datafile)
    else:
        crawler = DirectoryCrawler(datafile)
    manager.clearProviders()
    manager.addProvider(crawler)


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
    """Accepts only the constructor form of the installed version."""

    def __init__(self, sun, body, spacecraft):
        w = world()
        if w.version >= 12:
            ok = isinstance(body, OneAxisEllipsoid)
        else:
            ok = isinstance(body, float)
        if not ok:
            _record("SolarRadiationPressure.rejected", (sun, body, spacecraft))
            raise InvalidArgsError((SolarRadiationPressure, "__init__",
                                    (sun, body, spacecraft)))
        FakeJavaObject.__init__(self, sun, body, spacecraft)
        self.sun = sun
        self.body = body
        self.spacecraft = spacecraft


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

    def __repr__(self):
        return "FakeFrame(%r)" % self.name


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


PositionAngle = _make_enum("PositionAngle", ["MEAN", "TRUE", "ECCENTRIC"])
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
            raise InvalidArgsError(angleType)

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
    def __init__(self, orbit, mass=1000.0):
        FakeJavaObject.__init__(self, orbit, mass)
        self.orbit = orbit
        self.mass = mass

    def getOrbit(self):
        return self.orbit

    def getMass(self):
        return self.mass

    def getA(self):
        return self.orbit.getA()

    def getE(self):
        return self.orbit.getE()

    def getI(self):
        return self.orbit.getI()

    def getDate(self):
        return self.orbit.getDate()

    def getFrame(self):
        return self.orbit.getFrame()

    def getMu(self):
        return self.orbit.getMu()

    def getKeplerianPeriod(self):
        return self.orbit.getKeplerianPeriod()

    def getPVCoordinates(self, frame=None):
        return self.orbit.getPVCoordinates(frame)


class NumericalPropagator(FakeJavaObject):
    def __init__(self, integrator):
        FakeJavaObject.__init__(self, integrator)
        self.integrator = integrator
        self.orbit_type = None
        self.initial_state = None
        self.force_models = []

    @staticmethod
    def tolerances(dP, orbit, orbitType):
        result = [[float(dP)] * 6 + [0.001], [1.0e-9] * 7]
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

    def propagate(self, *dates):
        w = world()
        _record("NumericalPropagator.propagate", dates)
        if w.propagate_error is not None:
            raise w.propagate_error
        if w.propagate_hook is not None:
            return w.propagate_hook(self, *dates)
        target = dates[-1]
        state = self.initial_state
        dt = target.durationFrom(state.getDate())
        return SpacecraftState(state.getOrbit().shiftedBy(dt), state.getMass())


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
    def __init__(self, version=10):
        self.version = int(version)
        self.calls = []
        self._instances = {}
        self.env = None
        self.attach_count = 0
        self.data_manager = FakeDataProvidersManager()
        self.data_context = FakeDataContext(self.data_manager)
        self.gravity_readers = []
        self.provider_loads = 0
        self.has_jarray = True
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

        orbits = {"KeplerianOrbit": KeplerianOrbit, "OrbitType": OrbitType}
        if self.version >= 12:
            orbits["PositionAngleType"] = PositionAngle
        else:
            orbits["PositionAngle"] = PositionAngle

        mods = {
            "orekit": module("orekit", initVM=initVM, getVMEnv=getVMEnv,
                             JArray_double=JArray_double,
                             InvalidArgsError=InvalidArgsError,
                             JavaError=JavaError),
            "orekit.pyhelpers": module(
                "orekit.pyhelpers", setup_orekit_curdir=setup_orekit_curdir),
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
                IsotropicRadiationSingleCoefficient=(
                    IsotropicRadiationSingleCoefficient)),
            "org.orekit.propagation": module("org.orekit.propagation",
                                             SpacecraftState=SpacecraftState),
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
            "org.orekit.orbits": module("org.orekit.orbits", **orbits),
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
        }

        # links each module to its parent, so "import org.orekit.data" and
        # then "org.orekit.data.DataContext" also work
        for name, mod in mods.items():
            if "." in name:
                parent, child = name.rsplit(".", 1)
                setattr(mods[parent], child, mod)
        return mods

    def remove_jarray(self):
        """Removes orekit.JArray_double, as in a build without it."""
        self.has_jarray = False
        if hasattr(self.modules["orekit"], "JArray_double"):
            delattr(self.modules["orekit"], "JArray_double")


def _reset_orekit_setup():
    module = sys.modules.get("orekit_setup")
    if module is not None and hasattr(module, "reset"):
        module.reset()


def install_fake_orekit(monkeypatch, version=10):
    """Installs a new fake Orekit for one pytest test and returns its world."""
    w = FakeOrekitWorld(version)
    this_module = sys.modules[__name__]
    monkeypatch.setattr(this_module, "CURRENT_WORLD", w)
    for name, mod in w.modules.items():
        monkeypatch.setitem(sys.modules, name, mod)
    _reset_orekit_setup()
    return w


@contextlib.contextmanager
def fake_orekit(version=10):
    """Context manager form of install_fake_orekit() (no pytest needed)."""
    global CURRENT_WORLD
    w = FakeOrekitWorld(version)
    saved_world = CURRENT_WORLD
    saved_modules = {name: sys.modules.get(name) for name in w.modules}
    CURRENT_WORLD = w
    sys.modules.update(w.modules)
    _reset_orekit_setup()
    try:
        yield w
    finally:
        for name, mod in saved_modules.items():
            if mod is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = mod
        CURRENT_WORLD = saved_world
        _reset_orekit_setup()
