"""Tests for orekit_setup.py with a fake Orekit 13 / orekit-jpype (no JVM)."""
import importlib
import math
import os
import sys
import threading
import types

import numpy as np
import pytest

import config
from fakes.fake_orekit import install_fake_orekit, fake_orekit

GRAVITY_FILE = "grgm1200a_deg20.gfc"


@pytest.fixture
def data_dirs(tmp_path, monkeypatch):
    """Synthetic Orekit data archive and lunar gravity folder."""
    archive = tmp_path / "orekit-data.zip"
    archive.write_bytes(b"synthetic")
    gravity_dir = tmp_path / "data"
    gravity_dir.mkdir()
    (gravity_dir / GRAVITY_FILE).write_text("synthetic\n")
    monkeypatch.setattr(config.settings.orekit, "data_file", str(archive))
    monkeypatch.setattr(config.settings.gravity, "data_dir", str(gravity_dir))
    return archive, gravity_dir


@pytest.fixture
def world(monkeypatch, data_dirs):
    return install_fake_orekit(monkeypatch)


@pytest.fixture
def setup(world):
    import orekit_setup
    orekit_setup.reset()
    yield orekit_setup
    orekit_setup.reset()


def test_import_does_not_start_jvm(monkeypatch, world):
    # M7 / P3: importing the modules must never start a JVM
    for name in ("orekit_setup", "propagator", "moon", "constellation",
                 "analysis"):
        monkeypatch.delitem(sys.modules, name, raising=False)
        importlib.import_module(name)
    assert world.calls_to("orekit_jpype.initVM") == []
    assert world.jvm_started is False


def test_no_jcc_backend_left():
    # the conda/JCC route and its setting are gone
    import orekit_setup
    assert not hasattr(config, "OREKIT_BACKEND")
    for name in ("backend", "BACKENDS", "double_array", "position_angle",
                 "_has_zipfs"):
        assert not hasattr(orekit_setup, name)
    with pytest.raises(AttributeError):
        orekit_setup.PositionAngle


# ---------------------------------------------------------------------------
# init_orekit(): JVM start and heap cap
# ---------------------------------------------------------------------------
def test_heap_cap_from_config(setup, world, monkeypatch):
    monkeypatch.setattr(config.settings.orekit, "jvm_max_heap", "1536m")
    assert setup.init_orekit() is None
    calls = world.calls_to("orekit_jpype.initVM")
    assert len(calls) == 1
    assert calls[0].kwargs == {
        "vmargs": "--enable-native-access=ALL-UNNAMED,-Xmx1536m"
    }
    assert world.jvm_options == [
        "--enable-native-access=ALL-UNNAMED", "-Xmx1536m"
    ]


def test_explicit_heap(setup, world):
    setup.init_orekit(max_heap="512m")
    assert world.calls_to("orekit_jpype.initVM")[0].kwargs == {
        "vmargs": "--enable-native-access=ALL-UNNAMED,-Xmx512m"
    }


def test_no_heap_cap_starts_jvm_without_a_heap_option(setup, world):
    setup.init_orekit(max_heap="")
    calls = world.calls_to("orekit_jpype.initVM")
    assert len(calls) == 1
    assert calls[0].kwargs == {"vmargs": "--enable-native-access=ALL-UNNAMED"}
    assert world.jvm_options == ["--enable-native-access=ALL-UNNAMED"]


def test_jvm_options_allow_native_access_for_jpype(setup):
    # without it, Java 24+ prints a warning in every worker process
    assert setup.jvm_options("2048m") == [
        "--enable-native-access=ALL-UNNAMED", "-Xmx2048m"
    ]
    assert setup.jvm_options(None) == ["--enable-native-access=ALL-UNNAMED"]


def test_init_orekit_is_idempotent(setup, world):
    for _ in range(3):
        setup.init_orekit()
    assert len(world.calls_to("orekit_jpype.initVM")) == 1
    assert len(world.calls_to(
        "orekit_jpype.pyhelpers.setup_orekit_curdir")) == 1
    assert len(world.calls_to("DirectoryCrawler")) == 1
    # the main thread was attached when the JVM started
    assert world.calls_to("Thread.attachAsDaemon") == []


def test_init_orekit_again_in_a_new_process(setup, world, monkeypatch):
    # the state is per process id: a forked child must start its own JVM
    setup.init_orekit()
    monkeypatch.setattr(setup, "_initialised_pid", -1)
    world.jvm_started = False
    setup.init_orekit()
    assert len(world.calls_to("orekit_jpype.initVM")) == 2


def test_uses_running_jvm(setup, world):
    # a JVM started by someone else in this process is reused: no options
    # can be given any more, and JAVA_HOME is not changed
    world.jvm_started = True
    setup.init_orekit()
    calls = world.calls_to("orekit_jpype.initVM")
    assert len(calls) == 1
    assert calls[0].kwargs == {}
    assert "JAVA_HOME" not in os.environ
    assert len(world.calls_to(
        "orekit_jpype.pyhelpers.setup_orekit_curdir")) == 1


# ---------------------------------------------------------------------------
# Java runtime (jdk4py)
# ---------------------------------------------------------------------------
def test_uses_bundled_jdk4py(setup, world):
    setup.init_orekit()
    # JAVA_HOME points to the jdk4py runtime when the JVM starts
    assert world.java_home_at_start == world.jdk4py_home
    assert os.environ["JAVA_HOME"] == world.jdk4py_home


def test_jdk4py_wins_over_user_java_home(setup, world, monkeypatch):
    # the pinned runtime of jdk4py is used even if JAVA_HOME is set
    monkeypatch.setenv("JAVA_HOME", "/synthetic/jdk-11")
    setup.init_orekit()
    assert world.java_home_at_start == world.jdk4py_home


def test_without_jdk4py_keeps_java_home(monkeypatch, data_dirs):
    w = install_fake_orekit(monkeypatch, jdk4py=False)
    import orekit_setup
    monkeypatch.setenv("JAVA_HOME", "/synthetic/jdk-21")
    orekit_setup.init_orekit()
    assert w.java_home_at_start == "/synthetic/jdk-21"
    assert len(w.calls_to("orekit_jpype.initVM")) == 1


# ---------------------------------------------------------------------------
# Data files and their order
# ---------------------------------------------------------------------------
def test_gravity_folder_added_after_orekit_data(setup, world, data_dirs):
    archive, gravity_dir = data_dirs
    # a provider registered before init_orekit() is removed by the helper
    from org.orekit.data import DataContext, DirectoryCrawler
    from java.io import File
    manager = DataContext.getDefault().getDataProvidersManager()
    manager.addProvider(DirectoryCrawler(File("/synthetic/old")))

    setup.init_orekit()

    helper = "orekit_jpype.pyhelpers.setup_orekit_curdir"
    curdir = world.calls_to(helper)
    assert len(curdir) == 1
    assert curdir[0].args == (str(archive), )
    names = world.call_names()
    last_crawler = len(names) - 1 - names[::-1].index("DirectoryCrawler")
    assert names.index(helper) < last_crawler

    # setup_orekit_curdir clears the providers, so the gravity folder must
    # still be there at the end, after the archive
    providers = world.data_manager.providers
    assert [type(p).__name__ for p in providers] == [
        "ZipJarCrawler", "DirectoryCrawler"
    ]
    assert providers[0].archive.path == str(archive)
    assert providers[1].root.path == str(gravity_dir)


def test_loads_archive_not_pip_orekitdata(setup, world):
    setup.init_orekit()
    call = world.calls_to("orekit_jpype.pyhelpers.setup_orekit_curdir")
    assert call[0].kwargs == {"from_pip_library": False}
    assert world.loaded_pip_orekitdata is False


def test_missing_gravity_folder_raises(setup, world, monkeypatch, tmp_path):
    monkeypatch.setattr(config.settings.gravity, "data_dir", str(tmp_path / "none"))
    with pytest.raises(FileNotFoundError, match="gravity"):
        setup.init_orekit()
    assert world.calls_to("orekit_jpype.initVM") == []


def test_missing_gravity_file_raises(setup, world, data_dirs):
    _, gravity_dir = data_dirs
    os.remove(str(gravity_dir / GRAVITY_FILE))
    (gravity_dir / "eigen-6s.gfc").write_text("synthetic\n")
    with pytest.raises(FileNotFoundError, match="grgm1200a"):
        setup.check_data_files()


def test_missing_orekit_data_raises(setup, world, monkeypatch, tmp_path):
    monkeypatch.setattr(config.settings.orekit, "data_file", str(tmp_path / "none.zip"))
    with pytest.raises(FileNotFoundError, match="Orekit data"):
        setup.init_orekit()
    assert world.calls_to("orekit_jpype.initVM") == []


def test_gravity_pattern_matches_only_lunar_file():
    import re
    pattern = re.compile(config.settings.gravity.file_pattern)
    assert pattern.match(GRAVITY_FILE)
    # the Earth field inside orekit-data.zip must not match (F1)
    assert not pattern.match("eigen-6s4-v2.gfc")
    assert not pattern.match("EIGEN-6S.gfc")


# ---------------------------------------------------------------------------
# attach_thread()
# ---------------------------------------------------------------------------
def test_attach_thread(setup, world):
    with pytest.raises(RuntimeError, match="init_orekit"):
        setup.attach_thread()
    setup.init_orekit()

    # the main thread is already attached
    setup.attach_thread()
    assert world.attach_count == 0

    # another thread is attached once, as a daemon (as JPype does itself)
    errors = []

    def work():
        try:
            setup.attach_thread()
            setup.attach_thread()
            setup.init_orekit()
        except Exception as error:  # pragma: no cover - reported below
            errors.append(error)

    thread = threading.Thread(target=work)
    thread.start()
    thread.join()
    assert errors == []
    assert world.attach_count == 1
    assert len(world.calls_to("Thread.attachAsDaemon")) == 1


# ---------------------------------------------------------------------------
# moon_gravity_provider()
# ---------------------------------------------------------------------------
def test_moon_gravity_provider_uses_lunar_icgem_reader(setup, world):
    # F1: only the ICGEM reader for the lunar file may be registered
    provider = setup.moon_gravity_provider()

    names = world.call_names()
    clear = names.index("GravityFieldFactory.clearPotentialCoefficientsReaders")
    add = names.index("GravityFieldFactory.addPotentialCoefficientsReader")
    load = names.index("GravityFieldFactory.getNormalizedProvider")
    assert clear < add < load

    readers = provider.readers
    assert len(readers) == 1
    assert type(readers[0]).__name__ == "ICGEMFormatReader"
    assert readers[0].supportedNames == config.settings.gravity.file_pattern
    assert readers[0].missingCoefficientsAllowed is False

    load_call = world.calls_to("GravityFieldFactory.getNormalizedProvider")[0]
    assert load_call.args == (config.settings.gravity.degree, config.settings.gravity.order)
    # the JVM is started on demand
    assert len(world.calls_to("orekit_jpype.initVM")) == 1


def test_moon_gravity_provider_loaded_once_per_process(setup, world):
    # P2: the gravity file is read once, then the provider is reused
    first = setup.moon_gravity_provider()
    for _ in range(5):
        assert setup.moon_gravity_provider() is first
    assert world.provider_loads == 1

    other = setup.moon_gravity_provider(4, 4)
    assert other is not first
    assert other.getMaxDegree() == 4
    assert world.provider_loads == 2


def test_reset_forgets_cached_provider(setup, world):
    first = setup.moon_gravity_provider()
    setup.reset()
    assert setup.moon_gravity_provider() is not first
    assert world.provider_loads == 2


# ---------------------------------------------------------------------------
# integrator_tolerances() and make_srp()
# ---------------------------------------------------------------------------
def test_tolerances_use_tolerance_provider(setup, world):
    import jpype
    from org.orekit.orbits import OrbitType
    orbit = object()
    result = setup.integrator_tolerances(2, orbit, OrbitType.CARTESIAN)
    # the deprecated NumericalPropagator.tolerances() is not used
    assert world.calls_to("NumericalPropagator.tolerances") == []
    calls = world.calls_to("ToleranceProvider.getTolerances")
    assert len(calls) == 1
    assert calls[0].args == (2.0, orbit, OrbitType.CARTESIAN)
    assert isinstance(calls[0].args[0], float)
    assert result is calls[0].result
    # the rows are Java double[] arrays
    for row in result:
        assert isinstance(row, jpype.JArray)
        assert row.component is jpype.JDouble


class _Moon(object):
    """Synthetic stand-in for moon.moon with the fields that make_srp and
    make_crash_detector need."""

    def __init__(self):
        from org.orekit.bodies import OneAxisEllipsoid
        from fakes.fake_orekit import FakeFrame
        self.eqRadius = 1737400.0
        self.mu = 4.9028e12
        self.inertialFrame = FakeFrame("inertial")
        self.oneAxisEllipsoid = OneAxisEllipsoid(self.eqRadius, 0.0012,
                                                 FakeFrame("body"))


def test_make_srp_uses_conical_shadow_of_spherical_moon(setup, world):
    from org.orekit.bodies import CelestialBodyFactory
    from org.orekit.utils import Constants
    sun = CelestialBodyFactory.getSun()
    moon = _Moon()
    srp = setup.make_srp(sun, moon, 3.92, 1.8)
    assert type(srp).__name__ == "RadiationPressureModel"
    flux = srp.lightFluxModel
    assert type(flux).__name__ == "ConicallyShadowedLightFluxModel"
    # the Sun is the occulted body (a disc of the solar radius), and the
    # Moon, a sphere of its equatorial radius, is the occulting body
    assert flux.occultedBody is sun
    assert flux.occultedBodyRadius == Constants.SUN_RADIUS
    assert flux.occultingBodyRadius == moon.eqRadius
    assert srp.spacecraft.crossSection == 3.92
    assert srp.spacecraft.cr == 1.8
    # the Orekit reference flux, given explicitly
    assert flux.kRef == setup.SOLAR_FLUX_REFERENCE
    # the eclipse boundaries are checked at the settings of config.py, not
    # at the Orekit defaults (60 s and 1e-7 s)
    detection = flux.getEventDetectionSettings()
    assert detection.maxCheck == config.settings.events.eclipse_max_check
    assert detection.threshold == config.settings.events.eclipse_threshold
    assert detection.maxIter == config.settings.events.eclipse_max_iterations
    # the old ellipsoid model is no longer used
    assert world.instances("SolarRadiationPressure") == []


def test_make_srp_follows_eclipse_settings(setup, world, monkeypatch):
    from org.orekit.bodies import CelestialBodyFactory
    from fakes.no_settings import forbid_settings
    # the events section is an argument: the settings are not read
    forbid_settings(monkeypatch, setup)
    events = types.SimpleNamespace(eclipse_max_check=120.0,
                                   eclipse_threshold=1.0e-5,
                                   eclipse_max_iterations=7)
    srp = setup.make_srp(CelestialBodyFactory.getSun(), _Moon(), 3.92, 1.8,
                         events)
    detection = srp.lightFluxModel.getEventDetectionSettings()
    assert detection.maxCheck == 120.0
    assert detection.threshold == 1.0e-5
    assert detection.maxIter == 7


def test_solar_flux_reference_is_the_orekit_default(setup):
    # Orekit 13: 4.56e-6 N/m^2 at 149597870000 m (kRef = P_ref * D_ref^2)
    assert setup.SOLAR_FLUX_REFERENCE == pytest.approx(
        1.0205062355092827e+17, rel=1e-15)


def test_eclipse_settings_in_config():
    # checks at every integrator step at most, and a boundary to 1 ms
    assert config.settings.events.eclipse_max_check <= config.settings.integrator.max_step
    assert 0.0 < config.settings.events.eclipse_threshold <= 1.0e-3


def test_make_crash_detector(setup, world):
    moon = _Moon()
    detector = setup.make_crash_detector(moon)
    assert type(detector.handler).__name__ == "StopOnEvent"
    assert detector.altitude == 0.0
    assert detector.threshold == config.settings.events.crash_threshold
    assert detector.bodyShape.getEquatorialRadius() == moon.eqRadius
    assert detector.bodyShape.getFlattening() == 0.0
    assert detector.bodyShape.getBodyFrame() is moon.inertialFrame
    # the time between checks is the time the satellite needs to reach
    # the surface (an AdaptableInterval implemented in Python)
    interval = detector.maxCheck
    assert (interval._fake_java_interface ==
            "org.orekit.propagation.events.intervals.AdaptableInterval")
    from fakes.fake_orekit import PVCoordinates, Vector3D

    class State(object):
        def getPVCoordinates(self):
            return PVCoordinates(Vector3D(3.0e6, 0.0, 0.0),
                                 Vector3D(0.0, 1500.0, 0.0))

    assert interval.currentInterval(State(), True) == pytest.approx(
        setup.time_to_surface(3.0e6, 1500.0**2, moon.mu, moon.eqRadius))
    # one class per process, made after the JVM started
    assert type(setup.make_crash_detector(moon).maxCheck) is type(interval)


def test_time_to_surface():
    import orekit_setup
    t = orekit_setup.time_to_surface
    mu, radius = 4.9028e12, 1737400.0
    # from rest at r, the speed at the surface comes from the energy
    r = 3.0e6
    vs = math.sqrt(2.0 * mu * (1.0 / radius - 1.0 / r))
    assert t(r, 0.0, mu, radius) == pytest.approx((r - radius) / vs)
    # the result is a lower bound on the real fall time from rest, which is
    # longer because the satellite starts slowly
    assert t(r, 0.0, mu, radius) < _radial_fall_time(r, radius, mu)
    # never less than the minimum, also at and below the surface
    assert t(radius, 1.0e6, mu, radius, 7.5) == 7.5
    assert t(radius - 10.0, 1.0e6, mu, radius, 7.5) == 7.5
    assert t(r, 0.0, mu, radius, 1.0e9) == 1.0e9
    # old callers without the minimum get events.crash_min_check
    assert t(radius, 1.0e6, mu, radius) == config.settings.events.crash_min_check
    # faster satellites get shorter intervals
    assert t(r, 2000.0**2, mu, radius) < t(r, 1000.0**2, mu, radius)


def _radial_fall_time(r0, r1, mu, steps=200000):
    """Time to fall from rest at r0 to r1 under two-body gravity."""
    r = np.linspace(r1, r0, steps)
    speed = np.sqrt(2.0 * mu * (1.0 / r - 1.0 / r0))
    speed[-1] = speed[-2]
    return np.trapezoid(1.0 / speed, r)


def test_fake_srp_rejects_equatorial_radius(world):
    # the fake is faithful to Orekit 13: the old (sun, radius, spacecraft)
    # form of Orekit 10 and 11 does not exist
    from org.orekit.bodies import CelestialBodyFactory
    from org.orekit.forces.radiation import (
        SolarRadiationPressure,
        IsotropicRadiationSingleCoefficient, )
    with pytest.raises(TypeError):
        SolarRadiationPressure(CelestialBodyFactory.getSun(), 1737400.0,
                               IsotropicRadiationSingleCoefficient(1.0, 1.0))


def test_fake_has_only_position_angle_type(world):
    orbits = sys.modules["org.orekit.orbits"]
    assert orbits.PositionAngleType.MEAN.name == "MEAN"
    assert not hasattr(orbits, "PositionAngle")


# ---------------------------------------------------------------------------
# The fake itself
# ---------------------------------------------------------------------------
def test_context_manager_restores_modules(monkeypatch):
    monkeypatch.setenv("JAVA_HOME", "/synthetic/jdk")
    before = sys.modules.get("org.orekit.bodies")
    before_jpype = sys.modules.get("orekit_jpype")
    with fake_orekit() as w:
        import orekit_jpype
        from org.orekit.bodies import CelestialBodyFactory
        assert CelestialBodyFactory.getMoon().getName() == "Moon"
        assert orekit_jpype.initVM is not None
        assert "JAVA_HOME" not in os.environ
        assert w.has_jdk4py is True
    assert sys.modules.get("org.orekit.bodies") is before
    assert sys.modules.get("orekit_jpype") is before_jpype
    assert os.environ["JAVA_HOME"] == "/synthetic/jdk"


def test_context_manager_without_jdk4py():
    with fake_orekit(jdk4py=False):
        with pytest.raises(ImportError):
            import jdk4py  # noqa: F401


# ---------------------------------------------------------------------------
# explicit parameters: the functions get the settings as arguments
# ---------------------------------------------------------------------------
def test_data_paths_from_settings():
    import orekit_setup
    paths = orekit_setup.data_paths(config.settings)
    assert paths == {
        "data_file": config.settings.orekit.data_file,
        "gravity_dir": config.settings.gravity.data_dir,
        "file_pattern": config.settings.gravity.file_pattern,
    }


def test_check_data_files_with_explicit_paths(setup, monkeypatch, tmp_path):
    from fakes.no_settings import forbid_settings
    forbid_settings(monkeypatch, setup)
    archive = tmp_path / "archive.zip"
    archive.write_bytes(b"synthetic")
    folder = tmp_path / "fields"
    folder.mkdir()
    (folder / "moon_field.gfc").write_text("synthetic\n")

    # all paths given: the settings are not read
    setup.check_data_files(str(archive), str(folder), r"moon_field\.gfc",
                           "synthetic.yaml")
    with pytest.raises(FileNotFoundError, match="synthetic.yaml"):
        setup.check_data_files(str(tmp_path / "none.zip"), str(folder),
                               r"moon_field\.gfc", "synthetic.yaml")
    with pytest.raises(FileNotFoundError, match="gravity"):
        setup.check_data_files(str(archive), str(tmp_path / "none"),
                               r"moon_field\.gfc", "synthetic.yaml")
    with pytest.raises(FileNotFoundError, match="other"):
        setup.check_data_files(str(archive), str(folder), r"other\.gfc",
                               "synthetic.yaml")


def test_init_orekit_with_explicit_paths(setup, world, monkeypatch, tmp_path):
    from fakes.no_settings import forbid_settings
    archive = tmp_path / "archive.zip"
    archive.write_bytes(b"synthetic")
    folder = tmp_path / "fields"
    folder.mkdir()
    (folder / "moon_field.gfc").write_text("synthetic\n")
    forbid_settings(monkeypatch, setup)

    setup.init_orekit("256m", str(archive), str(folder), r"moon_field\.gfc")
    vmargs = world.calls_to("orekit_jpype.initVM")[0].kwargs["vmargs"]
    assert vmargs.endswith("-Xmx256m")
    curdir = world.calls_to("orekit_jpype.pyhelpers.setup_orekit_curdir")
    assert curdir[0].args[0] == str(archive)


def test_init_orekit_with_explicit_paths_checks_them(setup, world, tmp_path):
    # the explicit paths are checked, not the paths of the settings
    with pytest.raises(FileNotFoundError, match="Orekit data"):
        setup.init_orekit("256m", str(tmp_path / "none.zip"),
                          str(tmp_path), r".*")
    assert world.calls_to("orekit_jpype.initVM") == []


def test_moon_gravity_provider_with_explicit_file_pattern(setup, world):
    setup.moon_gravity_provider(4, 3, r"synthetic_field\.gfc")
    readers = world.gravity_readers
    assert readers[0].supportedNames == r"synthetic_field\.gfc"
    load_call = world.calls_to("GravityFieldFactory.getNormalizedProvider")[0]
    assert load_call.args == (4, 3)


def test_make_crash_detector_with_explicit_events(setup, world, monkeypatch):
    from fakes.no_settings import forbid_settings
    from fakes.fake_orekit import PVCoordinates, Vector3D
    moon = _Moon()
    events = types.SimpleNamespace(crash_threshold=0.25,
                                   crash_min_check=1.0e9)
    # the interval class is made before the settings are removed, so the
    # test also covers a class that another call made
    setup.make_crash_detector(moon)
    forbid_settings(monkeypatch, setup)
    detector = setup.make_crash_detector(moon, events)
    assert detector.threshold == 0.25

    class State(object):
        def getPVCoordinates(self):
            return PVCoordinates(Vector3D(3.0e6, 0.0, 0.0),
                                 Vector3D(0.0, 1500.0, 0.0))

    # the minimum of events is used, not crash_min_check of the settings
    assert detector.maxCheck.currentInterval(State(), True) == 1.0e9
