"""Tests for orekit_setup.py with a fake Orekit (no JVM)."""
import importlib
import os
import sys

import pytest

import config
from fakes.fake_orekit import install_fake_orekit, fake_orekit

GRAVITY_FILE = "grgm1200a_deg10.gfc"


@pytest.fixture
def data_dirs(tmp_path, monkeypatch):
    """Synthetic Orekit data archive and lunar gravity folder."""
    archive = tmp_path / "orekit-data.zip"
    archive.write_bytes(b"synthetic")
    gravity_dir = tmp_path / "data"
    gravity_dir.mkdir()
    (gravity_dir / GRAVITY_FILE).write_text("synthetic\n")
    monkeypatch.setattr(config, "OREKIT_DATA", str(archive))
    monkeypatch.setattr(config, "GRAVITY_DATA_DIR", str(gravity_dir))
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
    for name in ("orekit_setup", "propagator", "moon"):
        monkeypatch.delitem(sys.modules, name, raising=False)
        importlib.import_module(name)
    assert world.calls_to("orekit.initVM") == []
    assert world.env is None


def test_init_orekit_caps_heap_from_config(setup, world, monkeypatch):
    monkeypatch.setattr(config, "JVM_MAX_HEAP", "1536m")
    env = setup.init_orekit()
    calls = world.calls_to("orekit.initVM")
    assert len(calls) == 1
    assert calls[0].kwargs == {"maxheap": "1536m"}
    assert env is world.env


def test_init_orekit_explicit_heap(setup, world):
    setup.init_orekit(max_heap="512m")
    assert world.calls_to("orekit.initVM")[0].kwargs == {"maxheap": "512m"}


def test_init_orekit_is_idempotent(setup, world):
    setup.init_orekit()
    setup.init_orekit()
    setup.init_orekit()
    assert len(world.calls_to("orekit.initVM")) == 1
    assert len(world.calls_to("orekit.pyhelpers.setup_orekit_curdir")) == 1
    assert len(world.calls_to("DirectoryCrawler")) == 1
    # later calls still attach the calling thread
    assert world.attach_count == 2


def test_init_orekit_uses_running_jvm(setup, world):
    # a JVM started by someone else in this process is reused
    import orekit
    orekit.initVM()
    setup.init_orekit()
    assert len(world.calls_to("orekit.initVM")) == 1
    assert world.attach_count == 1
    assert len(world.calls_to("orekit.pyhelpers.setup_orekit_curdir")) == 1


def test_gravity_folder_added_after_orekit_data(setup, world, data_dirs):
    archive, gravity_dir = data_dirs
    setup.init_orekit()

    curdir = world.calls_to("orekit.pyhelpers.setup_orekit_curdir")
    assert curdir[0].args == (str(archive), )

    names = world.call_names()
    assert (names.index("orekit.pyhelpers.setup_orekit_curdir") <
            names.index("DirectoryCrawler"))

    # setup_orekit_curdir clears the providers, so the gravity folder must
    # still be there at the end, after the archive
    providers = world.data_manager.providers
    assert [type(p).__name__ for p in providers] == [
        "ZipJarCrawler", "DirectoryCrawler"
    ]
    assert providers[0].archive.path == str(archive)
    assert providers[1].root.path == str(gravity_dir)


def test_missing_gravity_folder_raises(setup, world, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "GRAVITY_DATA_DIR", str(tmp_path / "none"))
    with pytest.raises(FileNotFoundError, match="gravity"):
        setup.init_orekit()
    assert world.calls_to("orekit.initVM") == []


def test_missing_gravity_file_raises(setup, world, data_dirs):
    _, gravity_dir = data_dirs
    os.remove(str(gravity_dir / GRAVITY_FILE))
    (gravity_dir / "eigen-6s.gfc").write_text("synthetic\n")
    with pytest.raises(FileNotFoundError, match="grgm1200a"):
        setup.check_data_files()


def test_missing_orekit_data_raises(setup, world, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "OREKIT_DATA", str(tmp_path / "none.zip"))
    with pytest.raises(FileNotFoundError, match="Orekit data"):
        setup.init_orekit()


def test_gravity_pattern_matches_only_lunar_file():
    import re
    pattern = re.compile(config.GRAVITY_FILE_PATTERN)
    assert pattern.match(GRAVITY_FILE)
    # the Earth field inside orekit-data.zip must not match (F1)
    assert not pattern.match("eigen-6s4-v2.gfc")
    assert not pattern.match("EIGEN-6S.gfc")


def test_attach_thread_requires_running_jvm(setup, world):
    with pytest.raises(RuntimeError):
        setup.attach_thread()
    setup.init_orekit()
    before = world.attach_count
    setup.attach_thread()
    assert world.attach_count == before + 1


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
    assert readers[0].supportedNames == config.GRAVITY_FILE_PATTERN
    assert readers[0].missingCoefficientsAllowed is False

    load_call = world.calls_to("GravityFieldFactory.getNormalizedProvider")[0]
    assert load_call.args == (config.GRAVITY_DEGREE, config.GRAVITY_ORDER)
    # the JVM is started on demand
    assert len(world.calls_to("orekit.initVM")) == 1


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


def test_double_array_casts_with_jarray(setup, world):
    result = setup.double_array([1, 2.5])
    assert type(result).__name__ == "JArray_double"
    assert list(result) == [1.0, 2.5]
    assert len(world.calls_to("JArray_double.cast_")) == 1


def test_double_array_passes_through_without_jarray(setup, world):
    world.remove_jarray()
    values = [1.0, 2.0]
    assert setup.double_array(values) is values


@pytest.mark.parametrize("version, name", [(10, "PositionAngle"),
                                           (11, "PositionAngle"),
                                           (12, "PositionAngleType")])
def test_position_angle_for_each_version(monkeypatch, version, name):
    install_fake_orekit(monkeypatch, version=version)
    import orekit_setup
    orbits = sys.modules["org.orekit.orbits"]
    assert orekit_setup.PositionAngle is getattr(orbits, name)
    assert orekit_setup.PositionAngle.MEAN.name == "MEAN"


def test_unknown_attribute_raises(setup):
    with pytest.raises(AttributeError):
        setup.NoSuchThing


class _Moon(object):
    """Synthetic stand-in for moon.moon with the fields make_srp needs."""

    def __init__(self):
        from org.orekit.bodies import OneAxisEllipsoid
        from fakes.fake_orekit import FakeFrame
        self.eqRadius = 1737400.0
        self.oneAxisEllipsoid = OneAxisEllipsoid(self.eqRadius, 0.0012,
                                                 FakeFrame("body"))


@pytest.mark.parametrize("version", [10, 11])
def test_make_srp_orekit_10_signature(monkeypatch, version):
    w = install_fake_orekit(monkeypatch, version=version)
    import orekit_setup
    from org.orekit.bodies import CelestialBodyFactory
    sun = CelestialBodyFactory.getSun()
    srp = orekit_setup.make_srp(sun, _Moon(), 3.92, 1.8)
    assert srp.sun is sun
    assert srp.body == 1737400.0
    assert srp.spacecraft.crossSection == 3.92
    assert srp.spacecraft.cr == 1.8
    assert w.calls_to("SolarRadiationPressure.rejected") == []


def test_make_srp_orekit_12_signature(monkeypatch):
    w = install_fake_orekit(monkeypatch, version=12)
    import orekit_setup
    from org.orekit.bodies import CelestialBodyFactory
    moon = _Moon()
    srp = orekit_setup.make_srp(CelestialBodyFactory.getSun(), moon, 2.0, 1.5)
    assert srp.body is moon.oneAxisEllipsoid
    assert len(w.calls_to("SolarRadiationPressure.rejected")) == 1


def test_context_manager_restores_modules():
    before = sys.modules.get("org.orekit.bodies")
    with fake_orekit() as w:
        from org.orekit.bodies import CelestialBodyFactory
        assert CelestialBodyFactory.getMoon().getName() == "Moon"
        assert w.version == 10
    assert sys.modules.get("org.orekit.bodies") is before


# ---------------------------------------------------------------------------
# Choice of the Orekit wrapper (config.OREKIT_BACKEND)
# ---------------------------------------------------------------------------
def _install(monkeypatch, backends, choice="auto", **kwargs):
    """Fake Orekit with the given wrappers; returns (world, orekit_setup)."""
    monkeypatch.setattr(config, "OREKIT_BACKEND", choice)
    w = install_fake_orekit(monkeypatch, backends=backends, **kwargs)
    import orekit_setup
    return w, orekit_setup


@pytest.mark.parametrize("backends, choice, expected", [
    (("jcc", ), "auto", "jcc"),
    (("jcc", "jpype"), "auto", "jcc"),
    (("jpype", ), "auto", "jpype"),
    (("jcc", "jpype"), "jcc", "jcc"),
    (("jcc", "jpype"), "jpype", "jpype"),
    (("jcc", ), "jcc", "jcc"),
    (("jpype", ), "jpype", "jpype"),
    (("jpype", ), " JPype ", "jpype"),
    (("jcc", ), None, "jcc"),
])
def test_backend_selection(monkeypatch, data_dirs, backends, choice,
                           expected):
    w, setup = _install(monkeypatch, backends, choice)
    assert setup.backend() == expected
    # choosing the wrapper does not start a JVM
    assert w.env is None
    assert w.jvm_started is False


def test_default_backend_is_auto():
    import orekit_setup
    assert config.OREKIT_BACKEND == "auto"
    assert config.OREKIT_BACKEND in orekit_setup.BACKENDS


def test_forced_jcc_without_jcc_raises(monkeypatch, data_dirs):
    w, setup = _install(monkeypatch, ("jpype", ), "jcc")
    with pytest.raises(ImportError, match="JCC package 'orekit'"):
        setup.backend()
    with pytest.raises(ImportError, match="environment.yml"):
        setup.init_orekit()
    assert w.calls_to("orekit_jpype.initVM") == []


def test_forced_jpype_without_jpype_raises(monkeypatch, data_dirs):
    w, setup = _install(monkeypatch, ("jcc", ), "jpype")
    with pytest.raises(ImportError, match="orekit-jpype"):
        setup.backend()
    assert w.calls_to("orekit.initVM") == []


@pytest.mark.parametrize("choice", ["auto", "jcc", "jpype"])
def test_no_wrapper_raises_clear_error(monkeypatch, data_dirs, choice):
    w, setup = _install(monkeypatch, (), choice)
    with pytest.raises(ImportError) as info:
        setup.init_orekit()
    message = str(info.value)
    assert "uv sync" in message or "environment.yml" in message
    if choice == "auto":
        assert "uv sync" in message and "environment.yml" in message
    assert w.calls == []


def test_unknown_backend_raises(monkeypatch, data_dirs):
    _, setup = _install(monkeypatch, ("jcc", ), "py4j")
    with pytest.raises(ValueError, match="OREKIT_BACKEND"):
        setup.backend()


def test_unrelated_orekit_module_is_not_jcc(monkeypatch, data_dirs):
    # a module called "orekit" without the JCC functions is not taken for
    # the JCC package
    import types
    w, setup = _install(monkeypatch, ("jpype", ))
    monkeypatch.setitem(sys.modules, "orekit", types.ModuleType("orekit"))
    assert setup.backend() == "jpype"


def test_backend_chosen_once_per_process(monkeypatch, data_dirs):
    _, setup = _install(monkeypatch, ("jcc", "jpype"))
    assert setup.backend() == "jcc"
    monkeypatch.setattr(config, "OREKIT_BACKEND", "jpype")
    assert setup.backend() == "jcc"
    setup.reset()
    assert setup.backend() == "jpype"


def test_import_with_jpype_does_not_start_jvm(monkeypatch, data_dirs):
    w = install_fake_orekit(monkeypatch, backends=("jpype", ))
    for name in ("orekit_setup", "propagator", "moon", "analysis"):
        monkeypatch.delitem(sys.modules, name, raising=False)
        importlib.import_module(name)
    assert w.calls_to("orekit_jpype.initVM") == []
    assert w.jvm_started is False


# ---------------------------------------------------------------------------
# init_orekit() with orekit-jpype
# ---------------------------------------------------------------------------
@pytest.fixture
def jpype_world(monkeypatch, data_dirs):
    w, setup = _install(monkeypatch, ("jpype", ), version=13)
    setup.reset()
    yield w
    setup.reset()


def test_jpype_heap_cap_from_config(jpype_world, monkeypatch):
    import orekit_setup
    monkeypatch.setattr(config, "JVM_MAX_HEAP", "1536m")
    assert orekit_setup.init_orekit() is None
    calls = jpype_world.calls_to("orekit_jpype.initVM")
    assert len(calls) == 1
    assert calls[0].kwargs == {"vmargs": "-Xmx1536m"}
    assert jpype_world.jvm_options == ["-Xmx1536m"]
    assert orekit_setup.backend() == "jpype"
    # the JCC function is not used
    assert jpype_world.calls_to("orekit.initVM") == []


def test_jpype_explicit_heap(jpype_world):
    import orekit_setup
    orekit_setup.init_orekit(max_heap="512m")
    assert jpype_world.calls_to("orekit_jpype.initVM")[0].kwargs == {
        "vmargs": "-Xmx512m"
    }


@pytest.mark.parametrize("backends, name", [(("jcc", ), "orekit.initVM"),
                                            (("jpype", ),
                                             "orekit_jpype.initVM")])
def test_no_heap_cap_starts_jvm_without_options(monkeypatch, data_dirs,
                                                backends, name):
    w, setup = _install(monkeypatch, backends)
    setup.init_orekit(max_heap="")
    calls = w.calls_to(name)
    assert len(calls) == 1
    assert calls[0].kwargs == {}


def test_jpype_uses_bundled_jdk4py(jpype_world):
    import orekit_setup
    orekit_setup.init_orekit()
    # JAVA_HOME points to the jdk4py runtime when the JVM starts
    assert jpype_world.java_home_at_start == jpype_world.jdk4py_home
    assert os.environ["JAVA_HOME"] == jpype_world.jdk4py_home


def test_jpype_without_jdk4py_keeps_java_home(monkeypatch, data_dirs):
    w, setup = _install(monkeypatch, ("jpype", ), jdk4py=False)
    monkeypatch.setenv("JAVA_HOME", "/synthetic/jdk-21")
    setup.init_orekit()
    assert w.java_home_at_start == "/synthetic/jdk-21"


# a synthetic jlinked Java runtime folder with only a "release" file, as
# jdk4py ships it. The module lists are cut down copies of the real ones
def _java_runtime(folder, modules, version="21.0.2"):
    folder.mkdir()
    (folder / "release").write_text(
        'JAVA_VERSION="%s"\nMODULES="%s"\n' % (version, " ".join(modules)))
    return str(folder)


def test_jpype_uses_jdk4py_runtime_with_zipfs(monkeypatch, data_dirs, tmp_path):
    w, setup = _install(monkeypatch, ("jpype", ), version=13)
    home = _java_runtime(tmp_path / "jdk4py21",
                         ["java.base", "jdk.unsupported", "jdk.zipfs"])
    monkeypatch.setattr(sys.modules["jdk4py"], "JAVA_HOME", home)
    setup.reset()
    setup.init_orekit()
    assert w.java_home_at_start == home


def test_jpype_skips_jdk4py_runtime_without_zipfs(monkeypatch, data_dirs,
                                                  tmp_path):
    # jdk4py 17.0.3 (Python 3.8) has no jdk.zipfs, which JPype needs: the
    # JAVA_HOME of the user must then be kept and not replaced
    w, setup = _install(monkeypatch, ("jpype", ), version=13)
    home = _java_runtime(tmp_path / "jdk4py17",
                         ["java.base", "jdk.security.auth", "jdk.unsupported"],
                         version="17.0.3")
    monkeypatch.setattr(sys.modules["jdk4py"], "JAVA_HOME", home)
    monkeypatch.setenv("JAVA_HOME", "/synthetic/jdk-21")
    setup.reset()
    setup.init_orekit()
    assert w.java_home_at_start == "/synthetic/jdk-21"
    assert os.environ["JAVA_HOME"] == "/synthetic/jdk-21"
    assert len(w.calls_to("orekit_jpype.initVM")) == 1


@pytest.mark.parametrize("release, expected", [
    ('MODULES="java.base jdk.zipfs"\n', True),
    ('JAVA_VERSION="17.0.3"\nMODULES="java.base jdk.unsupported"\n', False),
    # a module whose name only starts with jdk.zipfs does not count
    ('MODULES="java.base jdk.zipfsx"\n', False),
    ('MODULES=java.base jdk.zipfs\n', True),
    # no MODULES line: nothing is known, so the runtime is used
    ('JAVA_VERSION="21"\n', True),
    (None, True),
])
def test_has_zipfs_reads_release_file(tmp_path, release, expected):
    import orekit_setup
    if release is not None:
        (tmp_path / "release").write_text(release)
    assert orekit_setup._has_zipfs(str(tmp_path)) is expected


def test_jpype_init_is_idempotent(jpype_world):
    import orekit_setup
    for _ in range(3):
        orekit_setup.init_orekit()
    assert len(jpype_world.calls_to("orekit_jpype.initVM")) == 1
    assert len(jpype_world.calls_to(
        "orekit_jpype.pyhelpers.setup_orekit_curdir")) == 1
    assert len(jpype_world.calls_to("DirectoryCrawler")) == 1
    # the main thread was attached when the JVM started
    assert jpype_world.calls_to("Thread.attachAsDaemon") == []


def test_jpype_uses_running_jvm(jpype_world):
    # a JVM started by someone else in this process is reused: no options
    # can be given any more, and JAVA_HOME is not changed
    import orekit_setup
    jpype_world.jvm_started = True
    orekit_setup.init_orekit()
    calls = jpype_world.calls_to("orekit_jpype.initVM")
    assert len(calls) == 1
    assert calls[0].kwargs == {}
    assert "JAVA_HOME" not in os.environ
    assert len(jpype_world.calls_to(
        "orekit_jpype.pyhelpers.setup_orekit_curdir")) == 1


@pytest.mark.parametrize("backends, helper", [
    (("jcc", ), "orekit.pyhelpers.setup_orekit_curdir"),
    (("jpype", ), "orekit_jpype.pyhelpers.setup_orekit_curdir"),
])
def test_gravity_folder_added_after_orekit_data_each_backend(
        monkeypatch, data_dirs, backends, helper):
    archive, gravity_dir = data_dirs
    w, setup = _install(monkeypatch, backends)
    # a provider registered before init_orekit() is removed by the helper
    from org.orekit.data import DataContext, DirectoryCrawler
    from java.io import File
    manager = DataContext.getDefault().getDataProvidersManager()
    manager.addProvider(DirectoryCrawler(File("/synthetic/old")))

    setup.init_orekit()

    curdir = w.calls_to(helper)
    assert len(curdir) == 1
    assert curdir[0].args == (str(archive), )
    names = w.call_names()
    assert names.index(helper) < len(names) - 1 - names[::-1].index(
        "DirectoryCrawler")
    providers = w.data_manager.providers
    assert [type(p).__name__ for p in providers] == [
        "ZipJarCrawler", "DirectoryCrawler"
    ]
    assert providers[0].archive.path == str(archive)
    assert providers[1].root.path == str(gravity_dir)


def test_jpype_loads_archive_not_pip_orekitdata(jpype_world):
    import orekit_setup
    orekit_setup.init_orekit()
    call = jpype_world.calls_to("orekit_jpype.pyhelpers.setup_orekit_curdir")
    assert call[0].kwargs == {"from_pip_library": False}
    assert jpype_world.loaded_pip_orekitdata is False


def test_jpype_attach_thread(jpype_world):
    import threading
    import orekit_setup
    with pytest.raises(RuntimeError, match="init_orekit"):
        orekit_setup.attach_thread()
    orekit_setup.init_orekit()

    # the main thread is already attached
    orekit_setup.attach_thread()
    assert jpype_world.attach_count == 0

    # another thread is attached once, as a daemon (as JPype does itself)
    errors = []

    def work():
        try:
            orekit_setup.attach_thread()
            orekit_setup.attach_thread()
            orekit_setup.init_orekit()
        except Exception as error:  # pragma: no cover - reported below
            errors.append(error)

    thread = threading.Thread(target=work)
    thread.start()
    thread.join()
    assert errors == []
    assert jpype_world.attach_count == 1
    assert len(jpype_world.calls_to("Thread.attachAsDaemon")) == 1


def test_jpype_moon_gravity_provider(jpype_world):
    import orekit_setup
    provider = orekit_setup.moon_gravity_provider()
    assert provider.getMaxDegree() == config.GRAVITY_DEGREE
    assert provider.readers[0].supportedNames == config.GRAVITY_FILE_PATTERN
    assert len(jpype_world.calls_to("orekit_jpype.initVM")) == 1


def test_jpype_double_array_passes_java_arrays(jpype_world):
    import jpype
    import orekit_setup
    java_row = jpype.JArray(jpype.JDouble)([1.0, 2.0])
    before = len(jpype_world.calls_to("JArray.create"))
    assert orekit_setup.double_array(java_row) is java_row
    assert len(jpype_world.calls_to("JArray.create")) == before


def test_jpype_double_array_converts_sequences(jpype_world):
    import jpype
    import numpy as np
    import orekit_setup
    result = orekit_setup.double_array(np.array([1, 2.5]))
    assert isinstance(result, jpype.JArray)
    assert result.component is jpype.JDouble
    assert list(result) == [1.0, 2.5]
    assert all(type(v) is float for v in result)


# ---------------------------------------------------------------------------
# integrator_tolerances(): NumericalPropagator.tolerances or ToleranceProvider
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("version", [10, 11, 12])
def test_tolerances_before_orekit_13(monkeypatch, version):
    w = install_fake_orekit(monkeypatch, version=version)
    import orekit_setup
    from org.orekit.orbits import OrbitType
    orbit = object()
    result = orekit_setup.integrator_tolerances(2, orbit, OrbitType.CARTESIAN)
    calls = w.calls_to("NumericalPropagator.tolerances")
    assert len(calls) == 1
    assert calls[0].args == (2.0, orbit, OrbitType.CARTESIAN)
    assert isinstance(calls[0].args[0], float)
    assert result is calls[0].result


@pytest.mark.parametrize("backends", [("jcc", ), ("jpype", )])
def test_tolerances_orekit_13_use_tolerance_provider(monkeypatch, backends):
    w = install_fake_orekit(monkeypatch, version=13, backends=backends)
    import orekit_setup
    from org.orekit.orbits import OrbitType
    orbit = object()
    result = orekit_setup.integrator_tolerances(2, orbit, OrbitType.CARTESIAN)
    # the deprecated method is not used
    assert w.calls_to("NumericalPropagator.tolerances") == []
    calls = w.calls_to("ToleranceProvider.getTolerances")
    assert len(calls) == 1
    assert calls[0].args == (2.0, orbit, OrbitType.CARTESIAN)
    assert result is calls[0].result


def test_context_manager_restores_jpype_modules(monkeypatch):
    monkeypatch.setenv("JAVA_HOME", "/synthetic/jdk")
    before = sys.modules.get("orekit_jpype")
    with fake_orekit(version=13, backends=("jpype", )) as w:
        import orekit_jpype
        assert orekit_jpype.initVM is not None
        assert "JAVA_HOME" not in os.environ
        with pytest.raises(ImportError):
            import orekit  # noqa: F401
        assert w.backends == ("jpype", )
    assert sys.modules.get("orekit_jpype") is before
    assert os.environ["JAVA_HOME"] == "/synthetic/jdk"
