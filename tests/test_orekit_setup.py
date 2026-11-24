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
