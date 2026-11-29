"""Tests of config.py and config.yaml: loading, validation, paths, --config.

Every modified settings file is synthetic: it is written to tmp_path from
the default file with one value changed.
"""
import copy
import re
import datetime
import os
import subprocess
import sys

import pytest
import yaml
from pydantic import ValidationError

import config

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture
def restore(monkeypatch):
    """Gives back the shared settings and LUNARGNSS_CONFIG after the test."""
    saved = {name: getattr(config.settings, name)
             for name in config.Settings.model_fields}
    monkeypatch.delenv(config.CONFIG_ENV, raising=False)
    yield
    for name, value in saved.items():
        setattr(config.settings, name, value)


def default_data():
    with open(config.DEFAULT_CONFIG_FILE, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def write(tmp_path, data, name="settings.yaml"):
    path = tmp_path / name
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return str(path)


def changed(tmp_path, keys, value):
    """A settings file with data[keys[0]][keys[1]]... = value."""
    data = copy.deepcopy(default_data())
    node = data
    for key in keys[:-1]:
        node = node[key]
    node[keys[-1]] = value
    return write(tmp_path, data)


# ---------------------------------------------------------------------------
# the default file
# ---------------------------------------------------------------------------
def test_default_file_has_the_values_of_the_old_config_py():
    s = config.read_settings(config.DEFAULT_CONFIG_FILE)
    assert s.simulation.step_size == 900.0
    # the file gives days; the code gets seconds
    # two lunar orbits, 2 x 27.321661 days (the original runs used 14)
    assert s.simulation.duration_days == 54.643
    assert s.simulation.duration == 86400.0 * 54.643
    assert s.simulation.initial_date == datetime.datetime(
        2021, 1, 1, 23, 30, 0, tzinfo=datetime.timezone.utc)
    assert s.simulation.propagation_chunk_samples == 96
    assert s.simulation.points == 500
    assert s.simulation.min_elevation_deg == 10.0
    assert s.simulation.station_altitude == 0.0
    assert s.moon.flattening == 0.0012
    assert s.delta_v.harmonics == 2
    # a 12U CubeSat: the largest 12U mass, and one quarter of the surface
    # of a 226.3 x 226.3 x 366.0 mm box (the old satellite was 250 kg and
    # 3.92 m^2, similar to Starlink)
    assert (s.satellite.mass, s.satellite.srp_area,
            s.satellite.srp_cr) == (24.0, 0.1084, 1.8)
    box = (0.2263, 0.2263, 0.366)
    surface = 2 * (box[0] * box[1] + box[0] * box[2] + box[1] * box[2])
    assert s.satellite.srp_area == round(surface / 4, 4)
    assert (s.integrator.position_tolerance, s.integrator.min_step,
            s.integrator.max_step) == (1.0, 1.0e-3, 900.0)
    assert (s.events.eclipse_max_check, s.events.eclipse_threshold,
            s.events.eclipse_max_iterations) == (900.0, 1.0e-3, 100)
    assert (s.events.crash_min_check, s.events.crash_threshold) == (1.0,
                                                                    1.0e-3)
    # degree 20 for the orbits down to a = 3500 km (the original runs: 10)
    assert (s.gravity.degree, s.gravity.order) == (20, 20)
    assert s.gravity.data_dir == os.path.join(REPO, "data")
    assert s.gravity.file_pattern == r"^grgm1200a_deg20\.gfc$"
    assert s.orekit.data_file == os.path.join(REPO, "orekit-data.zip")
    assert s.orekit.jvm_max_heap == "2048m"
    assert s.constraints.penalty == 1.0e6
    # max_hdop is tighter than the old 10, and the delta v limit is a rate
    # in km/s per year (the old 1.0 km/s for 14 days was 26.1 per year)
    assert (s.constraints.max_gdop, s.constraints.max_hdop,
            s.constraints.max_dv_per_year) == (10.0, 4.0, 1.5)
    # the old config.py and the first run had a limit of 60 satellites
    assert s.constraints.max_satellites == 120
    assert s.parallel.cpus == 16
    assert s.parallel.max_tasks_per_child is None
    assert s.parallel.retries == 2
    assert s.parallel.timeout_minutes is None
    assert s.optimiser.generations_dir == os.path.join(REPO, "generations")
    # km/s per year (the old 0.1 km/s for 14 days was 2.61 per year)
    assert s.results.max_dv_per_year == 1.0
    assert s.results.output == os.path.join(REPO, "results", "results.csv")


def test_default_file_has_the_old_optimiser_settings():
    opt = config.read_settings(config.DEFAULT_CONFIG_FILE).optimiser
    assert opt.population_size == 200
    assert (opt.reference_directions.method,
            opt.reference_directions.seed) == ("energy", 1)
    # the old range of a was 5000 to 50000 km, and s and p were 3 to 10.
    # The second run searches lower orbits and up to 144 satellites
    assert opt.bounds.lower() == [3500.0, 0.0, 0.0, 0.0, 3.0, 3.0, 0.0]
    assert opt.bounds.upper() == [22000.0, 0.5, 90.0, 360.0, 12.0, 12.0, 1.0]
    # the first run used the seed 1 (then fixed in main.py)
    assert opt.seed == 2
    assert opt.integer_margin == 0.5
    assert (opt.crossover.prob, opt.crossover.eta,
            opt.crossover.n_offsprings) == (0.9, 5.0, 2)
    assert (opt.mutation.prob, opt.mutation.eta) == (1.0, 10.0)
    # the hypervolume rule (main.HypervolumeTermination), not the old
    # tol 1e-3, n_skip 4, period 30
    t = opt.termination
    assert (t.min_generations, t.window, t.hv_tol, t.max_generations,
            t.max_hours) == (30, 20, 0.005, 300, None)


def test_default_file_has_the_old_post_processing_settings():
    r = config.read_settings(config.DEFAULT_CONFIG_FILE).results
    assert r.first_generation == 6
    # the old weights were (0.3, 0.3, 0.1, 0.3); all objectives now count
    # the same
    assert r.weights == (0.25, 0.25, 0.25, 0.25)
    assert r.theta == 0.5


def test_shared_settings_come_from_the_default_file(restore):
    # no LUNARGNSS_CONFIG in the test environment
    assert config.config_file() == config.DEFAULT_CONFIG_FILE
    assert config.settings.source == config.DEFAULT_CONFIG_FILE


def test_eclipse_checks_are_not_longer_than_the_maximum_step():
    s = config.read_settings(config.DEFAULT_CONFIG_FILE)
    assert s.events.eclipse_max_check <= s.integrator.max_step


# ---------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("keys", [
    ("simulation", "step_sise"),        # spelling error in a known section
    ("optimiser", "bounds", "q"),       # unknown design variable
    ("sattelite",),                     # unknown section
])
def test_unknown_key_is_an_error(tmp_path, keys):
    data = copy.deepcopy(default_data())
    node = data
    for key in keys[:-1]:
        node = node[key]
    node[keys[-1]] = 1.0
    with pytest.raises(ValidationError, match=keys[-1]):
        config.read_settings(write(tmp_path, data))


def test_missing_key_is_an_error(tmp_path):
    data = copy.deepcopy(default_data())
    del data["satellite"]["mass"]
    with pytest.raises(ValidationError, match="mass"):
        config.read_settings(write(tmp_path, data))


@pytest.mark.parametrize("keys, value", [
    (("simulation", "step_size"), -900.0),
    (("simulation", "step_size"), "fast"),
    (("simulation", "points"), 0),
    (("simulation", "step_size"), 1.0e9),            # longer than duration
    (("simulation", "min_elevation_deg"), 95.0),
    (("integrator", "min_step"), 1000.0),            # more than max_step
    (("gravity", "order"), 22),                      # more than degree
    (("delta_v", "harmonics"), -1),
    (("delta_v", "harmonics"), 21),                 # most probably a mistake
    (("delta_v", "harmonics"), 1.5),
    (("optimiser", "bounds", "a"), [50000.0, 5000.0]),
    (("optimiser", "bounds", "e"), [0.0, 1.0]),
    (("optimiser", "bounds", "s"), [0, 10]),
    (("optimiser", "bounds", "s"), [3.5, 10]),
    (("optimiser", "crossover", "prob"), 1.5),
    (("optimiser", "crossover", "n_offsprings"), 3),
    (("optimiser", "reference_directions", "method"), "uniform"),
    (("orekit", "jvm_max_heap"), "lots"),
    (("parallel", "cpus"), 0),
    (("parallel", "retries"), -1),
    (("optimiser", "seed"), -1),
    (("optimiser", "seed"), 1.5),
    (("parallel", "retries"), 1.5),
    (("parallel", "timeout_minutes"), 0),
    (("results", "weights"), [0.3, 0.3, 0.4]),
])
def test_bad_value_is_an_error(tmp_path, keys, value):
    with pytest.raises(ValidationError):
        config.read_settings(changed(tmp_path, keys, value))


def test_settings_without_the_seed_get_the_seed_of_the_first_run(tmp_path):
    # main.py always used the seed 1 before optimiser.seed existed
    data = copy.deepcopy(default_data())
    del data["optimiser"]["seed"]
    assert config.read_settings(
        write(tmp_path, data)).optimiser.seed == 1


def test_settings_without_the_worker_keys_get_the_defaults(tmp_path):
    # the settings.yaml of a run before parallel.retries and
    # parallel.timeout_minutes existed
    data = copy.deepcopy(default_data())
    del data["parallel"]["retries"]
    del data["parallel"]["timeout_minutes"]
    s = config.read_settings(write(tmp_path, data, "old.yaml"))
    assert s.parallel.retries == 2
    assert s.parallel.timeout_minutes is None


def test_file_must_be_a_mapping(tmp_path):
    path = tmp_path / "list.yaml"
    path.write_text("- 1\n- 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        config.read_settings(str(path))


def test_source_is_not_a_setting(tmp_path):
    data = copy.deepcopy(default_data())
    data["source"] = "other.yaml"
    with pytest.raises(ValueError, match="source"):
        config.read_settings(write(tmp_path, data))


def test_assignment_is_checked_too(restore):
    with pytest.raises(ValidationError):
        config.settings.simulation.duration_days = -1.0
    config.settings.simulation.duration_days = 0.5
    assert config.settings.simulation.duration == 43200.0


def test_no_heap_limit(tmp_path):
    s = config.read_settings(changed(tmp_path, ("orekit", "jvm_max_heap"),
                                     None))
    assert s.orekit.jvm_max_heap is None


# ---------------------------------------------------------------------------
# dates and paths
# ---------------------------------------------------------------------------
def test_date_without_time_zone_is_utc(tmp_path):
    s = config.read_settings(changed(
        tmp_path, ("simulation", "initial_date"),
        datetime.datetime(2022, 3, 4, 5, 6, 7)))
    assert s.simulation.initial_date == datetime.datetime(
        2022, 3, 4, 5, 6, 7, tzinfo=datetime.timezone.utc)


def test_date_in_another_time_zone_is_changed_to_utc(tmp_path):
    path = tmp_path / "zone.yaml"
    text = open(config.DEFAULT_CONFIG_FILE, encoding="utf-8").read()
    text = text.replace("initial_date: 2021-01-01T23:30:00Z",
                        "initial_date: 2021-01-02T01:30:00+02:00")
    path.write_text(text, encoding="utf-8")
    s = config.read_settings(str(path))
    assert s.simulation.initial_date == datetime.datetime(
        2021, 1, 1, 23, 30, tzinfo=datetime.timezone.utc)


def test_relative_paths_are_relative_to_the_file(tmp_path):
    folder = tmp_path / "elsewhere"
    folder.mkdir()
    data = copy.deepcopy(default_data())
    data["gravity"]["data_dir"] = "fields"
    data["optimiser"]["generations_dir"] = "../runs"
    data["orekit"]["data_file"] = str(tmp_path / "absolute.zip")
    s = config.read_settings(write(folder, data))
    assert s.gravity.data_dir == str(folder / "fields")
    assert s.optimiser.generations_dir == str(tmp_path / "runs")
    # an absolute path is kept
    assert s.orekit.data_file == str(tmp_path / "absolute.zip")
    assert s.source == str(folder / "settings.yaml")


# ---------------------------------------------------------------------------
# load() and the environment variable
# ---------------------------------------------------------------------------
def test_load_changes_the_shared_object_in_place(tmp_path, restore):
    from config import settings
    import analysis
    path = changed(tmp_path, ("simulation", "points"), 42)
    result = config.load(path)
    assert result is settings is config.settings
    # every module that imported the object sees the new value
    assert settings.simulation.points == 42
    assert analysis.settings.simulation.points == 42
    assert settings.source == path
    # worker processes started later read the same file
    assert os.environ[config.CONFIG_ENV] == path


def test_environment_variable_selects_the_file_at_import(tmp_path):
    path = changed(tmp_path, ("parallel", "cpus"), 3)
    env = dict(os.environ, **{config.CONFIG_ENV: path})
    code = ("import config; print(config.settings.parallel.cpus, "
            "config.settings.source)")
    output = subprocess.check_output([sys.executable, "-c", code], cwd=REPO,
                                     env=env, text=True)
    assert output.split() == ["3", path]


def test_bad_file_stops_the_import(tmp_path):
    path = changed(tmp_path, ("parallel", "cpus"), -1)
    env = dict(os.environ, **{config.CONFIG_ENV: path})
    run = subprocess.run([sys.executable, "-c", "import config"], cwd=REPO,
                         env=env, capture_output=True, text=True)
    assert run.returncode != 0
    assert "ValidationError" in run.stderr and "cpus" in run.stderr


# ---------------------------------------------------------------------------
# the settings stored with a run: dump_settings, diff_settings
# ---------------------------------------------------------------------------
def same_values(a, b):
    """True if two Settings objects have the same values (not source)."""
    return a.model_copy(update={"source": b.source}) == b


def unusual_settings(tmp_path):
    """Synthetic settings with a date that has microseconds and another
    time zone, relative paths, None values, an infinite limit and floats
    that have no short decimal form."""
    data = copy.deepcopy(default_data())
    data["simulation"]["initial_date"] = "2023-06-07T08:09:10.123456+05:30"
    data["simulation"]["step_size"] = 0.1 + 0.2
    data["moon"]["flattening"] = 1.0 / 3.0
    data["integrator"]["min_step"] = 1.0e-20
    data["constraints"]["max_gdop"] = float("inf")
    data["orekit"]["jvm_max_heap"] = None
    data["parallel"]["max_tasks_per_child"] = None
    data["gravity"]["data_dir"] = "fields with space"
    data["optimiser"]["generations_dir"] = "../runs"
    data["optimiser"]["bounds"]["s"] = [4, 4]
    data["results"]["weights"] = [0.1, 0.2, 0.3, 0.4]
    folder = tmp_path / "source"
    folder.mkdir()
    return config.read_settings(write(folder, data, "custom.yaml"))


def test_dumped_settings_read_back_equal(tmp_path):
    original = unusual_settings(tmp_path)
    path = config.dump_settings(original, str(tmp_path / "settings.yaml"))
    assert path == str(tmp_path / "settings.yaml")
    again = config.read_settings(path)
    assert same_values(again, original)
    assert config.diff_settings(original, again) == []
    assert again.source == path
    # the values that the round trip could change
    assert again.simulation.initial_date == datetime.datetime(
        2023, 6, 7, 2, 39, 10, 123456, tzinfo=datetime.timezone.utc)
    assert again.simulation.step_size == 0.1 + 0.2
    assert again.moon.flattening == 1.0 / 3.0
    assert again.integrator.min_step == 1.0e-20
    assert again.constraints.max_gdop == float("inf")
    assert again.orekit.jvm_max_heap is None
    assert again.parallel.max_tasks_per_child is None
    assert again.optimiser.bounds.s == (4, 4)
    assert again.results.weights == (0.1, 0.2, 0.3, 0.4)
    assert again.gravity.data_dir == str(tmp_path / "source" /
                                         "fields with space")
    assert again.optimiser.generations_dir == str(tmp_path / "runs")


def test_dumped_default_settings_read_back_equal(tmp_path):
    original = config.read_settings(config.DEFAULT_CONFIG_FILE)
    again = config.read_settings(config.dump_settings(
        original, str(tmp_path / "settings.yaml")))
    assert same_values(again, original)


def test_dumped_file_does_not_depend_on_its_folder(tmp_path):
    # the paths are written absolute, so a moved file gives the same paths
    original = unusual_settings(tmp_path)
    path = config.dump_settings(original, str(tmp_path / "settings.yaml"))
    moved = tmp_path / "a" / "b"
    moved.mkdir(parents=True)
    os.replace(path, str(moved / "settings.yaml"))
    again = config.read_settings(str(moved / "settings.yaml"))
    assert same_values(again, original)


def test_dumped_file_has_the_version_and_the_source(tmp_path):
    original = unusual_settings(tmp_path)
    path = config.dump_settings(original, str(tmp_path / "settings.yaml"))
    text = open(path, encoding="utf-8").read()
    assert "# source: %s\n" % original.source in text
    data = yaml.safe_load(text)
    assert data["schema_version"] == config.SCHEMA_VERSION == 7
    assert "source" not in data
    # the sections are in the order of config.yaml, and each range is on
    # one line
    assert list(data)[1:] == list(default_data())
    assert "  a: [3500.0, 22000.0]\n" in text
    # no temporary file is left
    assert sorted(os.listdir(str(tmp_path))) == ["settings.yaml", "source"]


def test_dump_replaces_an_old_file(tmp_path):
    path = tmp_path / "settings.yaml"
    path.write_text("old: text\n", encoding="utf-8")
    original = unusual_settings(tmp_path)
    config.dump_settings(original, str(path))
    assert same_values(config.read_settings(str(path)), original)


def test_schema_version_is_checked(tmp_path):
    data = copy.deepcopy(default_data())
    data["schema_version"] = 7
    assert config.read_settings(write(tmp_path, data)).moon.flattening == (
        0.0012)
    # version 3 has the delta v per year without the common node turn and
    # the phase drift, and version 4 has the delta v from the window means,
    # not from the fit over all the samples: a run of them must not resume
    # with the new delta v. A version from a later program is not read
    # either
    for version in (3, 4, 8):
        data["schema_version"] = version
        with pytest.raises(ValueError,
                           match="schema_version %d" % version) as error:
            config.read_settings(write(tmp_path, data))
        assert not isinstance(error.value, config.OldDeltaVError)


def old_run_settings(tmp_path, version):
    """A synthetic stored settings file of an older version: the old
    limit keys in km/s for one run, as main.py wrote them."""
    data = copy.deepcopy(default_data())
    data["constraints"]["max_dv"] = 1.0
    del data["constraints"]["max_dv_per_year"]
    data["results"]["max_dv"] = 0.1
    del data["results"]["max_dv_per_year"]
    data = {"schema_version": version, **data}
    return write(tmp_path, data)


@pytest.mark.parametrize("version", [1, 2])
def test_old_delta_v_schema_is_refused(tmp_path, version):
    # versions 1 and 2 have the delta v in km/s for one run. Their
    # generations cannot be compared with a delta v in km/s per year, so
    # such a run must be started again
    with pytest.raises(config.OldDeltaVError) as error:
        config.read_settings(old_run_settings(tmp_path, version))
    text = str(error.value)
    assert "schema_version %d" % version in text
    assert "delta v definition changed" in text
    assert "km/s per run to km/s per year" in text
    assert "Start the run again" in text
    # it is a ValueError, as the other errors of a bad settings file
    assert isinstance(error.value, ValueError)


@pytest.mark.parametrize("version", [1, 2])
def test_check_run_dv_unit_refuses_an_old_run(tmp_path, version):
    # only the version is read: the old keys do not give another error
    with pytest.raises(config.OldDeltaVError,
                       match="km/s per run to km/s per year"):
        config.check_run_dv_unit(old_run_settings(tmp_path, version))


def test_check_run_dv_unit_accepts_a_current_run(tmp_path):
    data = copy.deepcopy(default_data())
    config.check_run_dv_unit(write(tmp_path, data))
    data["schema_version"] = config.SCHEMA_VERSION
    config.check_run_dv_unit(write(tmp_path, data))


@pytest.mark.parametrize("section", ["constraints", "results"])
def test_old_delta_v_key_names_the_new_key(tmp_path, section):
    # a file of the current version with the old key name: pydantic
    # refuses it with a message that names the old and the new key
    data = copy.deepcopy(default_data())
    data[section]["max_dv"] = data[section].pop("max_dv_per_year")
    with pytest.raises(ValidationError) as error:
        config.read_settings(write(tmp_path, data))
    text = str(error.value)
    assert "%s.max_dv is no longer a setting" % section in text
    assert "%s.max_dv_per_year" % section in text
    assert "km/s per year" in text


@pytest.mark.parametrize("section", ["constraints", "results"])
def test_old_delta_v_key_with_the_new_key_is_refused_too(tmp_path, section):
    data = copy.deepcopy(default_data())
    data[section]["max_dv"] = 1.0
    with pytest.raises(ValidationError, match="max_dv is no longer"):
        config.read_settings(write(tmp_path, data))


@pytest.mark.parametrize("section", ["constraints", "results"])
def test_delta_v_limit_must_be_positive(tmp_path, section):
    with pytest.raises(ValidationError, match="max_dv_per_year"):
        config.read_settings(changed(tmp_path, (section, "max_dv_per_year"),
                                     0.0))


def test_window_max_fraction_names_the_new_key(tmp_path):
    # a file with the key of version 4: pydantic refuses it with a message
    # that names the new key
    data = copy.deepcopy(default_data())
    data["delta_v"]["window_max_fraction"] = 0.5
    with pytest.raises(ValidationError) as error:
        config.read_settings(write(tmp_path, data))
    text = str(error.value)
    assert "delta_v.window_max_fraction is no longer a setting" in text
    assert "delta_v.harmonics" in text


def test_config_yaml_gives_the_reason_for_the_delta_v_limits():
    # the limits come from the delta v of a run of 200 designs; the text
    # gives the percentiles and the old limits as a rate per year
    text = open(config.DEFAULT_CONFIG_FILE, encoding="utf-8").read()
    assert "0.42 / 0.77 / 1.63 /" in text
    assert "26.1 km/s per year" in text
    s = config.read_settings(config.DEFAULT_CONFIG_FILE)
    # the results filter is deliberately tighter than the constraint
    assert s.results.max_dv_per_year < s.constraints.max_dv_per_year


def test_diff_of_equal_settings_is_empty(tmp_path):
    a = config.read_settings(config.DEFAULT_CONFIG_FILE)
    b = config.read_settings(config.DEFAULT_CONFIG_FILE)
    b.source = str(tmp_path / "other.yaml")
    # the source is not a setting
    assert config.diff_settings(a, b) == []


def test_diff_gives_each_changed_key_in_field_order():
    a = config.read_settings(config.DEFAULT_CONFIG_FILE)
    b = a.model_copy(deep=True)
    b.results.theta = 2.0
    b.simulation.duration_days = 0.5
    b.optimiser.bounds.a = (6000.0, 22000.0)
    b.optimiser.termination.window = 10
    b.orekit.jvm_max_heap = None
    assert config.diff_settings(a, b) == [
        ("simulation.duration_days", 54.643, 0.5),
        ("orekit.jvm_max_heap", "2048m", None),
        ("optimiser.bounds.a", (3500.0, 22000.0), (6000.0, 22000.0)),
        ("optimiser.termination.window", 20, 10),
        ("results.theta", 0.5, 2.0),
    ]
    # the other direction gives the same keys with the values swapped
    assert config.diff_settings(b, a) == [
        (key, new, old) for key, old, new in config.diff_settings(a, b)]


def test_flat_settings_has_every_key_once():
    flat = config.flat_settings(config.settings)
    assert flat["optimiser.reference_directions.method"] == "energy"
    assert flat["optimiser.bounds.s"] == (3, 12)
    assert "source" not in flat
    assert len(flat) == len(set(flat))
    assert list(flat)[0] == "simulation.step_size"


def test_format_differences():
    date = datetime.datetime(2021, 1, 1, tzinfo=datetime.timezone.utc)
    lines = config.format_differences(
        [("simulation.initial_date", date, date + datetime.timedelta(1)),
         ("orekit.jvm_max_heap", "2048m", None)], "in the run", "in the file")
    assert lines == [
        "simulation.initial_date: 2021-01-01T00:00:00+00:00 in the run, "
        "2021-01-02T00:00:00+00:00 in the file",
        "orekit.jvm_max_heap: '2048m' in the run, None in the file"]


# conftest.shared_settings_restored(), which the autouse fixture
# _restore_shared_settings runs around every test
def test_shared_settings_are_restored(tmp_path):
    from conftest import shared_settings_restored
    before = config.settings.model_copy(deep=True)
    flattening = config.settings.moon.flattening
    with shared_settings_restored():
        config.load(changed(tmp_path, ("simulation", "points"),
                            config.settings.simulation.points + 7))
        assert config.settings.source != before.source
        # a value set directly in a section is put back too
        config.settings.moon.flattening = flattening + 0.5
    assert config.diff_settings(before, config.settings) == []
    assert config.settings.source == before.source
    assert config.settings.moon.flattening == flattening


# ---------------------------------------------------------------------------
# simulation.duration_days and constraints.max_coverage_gap
# ---------------------------------------------------------------------------
# with step_size 900 s, two steps are 1800 s = 1 / 48 day
@pytest.mark.parametrize("days", [900.0 / 86400.0, 1799.9 / 86400.0])
def test_duration_must_be_at_least_two_steps(tmp_path, days):
    with pytest.raises(ValidationError, match="2 \\* step_size"):
        config.read_settings(changed(tmp_path,
                                     ("simulation", "duration_days"), days))


@pytest.mark.parametrize("days, seconds", [(1.0 / 48.0, 1800.0),
                                           (14.0, 1209600.0),
                                           (28.0, 2419200.0)])
def test_duration_in_days_is_converted_to_seconds(tmp_path, days, seconds):
    s = config.read_settings(changed(tmp_path,
                                     ("simulation", "duration_days"), days))
    assert s.simulation.duration_days == days
    assert s.simulation.duration == seconds


def test_duration_is_checked_on_assignment():
    # on a private copy: pydantic runs the check after it has set the
    # value, so a refused value stays in the object
    s = config.read_settings(config.DEFAULT_CONFIG_FILE)
    with pytest.raises(ValidationError, match="2 \\* step_size"):
        s.simulation.duration_days = 1.5 * s.simulation.step_size / 86400.0


def test_duration_in_seconds_names_the_new_key(tmp_path):
    with pytest.raises(ValidationError) as error:
        config.read_settings(changed(tmp_path, ("simulation", "duration"),
                                     1209600.0))
    assert "simulation.duration_days" in str(error.value)


def test_version_5_file_is_converted_to_days(tmp_path):
    # a stored settings file of version 5 has the duration in seconds and
    # the old termination keys; the objectives are the same, so it is
    # converted (5 -> 6 -> 7) and the run resumes
    data = copy.deepcopy(default_data())
    data["schema_version"] = 5
    del data["simulation"]["duration_days"]
    data["simulation"]["duration"] = 1209600.0
    data["optimiser"]["termination"] = OLD_TERMINATION
    s = config.read_settings(write(tmp_path, data))
    assert s.simulation.duration_days == 14.0
    assert s.simulation.duration == 1209600.0
    assert s.optimiser.termination.model_dump() == (
        config.TERMINATION_DEFAULTS)
    # a dump of it is a version 7 file in days, with the new rule
    path = config.dump_settings(s, str(tmp_path / "again.yaml"))
    again = yaml.safe_load(open(path, encoding="utf-8"))
    assert again["schema_version"] == 7
    assert again["simulation"]["duration_days"] == 14.0
    assert "duration" not in again["simulation"]
    assert again["optimiser"]["termination"] == config.TERMINATION_DEFAULTS


# ---------------------------------------------------------------------------
# optimiser.termination (the hypervolume rule, schema version 7)
# ---------------------------------------------------------------------------
# the termination section of a stored settings file of version 6 or older
OLD_TERMINATION = {"tol": 1.0e-3, "n_skip": 4, "period": 30}


def test_termination_defaults_without_the_keys(tmp_path):
    data = copy.deepcopy(default_data())
    data["optimiser"]["termination"] = {}
    t = config.read_settings(write(tmp_path, data)).optimiser.termination
    assert t.model_dump() == config.TERMINATION_DEFAULTS == {
        "min_generations": 30, "window": 20, "hv_tol": 0.005,
        "max_generations": 300, "max_hours": None}


@pytest.mark.parametrize("key", ["tol", "n_skip", "period"])
def test_old_termination_keys_name_the_new_keys(tmp_path, key):
    data = copy.deepcopy(default_data())
    data["optimiser"]["termination"][key] = OLD_TERMINATION[key]
    with pytest.raises(ValidationError) as error:
        config.read_settings(write(tmp_path, data))
    text = str(error.value)
    assert "optimiser.termination.%s" % key in text
    for new in ("min_generations", "window", "hv_tol", "max_generations",
                "max_hours"):
        assert new in text


@pytest.mark.parametrize("key, value", [
    ("min_generations", 0), ("window", 0), ("hv_tol", -0.001),
    ("max_generations", 0), ("max_hours", 0.0), ("max_hours", -1.0),
    ("window", 2.5), ("max_hours", "soon")])
def test_bad_termination_value_is_an_error(tmp_path, key, value):
    with pytest.raises(ValidationError, match=key):
        config.read_settings(changed(
            tmp_path, ("optimiser", "termination", key), value))


@pytest.mark.parametrize("key, value", [
    ("hv_tol", 0.0), ("max_hours", 0.25), ("max_hours", 48),
    ("min_generations", 300), ("window", 1)])
def test_good_termination_value_is_accepted(tmp_path, key, value):
    t = config.read_settings(changed(
        tmp_path, ("optimiser", "termination", key), value)).optimiser.termination
    assert getattr(t, key) == value


def test_min_generations_must_not_be_above_max_generations(tmp_path):
    data = copy.deepcopy(default_data())
    data["optimiser"]["termination"].update(min_generations=31,
                                            max_generations=30)
    with pytest.raises(ValidationError, match="min_generations"):
        config.read_settings(write(tmp_path, data))


def test_version_6_file_is_converted_to_the_hypervolume_rule(tmp_path):
    # a stored settings file of version 6 has tol, n_skip and period. The
    # objectives are the same, so the old keys are removed and the new
    # keys get the defaults
    data = copy.deepcopy(default_data())
    data["schema_version"] = 6
    data["optimiser"]["termination"] = dict(OLD_TERMINATION)
    s = config.read_settings(write(tmp_path, data))
    assert s.optimiser.termination.model_dump() == (
        config.TERMINATION_DEFAULTS)
    # the other values are those of the file (the relative paths are
    # relative to the folder of each file, so they differ)
    expected = config.read_settings(config.DEFAULT_CONFIG_FILE)
    paths = {"gravity.data_dir", "orekit.data_file",
             "optimiser.generations_dir", "results.output"}
    assert [key for key, _, _ in config.diff_settings(expected, s)
            if key not in paths] == []
    # a version 6 file without the old keys gets the defaults too
    data["optimiser"]["termination"] = {}
    s = config.read_settings(write(tmp_path, data))
    assert s.optimiser.termination.model_dump() == (
        config.TERMINATION_DEFAULTS)


def test_version_7_file_with_the_old_keys_is_refused(tmp_path):
    # only a file of version 6 or older is converted
    data = copy.deepcopy(default_data())
    data["schema_version"] = 7
    data["optimiser"]["termination"] = dict(OLD_TERMINATION)
    with pytest.raises(ValidationError, match="hv_tol"):
        config.read_settings(write(tmp_path, data))


def test_config_yaml_and_readme_document_the_termination():
    text = open(config.DEFAULT_CONFIG_FILE, encoding="utf-8").read()
    for line in ("min_generations: 30", "window: 20", "hv_tol: 0.005",
                 "max_generations: 300", "max_hours: null"):
        assert line in text
    assert "progress.jsonl" in text
    assert "almost never stopped" in text
    assert "again on --resume" in text
    assert not re.search(r"^\s+(tol|n_skip|period):", text, re.MULTILINE)
    readme = open(os.path.join(REPO, "README"), encoding="utf-8").read()
    assert "When the run stops" in readme
    assert "progress.jsonl" in readme
    assert "HypervolumeTermination" in readme
    assert "Version 7" in readme
    assert "window fills again" in readme


def test_config_yaml_documents_duration_and_coverage_gap():
    text = open(config.DEFAULT_CONFIG_FILE, encoding="utf-8").read()
    assert "duration_days: 54.643" in text and "DAYS" in text
    assert "2 * step_size" in text
    assert "max_coverage_gap: null" in text
    assert "problem definition" in text
    readme = open(os.path.join(REPO, "README"), encoding="utf-8").read()
    assert "Coverage gaps" in readme and "max_coverage_gap" in readme
    assert "simulation.duration_days" in readme
    assert "Every design is simulated" in readme


def test_coverage_gap_is_null_by_default():
    s = config.read_settings(config.DEFAULT_CONFIG_FILE)
    assert s.constraints.max_coverage_gap is None


def test_settings_without_coverage_gap_read_as_null(tmp_path):
    # a settings.yaml stored before max_coverage_gap was added has no
    # such key
    data = copy.deepcopy(default_data())
    del data["constraints"]["max_coverage_gap"]
    s = config.read_settings(write(tmp_path, data))
    assert s.constraints.max_coverage_gap is None


@pytest.mark.parametrize("value", [0.0, 0.01, 0.5, 0.999])
def test_coverage_gap_fraction_is_accepted(tmp_path, value):
    s = config.read_settings(changed(
        tmp_path, ("constraints", "max_coverage_gap"), value))
    assert s.constraints.max_coverage_gap == value


@pytest.mark.parametrize("value", [-0.01, 1.0, 2.0, "some"])
def test_bad_coverage_gap_is_an_error(tmp_path, value):
    with pytest.raises(ValidationError, match="max_coverage_gap"):
        config.read_settings(changed(
            tmp_path, ("constraints", "max_coverage_gap"), value))


@pytest.mark.parametrize("value", [None, 0.0, 0.1 + 0.2])
def test_coverage_gap_is_stored_with_the_run(tmp_path, value):
    s = config.read_settings(changed(
        tmp_path, ("constraints", "max_coverage_gap"), value))
    path = config.dump_settings(s, str(tmp_path / "stored.yaml"))
    again = config.read_settings(path)
    assert again.constraints.max_coverage_gap == value
    assert config.diff_settings(s, again) == []


# ---------------------------------------------------------------------------
# constraints.max_satellites: null is no limit
# ---------------------------------------------------------------------------
def test_satellite_limit_is_optional(tmp_path):
    data = copy.deepcopy(default_data())
    data["constraints"]["max_satellites"] = 60
    assert config.read_settings(
        write(tmp_path, data)).constraints.max_satellites == 60
    data["constraints"]["max_satellites"] = None
    assert config.read_settings(
        write(tmp_path, data)).constraints.max_satellites is None
    # a stored settings file of a run without the key has no limit
    del data["constraints"]["max_satellites"]
    assert config.read_settings(
        write(tmp_path, data)).constraints.max_satellites is None


@pytest.mark.parametrize("value", [0, -4, 2.5])
def test_satellite_limit_must_be_a_positive_whole_number(tmp_path, value):
    data = copy.deepcopy(default_data())
    data["constraints"]["max_satellites"] = value
    with pytest.raises(ValidationError, match="max_satellites"):
        config.read_settings(write(tmp_path, data))


# ---------------------------------------------------------------------------
# constraints.max_apoapsis
# ---------------------------------------------------------------------------
def test_apoapsis_limit_is_optional(tmp_path):
    data = copy.deepcopy(default_data())
    assert config.read_settings(
        write(tmp_path, data)).constraints.max_apoapsis == 30000.0
    data["constraints"]["max_apoapsis"] = None
    assert config.read_settings(
        write(tmp_path, data)).constraints.max_apoapsis is None
    # a stored settings file of a run without the key has no limit
    del data["constraints"]["max_apoapsis"]
    assert config.read_settings(
        write(tmp_path, data)).constraints.max_apoapsis is None


@pytest.mark.parametrize("value", [0.0, -1.0, 1737.4, "far"])
def test_apoapsis_limit_must_be_above_the_moon(tmp_path, value):
    data = copy.deepcopy(default_data())
    data["constraints"]["max_apoapsis"] = value
    with pytest.raises(ValidationError, match="max_apoapsis"):
        config.read_settings(write(tmp_path, data))


def test_srp_switch(tmp_path):
    data = copy.deepcopy(default_data())
    assert config.read_settings(write(tmp_path, data)).satellite.srp is True
    data["satellite"]["srp"] = False
    assert config.read_settings(write(tmp_path, data)).satellite.srp is False
    # a stored settings file without the key has the pressure, as before
    del data["satellite"]["srp"]
    assert config.read_settings(write(tmp_path, data)).satellite.srp is True
