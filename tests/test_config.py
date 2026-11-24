"""Tests of config.py and config.yaml: loading, validation, paths, --config.

Every modified settings file is synthetic: it is written to tmp_path from
the default file with one value changed.
"""
import copy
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
    assert s.simulation.duration == 86400.0 * 14
    assert s.simulation.initial_date == datetime.datetime(
        2021, 1, 1, 23, 30, 0, tzinfo=datetime.timezone.utc)
    assert s.simulation.propagation_chunk_samples == 96
    assert s.simulation.points == 500
    assert s.simulation.min_elevation_deg == 10.0
    assert s.simulation.station_altitude == 0.0
    assert s.moon.flattening == 0.0012
    assert s.delta_v.window_max_fraction == 0.5
    assert (s.satellite.mass, s.satellite.srp_area,
            s.satellite.srp_cr) == (250.0, 3.92, 1.8)
    assert (s.integrator.position_tolerance, s.integrator.min_step,
            s.integrator.max_step) == (1.0, 1.0e-3, 900.0)
    assert (s.events.eclipse_max_check, s.events.eclipse_threshold,
            s.events.eclipse_max_iterations) == (900.0, 1.0e-3, 100)
    assert (s.events.crash_min_check, s.events.crash_threshold) == (1.0,
                                                                    1.0e-3)
    assert (s.gravity.degree, s.gravity.order) == (10, 10)
    assert s.gravity.data_dir == os.path.join(REPO, "data")
    assert s.gravity.file_pattern == r"^grgm1200a_deg10\.gfc$"
    assert s.orekit.data_file == os.path.join(REPO, "orekit-data.zip")
    assert s.orekit.jvm_max_heap == "2048m"
    assert s.constraints.penalty == 1.0e6
    assert (s.constraints.max_satellites, s.constraints.max_gdop,
            s.constraints.max_hdop, s.constraints.max_dv) == (60, 10.0,
                                                              10.0, 1.0)
    assert s.parallel.cpus == 8
    assert s.parallel.max_tasks_per_child is None
    assert s.optimiser.generations_dir == os.path.join(REPO, "generations")
    assert s.results.max_dv == 0.1
    assert s.results.output == os.path.join(REPO, "results", "results.csv")


def test_default_file_has_the_old_optimiser_settings():
    opt = config.read_settings(config.DEFAULT_CONFIG_FILE).optimiser
    assert opt.population_size == 200
    assert (opt.reference_directions.method,
            opt.reference_directions.seed) == ("energy", 1)
    assert opt.bounds.lower() == [5000.0, 0.0, 0.0, 0.0, 3.0, 3.0, 0.0]
    assert opt.bounds.upper() == [50000.0, 0.5, 90.0, 360.0, 10.0, 10.0, 1.0]
    assert opt.integer_margin == 0.5
    assert (opt.crossover.prob, opt.crossover.eta,
            opt.crossover.n_offsprings) == (0.9, 5.0, 2)
    assert (opt.mutation.prob, opt.mutation.eta) == (1.0, 10.0)
    assert (opt.termination.tol, opt.termination.n_skip,
            opt.termination.period) == (1.0e-3, 4, 30)


def test_default_file_has_the_old_post_processing_settings():
    r = config.read_settings(config.DEFAULT_CONFIG_FILE).results
    assert r.first_generation == 6
    assert r.weights == (0.3, 0.3, 0.1, 0.3)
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
    (("gravity", "order"), 12),                      # more than degree
    (("delta_v", "window_max_fraction"), 0.6),       # windows would overlap
    (("optimiser", "bounds", "a"), [50000.0, 5000.0]),
    (("optimiser", "bounds", "e"), [0.0, 1.0]),
    (("optimiser", "bounds", "s"), [0, 10]),
    (("optimiser", "bounds", "s"), [3.5, 10]),
    (("optimiser", "crossover", "prob"), 1.5),
    (("optimiser", "crossover", "n_offsprings"), 3),
    (("optimiser", "reference_directions", "method"), "uniform"),
    (("orekit", "jvm_max_heap"), "lots"),
    (("parallel", "cpus"), 0),
    (("results", "weights"), [0.3, 0.3, 0.4]),
])
def test_bad_value_is_an_error(tmp_path, keys, value):
    with pytest.raises(ValidationError):
        config.read_settings(changed(tmp_path, keys, value))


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
        config.settings.simulation.duration = -1.0
    config.settings.simulation.duration = 3600.0
    assert config.settings.simulation.duration == 3600.0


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
