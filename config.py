"""Settings shared by the simulation, the optimiser and the post-processing.

The values are in config.yaml (in this folder), not in the code. This module
reads that file once, when Python first imports it, and checks every value
with the pydantic models below. An unknown key, a wrong type or a value out
of range raises a pydantic ValidationError that names the setting.

Every module uses the one shared object:

    from config import settings
    settings.simulation.step_size

To read another file, set the environment variable LUNARGNSS_CONFIG to its
path before Python starts, or call load(path) (main.py and dataPrep.py do
this for --config). load() changes `settings` in place, so every module
that has imported it sees the new values, and it sets LUNARGNSS_CONFIG, so
the worker processes that start later read the same file.

A relative path in the file is relative to the folder of that file.

main.py stores the settings of each run in <generations dir>/settings.yaml
(dump_settings), and a resumed run reads them from there. diff_settings
gives the differences between two Settings objects, key by key.
"""
import datetime
import os
from typing import Annotated, Literal, Optional

import yaml
from pydantic import (AfterValidator, BaseModel, ConfigDict, Field,
                      ValidationInfo, field_validator, model_validator)

# location of this repository
REPO_DIR = os.path.dirname(os.path.abspath(__file__))
# the settings file that is read when LUNARGNSS_CONFIG is not set
DEFAULT_CONFIG_FILE = os.path.join(REPO_DIR, "config.yaml")
# environment variable with the path of another settings file
CONFIG_ENV = "LUNARGNSS_CONFIG"
# name of the file in which main.py stores the settings of a run, in the
# folder of its generation files
RUN_SETTINGS_FILE = "settings.yaml"
# version of a stored settings file (the key schema_version). It changes
# when the layout of the file changes, or when the same settings give
# other objective values, so that a stored run does not resume with
# objectives that it cannot compare with its earlier generations.
#   1  the first stored settings
#   2  the delta v also counts the turn of the line of apsides (dv.py)
#   3  the delta v is a rate in km/s per year, not the total for one run,
#      and the limits are constraints.max_dv_per_year and
#      results.max_dv_per_year
#   4  the delta v does not count a turn of all the orbits together about
#      the lunar pole, and it counts the phase drift of each satellite
#      relative to the others (dv.py)
#   5  the delta v takes the drift of the elements from a least-squares
#      fit over all the samples, not from the means of a start and an end
#      window (dv.py); delta_v.window_max_fraction is replaced by
#      delta_v.harmonics
#   6  simulation.duration (seconds) is simulation.duration_days (days).
#      The objectives are the same, so a version 5 file is converted when
#      it is read (see _from_version_5)
#   7  optimiser.termination has the hypervolume rule (min_generations,
#      window, hv_tol, max_generations, max_hours) in place of tol, n_skip
#      and period. The objectives are the same, so a version 6 file is
#      converted when it is read (see _from_version_6)
# A settings file without the key (config.yaml) is read as this version
SCHEMA_VERSION = 7
# seconds in one day: simulation.duration_days is converted to seconds
SECONDS_PER_DAY = 86400.0
# the first version with the delta v in km/s per year. An older stored
# run has the delta v in km/s for the run, so its generations cannot be
# compared with the new values (see read_settings)
FIRST_DV_PER_YEAR_VERSION = 3


# a stored settings file of a version before FIRST_DV_PER_YEAR_VERSION: its
# run has the delta v in km/s for the run, not in km/s per year.
# main.py --resume and dataPrep.py stop with this error (read_settings)
class OldDeltaVError(ValueError):
    pass


Positive = Annotated[float, Field(gt=0)]
NonNegativeInt = Annotated[int, Field(ge=0)]
NonNegative = Annotated[float, Field(ge=0)]
PositiveInt = Annotated[int, Field(gt=0)]
Probability = Annotated[float, Field(ge=0, le=1)]


class _Section(BaseModel):
    # extra="forbid": a key with a spelling error is an error, not ignored.
    # validate_assignment: a value set later (for example by a test) is
    # checked too
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


# makes a relative path absolute, relative to the folder of the settings
# file. The folder comes from the validation context (see read_settings);
# without it (a value set after loading) the path is kept as it is
def _resolve(path, info: ValidationInfo):
    base = (info.context or {}).get("base_dir")
    if base and not os.path.isabs(path):
        path = os.path.normpath(os.path.join(base, path))
    return path


# a path in the settings file (see _resolve)
Path = Annotated[str, AfterValidator(_resolve)]


class Simulation(_Section):
    # simulation.duration (seconds) is now simulation.duration_days
    @model_validator(mode="before")
    @classmethod
    def _renamed(cls, data):
        if isinstance(data, dict) and "duration" in data:
            raise ValueError(
                "simulation.duration (seconds) is no longer a setting. Use "
                "simulation.duration_days (days) instead: for example 14 "
                "for 1209600 seconds")
        return data

    step_size: Positive
    # simulated time of each design, in days. The code uses the property
    # duration (seconds)
    duration_days: Positive
    initial_date: datetime.datetime
    propagation_chunk_samples: PositiveInt
    points: PositiveInt
    min_elevation_deg: Annotated[float, Field(ge=-90, le=90)]
    station_altitude: float

    # the start date is in UTC: a date without a time zone is taken as UTC,
    # and a date with another time zone is converted to UTC
    @field_validator("initial_date")
    @classmethod
    def _utc(cls, value):
        if value.tzinfo is None:
            return value.replace(tzinfo=datetime.timezone.utc)
        return value.astimezone(datetime.timezone.utc)

    # the delta v needs at least two sample times (it compares the mean
    # elements at the start with those at the end), and the sample times
    # are 0, step_size, ... below duration: so duration must be at least
    # two steps
    @model_validator(mode="after")
    def _at_least_two_steps(self):
        if self.duration < 2.0 * self.step_size:
            raise ValueError("duration_days must be at least 2 * step_size "
                             "(%r days), so that the run has at least two "
                             "sample times" %
                             (2.0 * self.step_size / SECONDS_PER_DAY, ))
        return self

    # the simulated time of each design in seconds, from duration_days
    @property
    def duration(self):
        return self.duration_days * SECONDS_PER_DAY


class Moon(_Section):
    flattening: Annotated[float, Field(ge=0, lt=1)]


class DeltaV(_Section):
    @model_validator(mode="before")
    @classmethod
    def _removed(cls, data):
        if isinstance(data, dict) and "window_max_fraction" in data:
            raise ValueError(
                "delta_v.window_max_fraction is no longer a setting: the "
                "delta v now fits the elements over all the samples, "
                "without averaging windows. Use delta_v.harmonics instead "
                "(the number of harmonics of the orbital period in the fit, "
                "2 by default)")
        return data

    # number of harmonics of the orbital period in the least-squares fit
    # of the elements (dv.secular_ends). 0 fits only the constant, the
    # drift and the half-month term of the Earth. A harmonic that the
    # samples cannot resolve is not used, so a large value gives no error,
    # but more than 20 is most probably a mistake
    harmonics: Annotated[int, Field(ge=0, le=20)]


class Satellite(_Section):
    mass: Positive
    # True: the force models include the solar radiation pressure. False:
    # no solar radiation pressure (srp_area and srp_cr are not used). A
    # stored settings file without the key has the pressure, as before
    srp: bool = True
    srp_area: NonNegative
    srp_cr: NonNegative


class Integrator(_Section):
    position_tolerance: Positive
    min_step: Positive
    max_step: Positive

    @model_validator(mode="after")
    def _steps(self):
        if self.min_step > self.max_step:
            raise ValueError("min_step must not be larger than max_step")
        return self


class Events(_Section):
    eclipse_max_check: Positive
    eclipse_threshold: Positive
    eclipse_max_iterations: PositiveInt
    crash_min_check: Positive
    crash_threshold: Positive


class Gravity(_Section):
    degree: Annotated[int, Field(ge=0)]
    order: Annotated[int, Field(ge=0)]
    data_dir: Path
    file_pattern: str

    @model_validator(mode="after")
    def _order(self):
        if self.order > self.degree:
            raise ValueError("order must not be larger than degree")
        return self


class Orekit(_Section):
    data_file: Path
    # for example "2048m"; None (null in the file) for no heap limit
    jvm_max_heap: Optional[Annotated[str, Field(pattern=r"^\d+[kKmMgG]?$")]]


# keys that have a new name. A file with the old name gets an error that
# gives the new name and the new unit, not only "extra inputs are not
# permitted". max_dv was the delta v for one run in km/s;
# max_dv_per_year is a rate in km/s per year (dv.station_keeping_dv)
_RENAMED_DV_KEY = ("max_dv", "max_dv_per_year")


def _reject_old_dv_key(section, data):
    old, new = _RENAMED_DV_KEY
    if isinstance(data, dict) and old in data:
        raise ValueError(
            "%s.%s is no longer a setting: the delta v is now a rate in "
            "km/s per year. Use %s.%s (km/s per year) instead; a limit of "
            "X km/s for a 14-day run is about X * 365.25 / 14 km/s per year"
            % (section, old, section, new))
    return data


class Constraints(_Section):
    @model_validator(mode="before")
    @classmethod
    def _renamed(cls, data):
        return _reject_old_dv_key("constraints", data)

    penalty: Positive
    # None (null in the file): no limit on the number of satellites, so a
    # design with any number can be feasible (the number of satellites is
    # still an objective). A number: constraint g1 = satellites -
    # max_satellites (see evaluation.encode)
    max_satellites: Optional[PositiveInt] = None
    max_gdop: Positive
    max_hdop: Positive
    # limit of the mean station-keeping delta v rate, in km/s per year
    # (constraint dv - max_dv_per_year, see evaluation.encode)
    max_dv_per_year: Positive
    # None: a DOP sample without a value (fewer than four visible
    # satellites, or a singular geometry) counts as the penalty in the 3
    # sigma GDoP and HDoP (with max_satellites 60, this is the problem
    # definition of the original runs). A fraction in [0, 1): the GDoP and
    # HDoP objectives use only the covered samples, and a last
    # constraint g5 = gap fraction - max_coverage_gap is added (see
    # evaluation.encode)
    max_coverage_gap: Optional[Annotated[float, Field(ge=0, lt=1)]] = None
    # None: no limit on the apoapsis. A radius in km: constraint
    # a (1 + e) / max_apoapsis - 1, after the delta v constraint (see
    # evaluation.encode). The design is simulated all the same. It must be
    # above the radius of the Moon (1737.4 km)
    max_apoapsis: Optional[Annotated[float, Field(gt=1737.4)]] = None


# the range [lower, upper] of one design variable
FloatRange = tuple[float, float]
IntRange = tuple[Annotated[int, Field(ge=1)], Annotated[int, Field(ge=1)]]


class Bounds(_Section):
    a: FloatRange  # km
    e: FloatRange
    i: FloatRange  # deg
    aop: FloatRange  # deg
    s: IntRange
    p: IntRange
    f: FloatRange

    @model_validator(mode="after")
    def _ordered(self):
        for name in type(self).model_fields:
            lower, upper = getattr(self, name)
            if lower > upper:
                raise ValueError("bounds.%s: the lower bound %r is larger "
                                 "than the upper bound %r" %
                                 (name, lower, upper))
        if self.e[0] < 0 or self.e[1] >= 1:
            raise ValueError("bounds.e must be in [0, 1)")
        if self.f[0] < 0 or self.f[1] > 1:
            raise ValueError("bounds.f must be in [0, 1]")
        return self

    # the bounds in the order of the design vector
    # (a, e, i, aop, s, p, f), as two lists
    def lower(self):
        return [float(getattr(self, name)[0]) for name in DESIGN_VARIABLES]

    def upper(self):
        return [float(getattr(self, name)[1]) for name in DESIGN_VARIABLES]


# the order of the design variables in each design vector (constellation.py)
DESIGN_VARIABLES = ("a", "e", "i", "aop", "s", "p", "f")


class ReferenceDirections(_Section):
    method: Literal["energy"]
    seed: int


class Crossover(_Section):
    prob: Probability
    eta: Positive
    n_offsprings: Literal[1, 2]


class Mutation(_Section):
    prob: Probability
    eta: Positive


# the keys of optimiser.termination before version 7 (RobustTermination of
# pymoo). A file with one of them gets an error that names the new keys
_OLD_TERMINATION_KEYS = ("tol", "n_skip", "period")
# the values of the new keys in a converted version 6 file (see
# _from_version_6); they are also the defaults of Termination and the
# values of config.yaml
TERMINATION_DEFAULTS = {"min_generations": 30, "window": 20,
                        "hv_tol": 0.005, "max_generations": 300,
                        "max_hours": None}


# the stop rule of the optimiser (main.HypervolumeTermination). After each
# generation, the hypervolume of the feasible designs is calculated in a
# fixed box. The run stops when the relative gain of the hypervolume over
# the last `window` generations is less than hv_tol (checked from
# min_generations), at max_generations, or after max_hours (if not null)
class Termination(_Section):
    @model_validator(mode="before")
    @classmethod
    def _removed(cls, data):
        if isinstance(data, dict):
            old = [key for key in _OLD_TERMINATION_KEYS if key in data]
            if old:
                raise ValueError(
                    "optimiser.termination.%s: tol, n_skip and period are "
                    "no longer settings. The run now stops on the "
                    "hypervolume of the feasible designs. Use "
                    "min_generations, window, hv_tol, max_generations and "
                    "max_hours instead (see config.yaml)" % ", ".join(old))
        return data

    min_generations: PositiveInt = TERMINATION_DEFAULTS["min_generations"]
    window: PositiveInt = TERMINATION_DEFAULTS["window"]
    hv_tol: NonNegative = TERMINATION_DEFAULTS["hv_tol"]
    max_generations: PositiveInt = TERMINATION_DEFAULTS["max_generations"]
    # None (null in the file): no limit on the time
    max_hours: Optional[Positive] = TERMINATION_DEFAULTS["max_hours"]

    @model_validator(mode="after")
    def _ordered(self):
        if self.min_generations > self.max_generations:
            raise ValueError("min_generations must not be larger than "
                             "max_generations")
        return self


class Optimiser(_Section):
    population_size: PositiveInt
    # the random seed of run.setup. A default (the value that main.py
    # always used before), so the settings of earlier runs stay valid
    seed: Annotated[int, Field(ge=0)] = 1
    reference_directions: ReferenceDirections
    bounds: Bounds
    integer_margin: Annotated[float, Field(ge=0, lt=1)]
    crossover: Crossover
    mutation: Mutation
    termination: Termination
    generations_dir: Path


class Parallel(_Section):
    cpus: PositiveInt
    max_tasks_per_child: Optional[PositiveInt]
    # the number of times a design is sent again after its worker stopped
    # (for example a SIGSEGV of the JVM); then it is a "worker_crash"
    # failure. A default, so the settings of earlier runs stay valid
    retries: NonNegativeInt = 2
    # the maximum minutes of one design; None: no limit
    timeout_minutes: Optional[Positive] = None


class Results(_Section):
    @model_validator(mode="before")
    @classmethod
    def _renamed(cls, data):
        return _reject_old_dv_key("results", data)

    first_generation: PositiveInt
    # limit of the mean delta v rate in dataPrep.py, in km/s per year
    max_dv_per_year: Positive
    # one weight for each objective (GDoP, HDoP, dV, T)
    weights: tuple[NonNegative, NonNegative, NonNegative, NonNegative]
    theta: NonNegative
    output: Path


class Settings(_Section):
    simulation: Simulation
    moon: Moon
    delta_v: DeltaV
    satellite: Satellite
    integrator: Integrator
    events: Events
    gravity: Gravity
    orekit: Orekit
    constraints: Constraints
    optimiser: Optimiser
    parallel: Parallel
    results: Results
    # the file that the settings came from (not a key of the file)
    source: Optional[str] = Field(default=None, exclude=True)


# returns the path of the settings file to read: the environment variable
# LUNARGNSS_CONFIG if it is set, else config.yaml in this folder
def config_file():
    return os.environ.get(CONFIG_ENV) or DEFAULT_CONFIG_FILE


# raises OldDeltaVError if `version` (the schema_version of the stored
# settings file `path`) is from before FIRST_DV_PER_YEAR_VERSION: that run
# has the delta v in km/s for the run, not in km/s per year
def _check_dv_version(path, version):
    if (isinstance(version, int) and not isinstance(version, bool)
            and version < FIRST_DV_PER_YEAR_VERSION):
        raise OldDeltaVError(
            "%s: schema_version %d is a run with the old delta v "
            "definition. The delta v definition changed from km/s per run "
            "to km/s per year (and constraints.max_dv is now "
            "constraints.max_dv_per_year), so the objectives of this run "
            "cannot be compared with new ones. Start the run again with "
            "the current settings." % (path, version))


# checks only the delta v unit of the stored settings file `path` of a
# run: raises OldDeltaVError for a file of a version before
# FIRST_DV_PER_YEAR_VERSION. The other keys are not read, so this also
# works when the limits come from another file (dataPrep.py --config)
def check_run_dv_unit(path):
    path = os.path.abspath(path)
    with open(path, encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if isinstance(data, dict):
        _check_dv_version(path, data.get("schema_version", SCHEMA_VERSION))


# converts the data of a version 5 stored settings file to version 6:
# simulation.duration (seconds) becomes simulation.duration_days. The
# objectives of the two versions are the same, so the run can resume
def _from_version_5(data):
    simulation = data.get("simulation")
    if isinstance(simulation, dict) and "duration" in simulation:
        simulation = dict(simulation)
        simulation["duration_days"] = (float(simulation.pop("duration"))
                                       / SECONDS_PER_DAY)
        data = dict(data, simulation=simulation)
    return data


# converts the data of a version 6 stored settings file to version 7: the
# keys tol, n_skip and period of optimiser.termination are removed, and
# the new keys get TERMINATION_DEFAULTS. The objectives of the two versions
# are the same, so the run can resume, with the new stop rule
def _from_version_6(data):
    optimiser = data.get("optimiser")
    if isinstance(optimiser, dict) and isinstance(
            optimiser.get("termination"), dict):
        termination = {key: value
                       for key, value in optimiser["termination"].items()
                       if key not in _OLD_TERMINATION_KEYS}
        for key, value in TERMINATION_DEFAULTS.items():
            termination.setdefault(key, value)
        data = dict(data, optimiser=dict(optimiser, termination=termination))
    return data


# reads and checks a settings file and returns a new Settings object
def read_settings(path):
    path = os.path.abspath(path)
    with open(path, encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError("%s: the settings file must be a YAML mapping" % path)
    if "source" in data:
        raise ValueError("%s: 'source' is not a setting" % path)
    # schema_version is not a setting: it tells which layout a stored file
    # has (see dump_settings)
    version = data.pop("schema_version", SCHEMA_VERSION)
    _check_dv_version(path, version)
    # an older version is converted one step at a time: 5 -> 6 -> 7
    if version == 5:
        data = _from_version_5(data)
        version = 6
    if version == 6:
        data = _from_version_6(data)
    elif version != SCHEMA_VERSION:
        raise ValueError("%s: schema_version %r is not supported (this "
                         "program reads version %d)" %
                         (path, version, SCHEMA_VERSION))
    result = Settings.model_validate(
        data, context={"base_dir": os.path.dirname(path)})
    result.source = path
    return result


# reads the settings file `path` (default: config_file()) into the shared
# object `settings`, in place, and returns it. LUNARGNSS_CONFIG is set to
# the file, so that worker processes started afterwards read it too
def load(path=None):
    new = read_settings(path or config_file())
    for name in Settings.model_fields:
        setattr(settings, name, getattr(new, name))
    os.environ[CONFIG_ENV] = new.source
    return settings


# the YAML writer of dump_settings: safe_dump, with each range (a tuple or
# a list) as a plain list on one line, [lower, upper], as in config.yaml
class _SettingsDumper(yaml.SafeDumper):
    pass


def _flow_list(dumper, value):
    return dumper.represent_sequence("tag:yaml.org,2002:seq", list(value),
                                     flow_style=True)


_SettingsDumper.add_representer(list, _flow_list)
_SettingsDumper.add_representer(tuple, _flow_list)


# writes the validated values of `values` (a Settings object) to the YAML
# file `path`, so that read_settings(path) gives the same values back. The
# paths are written as they are in `values` (absolute after read_settings),
# so the file does not depend on the folder in which it is. The file that
# the values came from (values.source) is only a comment, because 'source'
# is not a setting. The file is written to a temporary file first and then
# renamed, so a stop part-way through does not leave half a file
def dump_settings(values, path):
    data = {"schema_version": SCHEMA_VERSION}
    # the Python values, not mode="json": the JSON mode writes an infinite
    # float as null, which does not read back. PyYAML writes each float
    # with repr() (and inf as .inf), which reads back exactly, and the
    # date with its time zone
    data.update(values.model_dump())
    header = ("# The settings of one optimisation run, written by main.py when\n"
              "# the run started. main.py --resume uses these values, not\n"
              "# the values of config.yaml.\n"
              "# source: %s\n" % (values.source or "unknown"))
    text = header + yaml.dump(data, Dumper=_SettingsDumper, sort_keys=False,
                              default_flow_style=False)
    path = os.path.abspath(path)
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        handle.write(text)
    os.replace(temporary, path)
    return path


# the values of a Settings object as {"section.key": value}, in the order
# of the fields. A range is one value (a tuple), not one key per bound
def flat_settings(values):
    flat = {}

    def add(prefix, node):
        for key, value in node.items():
            name = prefix + key
            if isinstance(value, dict):
                add(name + ".", value)
            else:
                flat[name] = value

    add("", values.model_dump())
    return flat


# the settings that differ between `old` and `new` (Settings objects), as a
# list of (key, old value, new value) in the order of the fields. The
# source file is not a setting, so it is not compared. An empty list means
# that the two objects give the same run
def diff_settings(old, new):
    # both objects are Settings, so they have the same keys
    a, b = flat_settings(old), flat_settings(new)
    return [(key, a[key], b[key]) for key in a if a[key] != b[key]]


# one text line for each difference of diff_settings(old, new), for
# example "constraints.max_gdop: 10.0 in the run, 12.0 in config.yaml",
# where old_name and new_name name the two sides
def format_differences(differences, old_name, new_name):
    def show(value):
        if isinstance(value, datetime.datetime):
            return value.isoformat()
        return repr(value)

    return ["%s: %s %s, %s %s" % (key, show(old), old_name, show(new),
                                  new_name)
            for key, old, new in differences]


# the settings of this process, read when this module is first imported
settings = read_settings(config_file())
