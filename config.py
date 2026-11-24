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

Positive = Annotated[float, Field(gt=0)]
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
    step_size: Positive
    duration: Positive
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

    @model_validator(mode="after")
    def _at_least_one_step(self):
        if self.step_size > self.duration:
            raise ValueError("step_size must not be longer than duration")
        return self


class Moon(_Section):
    flattening: Annotated[float, Field(ge=0, lt=1)]


class DeltaV(_Section):
    # 0.5 is the largest value at which the two windows cannot overlap
    window_max_fraction: Annotated[float, Field(gt=0, le=0.5)]


class Satellite(_Section):
    mass: Positive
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


class Constraints(_Section):
    penalty: Positive
    max_satellites: PositiveInt
    max_gdop: Positive
    max_hdop: Positive
    max_dv: Positive  # km/s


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


class Termination(_Section):
    tol: Positive
    n_skip: Annotated[int, Field(ge=0)]
    period: PositiveInt


class Optimiser(_Section):
    population_size: PositiveInt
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


class Results(_Section):
    first_generation: PositiveInt
    max_dv: Positive  # km/s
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


# reads and checks a settings file and returns a new Settings object
def read_settings(path):
    path = os.path.abspath(path)
    with open(path, encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError("%s: the settings file must be a YAML mapping" % path)
    if "source" in data:
        raise ValueError("%s: 'source' is not a setting" % path)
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


# the settings of this process, read when this module is first imported
settings = read_settings(config_file())
