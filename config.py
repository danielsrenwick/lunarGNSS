"""Settings shared by the simulation, the optimiser and the post-processing.

Change the values here, not in the individual scripts, so that every
script uses the same assumptions.
"""
import os

# location of this repository, used to build absolute data paths
REPO_DIR = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------
# time in seconds between DOP samples (the integrator chooses its own steps)
STEP_SIZE = 900.0
# duration of each simulation in seconds (14 days)
DURATION = 86400.0 * 14
# start date of each simulation (UTC): year, month, day, hour, minute, second
INITIAL_DATE = (2021, 1, 1, 23, 30, 0.0)
# number of points used to sample the lunar surface
POINTS = 500
# minimum elevation in degrees for a satellite to count as visible
MIN_ELEVATION_DEG = 10.0
# altitude in metres of the surface sample points
STATION_ALTITUDE = 0.0
# flattening of the lunar ellipsoid
MOON_FLATTENING = 0.0012

# station-keeping delta v: the start and end mean elements are averaged over
# one orbital period, but each averaging window is at most this fraction of
# the run. 0.5 is the largest value at which the two windows cannot overlap
DV_WINDOW_MAX_FRACTION = 0.5

# satellite properties: assumes a satellite similar to Starlink, 2.8 x 1.4 m
SATELLITE_MASS = 250.0  # kg
SRP_AREA = 3.92  # m^2
SRP_CR = 1.8  # radiation pressure coefficient

# ---------------------------------------------------------------------------
# Integrator (adaptive Dormand-Prince 8(5,3))
# ---------------------------------------------------------------------------
# position tolerance in metres used to derive the integrator tolerances
POSITION_TOLERANCE = 1.0
MIN_STEP = 1.0e-3  # s
MAX_STEP = 900.0  # s

# ---------------------------------------------------------------------------
# Lunar gravity field
# ---------------------------------------------------------------------------
GRAVITY_DEGREE = 10
GRAVITY_ORDER = 10
# folder that holds the lunar gravity field file (ICGEM format)
GRAVITY_DATA_DIR = os.path.join(REPO_DIR, "data")
# regular expression for the lunar gravity field file name
GRAVITY_FILE_PATTERN = r"^grgm1200a_deg10\.gfc$"

# Orekit data archive (Earth orientation, ephemerides, time scales)
OREKIT_DATA = os.path.join(REPO_DIR, "orekit-data.zip")

# Python wrapper of Orekit (see orekit_setup.py):
#   "auto"   uses the JCC conda package "orekit" (Orekit 10.3, see
#            environment.yml) if it can be imported, else orekit-jpype
#            (Orekit 13 from PyPI, installed by "uv sync")
#   "jcc"    always uses the JCC conda package "orekit"
#   "jpype"  always uses orekit-jpype
OREKIT_BACKEND = "auto"

# ---------------------------------------------------------------------------
# Penalties and constraints
# ---------------------------------------------------------------------------
# value used for a DOP sample with fewer than four visible satellites, and
# for every objective of a design whose simulation fails
PENALTY = 1.0e6

# optimiser constraints
MAX_SATELLITES = 60
MAX_GDOP = 10.0
MAX_HDOP = 10.0
MAX_DV_OPTIMISER = 1.0  # km/s

# post-processing filter, deliberately tighter than the optimiser constraint
MAX_DV_REPORT = 0.1  # km/s

# ---------------------------------------------------------------------------
# Parallel processing and output
# ---------------------------------------------------------------------------
# number of worker processes; each worker runs its own JVM
CPUS = 24
# number of designs each worker simulates before it is replaced; None reuses
# workers for the whole run (the JVM heap limit below bounds memory)
MAX_TASKS_PER_CHILD = None
# maximum Java heap of each worker
JVM_MAX_HEAP = "2048m"
# folder for the saved optimiser state of each generation
GENERATIONS_DIR = os.path.join(REPO_DIR, "generations")
