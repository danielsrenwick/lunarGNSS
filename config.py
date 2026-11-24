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
# number of sample times in each propagation chunk: all the satellites are
# propagated through one chunk before the next chunk starts, so that a crash
# stops the design early (see analysis.propagateConstellation). 96 samples
# of 900 s are one day. The integrator restarts only once for each chunk
PROPAGATION_CHUNK_SAMPLES = 96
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
# eclipse detection of the solar radiation pressure model: the longest time
# in seconds between two checks for an eclipse boundary, and the time
# accuracy of each boundary. The Orekit defaults (60 s and 1e-7 s) used half
# of the propagation time. With 900 s (the maximum integrator step), the
# boundaries are checked at every step; only an eclipse shorter than one
# step can be missed, and the integrator error control still sees it. The
# objectives changed by less than 1e-7
ECLIPSE_MAX_CHECK = 900.0
ECLIPSE_THRESHOLD = 1.0e-3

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
# number of worker processes; each worker runs its own JVM. Use the number
# of physical CPU cores: on an 8 core, 16 thread CPU, 8, 16 and 24 workers
# simulated the same number of designs per minute, because the second
# thread of each core gives no gain for this work
CPUS = 8
# number of designs each worker simulates before it is replaced; None reuses
# workers for the whole run (the JVM heap limit below bounds memory)
MAX_TASKS_PER_CHILD = None
# maximum Java heap of each worker
JVM_MAX_HEAP = "2048m"
# folder for the saved optimiser state of each generation
GENERATIONS_DIR = os.path.join(REPO_DIR, "generations")
