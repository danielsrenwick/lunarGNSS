"""The Orekit side of the ports of simulation.py.

  OrekitSatelliteTrack   a simulation.SatelliteTrack for one
                         propagator.satellite (an Orekit NumericalPropagator
                         with its ephemeris generator)
  OrekitFrameRotations   a simulation.FrameRotations from the Moon inertial
                         frame to the Moon body frame
  build_tracks()         makes the tracks and the rotations of one design

Orekit and JPype are imported inside the functions, so importing this
module does not need (or start) the JVM. Call orekit_setup.init_orekit()
before build_tracks().

The Java calls are the same, and in the same order, as in the old loop of
analysis.propagateConstellation.
"""
from collections import namedtuple

import numpy as np

from propagator import satellite
from simulation import PropagationError, SurfaceImpact


# converts an Orekit Vector3D into a tuple of three floats
def _xyz(vector):
    return (vector.getX(), vector.getY(), vector.getZ())


# returns the rotation matrix from the frame `inertialFrame` to the frame
# `bodyFrame` at every date, as a (T, 3, 3) array: body = R[k] @ inertial.
# Both frames are centred on the Moon, so a rotation is all that is needed.
# Each matrix is read once per date and is then used for every satellite,
# so there is no frame transform for each satellite and each date
def bodyRotations(inertialFrame, bodyFrame, dates):
    rotations = np.empty((len(dates), 3, 3))
    for k, date in enumerate(dates):
        matrix = inertialFrame.getStaticTransformTo(
            bodyFrame, date).getRotation().getMatrix()
        rotations[k] = [[matrix[i][j] for j in range(3)] for i in range(3)]
    return rotations


# one satellite of the design as a simulation.SatelliteTrack.
#   sat     a propagator.satellite, or any object with .propagator (an
#           Orekit NumericalPropagator), .ephemerisGenerator (from
#           getEphemerisGenerator() of that propagator) and .initialState
#   dates   the Orekit AbsoluteDate of each sample index
# Each advance() continues from the state that the previous call reached,
# because each propagate() call of Orekit does
class OrekitSatelliteTrack:
    def __init__(self, sat, dates):
        self.satellite = sat
        self.dates = dates

    # read when it is needed (after the propagation), as the old code did,
    # so the Java calls stay in the same order. Orekit 13 has no
    # SpacecraftState.getA(), so the value comes from the orbit of the state
    @property
    def initial_sma(self):
        return self.satellite.initialState.getOrbit().getA()

    def advance(self, first, last):
        from jpype import JException

        dates = self.dates
        target = dates[last]
        positions = np.empty((last - first + 1, 3))
        velocities = np.empty((last - first + 1, 3))
        try:
            final = self.satellite.propagator.propagate(target)
            # the crash detector stops the propagation before the target
            offset = final.getDate().durationFrom(target)
            if offset < 0.0:
                raise SurfaceImpact("stopped %g s before the target" %
                                    (-offset, ))
            ephemeris = self.satellite.ephemerisGenerator.getGeneratedEphemeris()
            for row, k in enumerate(range(first, last + 1)):
                # position and velocity in the propagation frame, which is
                # the Moon inertial frame of the initial orbit
                pv = ephemeris.propagate(dates[k]).getPVCoordinates()
                positions[row] = _xyz(pv.getPosition())
                velocities[row] = _xyz(pv.getVelocity())
        except JException as error:
            raise PropagationError(str(error)) from error
        return positions, velocities


# the rotations of bodyRotations() as a simulation.FrameRotations. The
# matrices are read from Orekit when matrices() is called, which
# propagate_constellation() does after the last track has moved, as the
# old loop did
class OrekitFrameRotations:
    def __init__(self, inertialFrame, bodyFrame, dates):
        self.inertialFrame = inertialFrame
        self.bodyFrame = bodyFrame
        self.dates = dates

    def matrices(self):
        from jpype import JException

        try:
            return bodyRotations(self.inertialFrame, self.bodyFrame,
                                 self.dates)
        except JException as error:
            raise PropagationError(str(error)) from error


# what build_tracks() gives:
#   tracks      one OrekitSatelliteTrack for each initial orbit, in order
#   rotations   the OrekitFrameRotations at the sample dates
#   dates       the Orekit AbsoluteDate of each sample time
Tracks = namedtuple("Tracks", ["tracks", "rotations", "dates"])


# makes a propagator (propagator.satellite) for each initial orbit, then the
# sample dates initialDate + times, then the tracks and the rotations.
#   initialOrbits    the Orekit orbits (constellation.constellation)
#   Moon             moon.moon (frames, body shape, mu)
#   initialDate      the Orekit AbsoluteDate of times = 0
#   times            (T,) sample times in seconds from the start
#   mass             spacecraft mass (kg)
#   gravityProvider  orekit_setup.moon_gravity_provider()
#   integrator, srpArea, srpCr, events, srp
#                    as for propagator.satellite (srp: True for the solar
#                    radiation pressure)
# The propagators are made before the dates, as the old code did
def build_tracks(initialOrbits, Moon, initialDate, times, mass,
                 gravityProvider, *, integrator, srpArea, srpCr, events,
                 srp=True):
    satellites = [
        satellite(orbit, Moon, mass, gravityProvider, integrator=integrator,
                  srpArea=srpArea, srpCr=srpCr, events=events, srp=srp)
        for orbit in initialOrbits
    ]
    dates = [initialDate.shiftedBy(float(dt)) for dt in times]
    tracks = [OrekitSatelliteTrack(sat, dates) for sat in satellites]
    rotations = OrekitFrameRotations(Moon.inertialFrame, Moon.bodyFrame,
                                     dates)
    return Tracks(tracks, rotations, dates)
