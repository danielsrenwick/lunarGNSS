from config import settings
import orekit_setup


# defines a class to create an Orekit propagator object
# for a satellite given an initial orbit
# gravityProvider is the lunar gravity field from
# orekit_setup.moon_gravity_provider(). It is loaded once per process and
# passed in, so the gravity file is not read again for every satellite.
# If it is None, the cached provider of this process is used
# The other settings are passed in by the caller (analysis.py reads them
# once for each design):
#   integrator   the integrator section of the settings file (an object
#                with position_tolerance, min_step and max_step)
#   srpArea      cross-section area (m^2) for solar radiation pressure
#   srpCr        radiation pressure coefficient
#   events       the events section of the settings file (see
#                orekit_setup.make_srp and make_crash_detector)
# Each of them that is None is read from the settings here, for old callers
# only
# Orekit is imported here and not at the top of the file, so importing this
# module does not need (or start) the JVM; call orekit_setup.init_orekit()
# before creating a satellite
class satellite:
    def __init__(self, initialOrbit, moon, mass, gravityProvider=None,
                 integrator=None, srpArea=None, srpCr=None, events=None,
                 srp=None):
        from org.orekit.propagation import SpacecraftState
        from org.orekit.propagation.numerical import NumericalPropagator
        from org.hipparchus.ode.nonstiff import DormandPrince853Integrator
        from org.orekit.forces.gravity import (
            ThirdBodyAttraction,
            HolmesFeatherstoneAttractionModel, )
        from org.orekit.bodies import CelestialBodyFactory
        from org.orekit.orbits import OrbitType

        if gravityProvider is None:
            gravityProvider = orekit_setup.moon_gravity_provider()
        if integrator is None:
            integrator = settings.integrator
        if srpArea is None:
            srpArea = settings.satellite.srp_area
        if srpCr is None:
            srpCr = settings.satellite.srp_cr
        if events is None:
            events = settings.events
        if srp is None:
            srp = settings.satellite.srp

        # the old fixed step Runge-Kutta integrator (900 s steps) gave
        # position errors of up to hundreds of km over 14 days for low,
        # eccentric orbits. The adaptive Dormand-Prince 8(5,3) integrator
        # instead chooses its own step size to keep the position error near
        # integrator.position_tolerance (metres). The DOP sampling interval
        # (simulation.step_size) is now independent of the integrator steps
        # integrator_tolerances() uses the ToleranceProvider of Orekit 13
        # (see orekit_setup.py). Its two rows are Java double[] arrays
        tolerances = orekit_setup.integrator_tolerances(
            float(integrator.position_tolerance), initialOrbit,
            OrbitType.CARTESIAN)
        self.integrator = DormandPrince853Integrator(
            float(integrator.min_step), float(integrator.max_step),
            tolerances[0], tolerances[1])

        self.propagator = NumericalPropagator(self.integrator)
        # the tolerances above are for Cartesian coordinates, so the
        # propagator must integrate in Cartesian coordinates too
        self.propagator.setOrbitType(OrbitType.CARTESIAN)

        # the attitude is aligned with the frame of the orbit (the Moon
        # inertial frame). The force models do not use the attitude (the
        # satellite is a sphere for radiation pressure), but Orekit computes
        # it for every state, also for every check of an event detector.
        # The default attitude is aligned with an Earth frame, so each state
        # needed a transform from the Moon frame to that frame (the IAU pole
        # of the Moon and the JPL ephemeris). This setting made the
        # propagation 2.25 times faster with the same results
        from org.orekit.attitudes import FrameAlignedProvider
        self.propagator.setAttitudeProvider(
            FrameAlignedProvider(initialOrbit.getFrame()))

        self.initialState = SpacecraftState(initialOrbit, float(mass))
        self.propagator.setInitialState(self.initialState)

        # lunar gravity field (GRGM1200A), in the Moon body fixed frame
        self.propagator.addForceModel(
            HolmesFeatherstoneAttractionModel(moon.bodyFrame, gravityProvider))

        # third body perturbations of the Earth and the Sun
        sun = CelestialBodyFactory.getSun()
        self.propagator.addForceModel(
            ThirdBodyAttraction(CelestialBodyFactory.getEarth()))
        self.propagator.addForceModel(ThirdBodyAttraction(sun))

        # there is no general relativity force model: around the Moon it
        # changed the objectives by less than 1e-9 and cost 3 % of the time

        # solar radiation pressure, with eclipses by the Moon, if srp is
        # True (satellite.srp of config.yaml). The satellite is a 12U
        # CubeSat (area, coefficient and mass are in the satellite section
        # of config.yaml)
        if srp:
            self.propagator.addForceModel(
                orekit_setup.make_srp(sun, moon, srpArea, srpCr, events))

        # stops the propagation if the satellite goes below the lunar
        # surface (see orekit_setup.make_crash_detector)
        self.propagator.addEventDetector(
            orekit_setup.make_crash_detector(moon, events))

        # stores the integrator steps of each propagation, so the states at
        # the sample times are interpolated from them (dense output of the
        # integrator) and the integrator does not stop at each sample time.
        # After each propagate() call, getGeneratedEphemeris() gives the
        # trajectory of that call only (see orekit_tracks.OrekitSatelliteTrack)
        self.ephemerisGenerator = self.propagator.getEphemerisGenerator()
