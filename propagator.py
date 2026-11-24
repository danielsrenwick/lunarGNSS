import config
import orekit_setup


# defines a class to create an Orekit propagator object
# for a satellite given an initial orbit
# gravityProvider is the lunar gravity field from
# orekit_setup.moon_gravity_provider(). It is loaded once per process and
# passed in, so the gravity file is not read again for every satellite.
# If it is None, the cached provider of this process is used
# Orekit is imported here and not at the top of the file, so importing this
# module does not need (or start) the JVM; call orekit_setup.init_orekit()
# before creating a satellite
class satellite:
    def __init__(self, initialOrbit, moon, mass, gravityProvider=None):
        from org.orekit.propagation import SpacecraftState
        from org.orekit.propagation.numerical import NumericalPropagator
        from org.hipparchus.ode.nonstiff import DormandPrince853Integrator
        from org.orekit.forces.gravity import (
            ThirdBodyAttraction,
            HolmesFeatherstoneAttractionModel,
            Relativity, )
        from org.orekit.bodies import CelestialBodyFactory
        from org.orekit.orbits import OrbitType

        if gravityProvider is None:
            gravityProvider = orekit_setup.moon_gravity_provider()

        # the old fixed step Runge-Kutta integrator (900 s steps) gave
        # position errors of up to hundreds of km over 14 days for low,
        # eccentric orbits. The adaptive Dormand-Prince 8(5,3) integrator
        # instead chooses its own step size to keep the position error near
        # config.POSITION_TOLERANCE (metres). The DOP sampling interval
        # (config.STEP_SIZE) is now independent of the integrator steps
        # integrator_tolerances() calls NumericalPropagator.tolerances() in
        # Orekit 10 to 12 and ToleranceProvider in Orekit 13, where the old
        # method is deprecated (see orekit_setup.py)
        tolerances = orekit_setup.integrator_tolerances(
            float(config.POSITION_TOLERANCE), initialOrbit,
            OrbitType.CARTESIAN)
        self.integrator = DormandPrince853Integrator(
            float(config.MIN_STEP), float(config.MAX_STEP),
            orekit_setup.double_array(tolerances[0]),
            orekit_setup.double_array(tolerances[1]))

        self.propagator = NumericalPropagator(self.integrator)
        # the tolerances above are for Cartesian coordinates, so the
        # propagator must integrate in Cartesian coordinates too
        self.propagator.setOrbitType(OrbitType.CARTESIAN)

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

        # general relativity correction around the Moon
        self.propagator.addForceModel(Relativity(moon.mu))

        # solar radiation pressure, with eclipses by the Moon
        # Assumes a satellite similar to that of Starlink at 2.8 x 1.4 m
        # (area and coefficient are set in config.py)
        self.propagator.addForceModel(
            orekit_setup.make_srp(sun, moon, config.SRP_AREA, config.SRP_CR))
