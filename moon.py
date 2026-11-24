from config import settings
import surface


# defines a class to handle neccessary definition for the Moon
# Orekit is imported inside __init__ and not at the top of the file, so
# importing this module does not need (or start) the JVM; call
# orekit_setup.init_orekit() before creating a moon object
class moon:
    def __init__(self):
        from org.orekit.bodies import OneAxisEllipsoid, CelestialBodyFactory
        from org.orekit.utils import Constants

        # creates a model of the Moon as a one axis ellipsoid
        # using Orekit to use for the gravitational model
        body = CelestialBodyFactory.getMoon()
        self.eqRadius = Constants.MOON_EQUATORIAL_RADIUS
        self.flattening = settings.moon.flattening

        self.inertialFrame = body.getInertiallyOrientedFrame()
        self.bodyFrame = body.getBodyOrientedFrame()
        self.mu = body.getGM()
        self.oneAxisEllipsoid = OneAxisEllipsoid(self.eqRadius,
                                                 self.flattening,
                                                 self.bodyFrame)

    # defines the points on the lunar surface at which the dilution of
    # precision is calculated. The points come from a Fibonacci sphere, so
    # they are more or less evenly spaced (see surface.py)
    # Sets, all in the Moon body frame (self.bodyFrame):
    #   stationLat, stationLon  geodetic latitude and longitude (rad), (P,)
    #   stationPos              position of each point in metres, (P, 3)
    #   stationEnu              local east, north and up unit vectors of
    #                           each point, (P, 3, 3)
    # The old version built an Orekit DOPComputer for each point. Its
    # withMinElevation() returns a NEW computer, and the result was
    # discarded, so the 10 deg elevation mask was never applied. The DOP is
    # now calculated in numpy (dop.py) with settings.simulation.min_elevation_deg
    def defineGroundstations(self, points, alt):
        self.stationLat, self.stationLon = surface.fibonacci_points(points)
        self.stationPos, self.stationEnu = surface.station_geometry(
            self.stationLat, self.stationLon, alt, self.eqRadius,
            self.flattening)
