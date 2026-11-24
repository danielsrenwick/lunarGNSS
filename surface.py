"""Sample points on the lunar surface and their local geometry.

This module is pure numpy: it does not need Orekit or a JVM, so it can be
used (and tested) without starting Java.  The formulas copy the ones Orekit
uses, so the results are the same as those of OneAxisEllipsoid.transform()
and TopocentricFrame (east, north, zenith) for the same ellipsoid.
"""
import numpy as np
from math import pi, sqrt

# golden ratio (the same value as scipy.constants.golden)
golden = (1.0 + sqrt(5.0)) / 2.0


# creates an array of latitudes and longitudes that sample the surface
# of the Moon with a given number of points
# It uses a Fibonacci sphere (Fibonacci lattice) so that the points are
# more or less evenly spaced over the whole sphere
def fibonacci_points(points):
    points = int(points)
    if points <= 0:
        return np.zeros(0), np.zeros(0)

    # index of each point, 0 ... points-1
    x = np.arange(points, dtype=float)

    # the latitude of each point is chosen so that every point sits in the
    # middle of a band of equal area: sin(lat) goes from -1 + 1/points to
    # 1 - 1/points in steps of 2/points
    # This puts no point on a pole and makes the set symmetric about the
    # equator (the old formula, -1 + 2x/(points+1), put one point on the
    # south pole and left the north polar cap empty)
    lat = np.arcsin(-1.0 + (2.0 * x + 1.0) / points)

    # golden angle in radians: each point is turned by this angle in
    # longitude from the one before
    ga = (2.0 - golden) * (2.0 * pi)
    lon = x * ga

    # wraps the longitude into the range (-pi, pi] by removing whole
    # turns, the same as the old "while long > pi: long -= 2 * pi" loop
    turns = np.maximum(np.ceil((lon - pi) / (2.0 * pi)), 0.0)
    lon = lon - turns * 2.0 * pi

    return lat, lon


# converts geodetic coordinates (latitude, longitude, altitude) on an
# ellipsoid into Cartesian positions in the body frame of the ellipsoid,
# together with the local east, north and up unit vectors at each point
# The position uses the same formula as Orekit OneAxisEllipsoid.transform()
# and the unit vectors the same definition as Orekit GeodeticPoint /
# TopocentricFrame, where "up" (zenith) is the geodetic normal
def station_geometry(lat, lon, alt, eq_radius, flattening):
    lat = np.asarray(lat, dtype=float).reshape(-1)
    lon = np.asarray(lon, dtype=float).reshape(-1)
    # the altitude can be one value for every point or one value per point
    alt = np.broadcast_to(np.asarray(alt, dtype=float), lat.shape)

    sinPhi, cosPhi = np.sin(lat), np.cos(lat)
    sinLam, cosLam = np.sin(lon), np.cos(lon)

    # ellipsoid constants, named as in OneAxisEllipsoid.java
    # e2 = square of the eccentricity, g = ratio of polar to equatorial radius
    e2 = flattening * (2.0 - flattening)
    g = 1.0 - flattening
    g2 = g * g

    # prime vertical radius of curvature at each latitude
    n = eq_radius / np.sqrt(1.0 - e2 * sinPhi * sinPhi)
    r = (n + alt) * cosPhi

    pos = np.empty((lat.size, 3))
    pos[:, 0] = r * cosLam
    pos[:, 1] = r * sinLam
    pos[:, 2] = (g2 * n + alt) * sinPhi

    # local unit vectors, enu[p, 0] = east, enu[p, 1] = north, enu[p, 2] = up
    enu = np.empty((lat.size, 3, 3))
    # east: horizontal, perpendicular to the local meridian
    enu[:, 0, 0] = -sinLam
    enu[:, 0, 1] = cosLam
    enu[:, 0, 2] = 0.0
    # north: horizontal, along the local meridian
    enu[:, 1, 0] = -cosLam * sinPhi
    enu[:, 1, 1] = -sinLam * sinPhi
    enu[:, 1, 2] = cosPhi
    # up (zenith): normal to the ellipsoid surface
    enu[:, 2, 0] = cosLam * cosPhi
    enu[:, 2, 1] = sinLam * cosPhi
    enu[:, 2, 2] = sinPhi

    return pos, enu
