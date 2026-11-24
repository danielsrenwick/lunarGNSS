from math import radians, pi


# Each design vector from the optimiser has seven entries, in this order:
#   0  a           semi-major axis (km)
#   1  e           eccentricity
#   2  i           inclination (deg)
#   3  aop         argument of periapsis (deg)
#   4  s           number of satellites in each orbital plane
#   5  p           number of orbital planes
#   6  f_fraction  Walker phasing as a fraction in [0, 1], converted to the
#                  integer phasing factor f by walker_phasing() below


# converts the phasing fraction chosen by the optimiser into the integer
# Walker phasing factor f, which must lie in the range [0, p - 1]
def walker_phasing(p, f_fraction):
    p = int(p)
    # the old conversion, int((p - 1) * f_fraction), only reached p - 1 when
    # the fraction was exactly 1.0, so the last phasing value was almost
    # never sampled. Multiplying by p gives each integer an equal share of
    # the [0, 1) range, and the min() keeps f_fraction = 1.0 inside the range
    f = int(float(f_fraction) * p)
    return max(0, min(f, p - 1))


# computes the Keplerian elements of every satellite in a Walker Delta
# constellation. This is plain Python so it can be tested without Orekit.
# Returns a list of (a_m, e, i_rad, aop_rad, raan_rad, mean_anomaly_rad)
# with satellite index = y + x * s (plane x, slot y in that plane)
def walker_elements(config):
    a = float(config[0]) * 1000.0  # km -> m
    e = float(config[1])
    i = radians(float(config[2]))
    aop = radians(float(config[3]))

    # loads the Walker constellation parameters; round() protects against
    # integer variables that arrive as floats such as 3.9999999
    s = int(round(float(config[4])))
    p = int(round(float(config[5])))
    f = walker_phasing(p, config[6])
    t = s * p

    elements = [None] * t

    for x in range(p):
        # the planes are equally spaced in right ascension of the
        # ascending node
        raan = 2 * pi * (x / p)
        for y in range(s):
            # Walker phasing is defined in MEAN anomaly: the satellites in a
            # plane are equally spaced in time, and each plane is shifted by
            # 2 * pi * f / t relative to the plane before it. Mean anomaly
            # grows uniformly with time, so this spacing stays fixed as the
            # satellites move. True anomaly does not grow uniformly on an
            # eccentric orbit, so spacing in true anomaly gives an uneven
            # constellation whose spacing changes around the orbit.
            meanAnomaly = 2 * pi * (y / s) + 2 * pi * ((f * x) / t)
            # keeps the angle in [0, 2 * pi) for readability
            meanAnomaly = meanAnomaly % (2 * pi)
            index = y + (x * s)
            elements[index] = (a, e, i, aop, raan, meanAnomaly)

    return elements


# defines a class to define the initial orbital position of each
# satellite within a constellation
class constellation:
    def __init__(self, config, moon, initialDate):
        # Imports constellation configurations in the format:
        # a (km), e, i (deg), aop (deg), s, p, f_fraction
        # (see the description at the top of this file)

        # the Orekit classes are imported here and not at the top of the
        # file, so that importing this module does not need a running JVM.
        # orekit_setup gives PositionAngle under the same name for every
        # supported Orekit version (it is PositionAngleType on Orekit 12+)
        import orekit_setup
        from org.orekit.orbits import KeplerianOrbit
        PositionAngle = orekit_setup.PositionAngle

        # Loads Walker constellation parameters
        self.s = int(round(float(config[4])))
        self.p = int(round(float(config[5])))
        self.f = walker_phasing(self.p, config[6])
        self.t = int(self.s * self.p)

        # Creates the initial state of each satellite in the constellation
        # in keplerian parameters
        # a, e, i, aop, raan, mean anomaly
        self.initialOrbit = [None] * self.t

        for index, (a, e, i, aop, raan, meanAnomaly) in enumerate(
                walker_elements(config)):
            self.initialOrbit[index] = KeplerianOrbit(
                float(a), float(e), float(i), float(aop), float(raan),
                float(meanAnomaly), PositionAngle.MEAN, moon.inertialFrame,
                initialDate, moon.mu)
