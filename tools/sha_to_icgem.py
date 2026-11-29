"""Convert a PDS SHADR gravity table into an ICGEM (.gfc) file for Orekit.

NASA publishes the GRAIL lunar gravity fields (for example GRGM1200A) in the
PDS "SHADR" format. Orekit cannot read that format, but it can read the ICGEM
format with its ICGEMFormatReader. This script converts the first part of a
SHADR table (up to a chosen maximum degree) into an ICGEM file.

SHADR table layout (comma delimited, one record per line):
    header : reference radius (km), GM (km^3/s^2), uncertainty in GM,
             degree, order, normalisation flag (0 = unnormalised,
             1 = fully normalised, 2 = other), reference longitude (deg),
             reference latitude (deg)
    rows   : n, m, C, S, sigma C, sigma S

The rules below come from Orekit 10.3 ICGEMFormatReader and
PotentialCoefficientsReader, so that the output parses without error:
    - only header lines with exactly two tokens are read as keywords, so every
      free-text comment line is checked to make sure Orekit will ignore it
    - "radius" and "earth_gravity_constant" must be in SI units (m, m^3/s^2)
    - "max_degree" must come before the first coefficient line
    - "end_of_head" must have exactly two tokens, otherwise Orekit never leaves
      the header
    - after the header, every non-empty line must be a seven token "gfc" line
    - with missingCoefficientsAllowed = false every C and S up to max_degree must
      be present, except C00 (set to 1) and C10, C11, S11 (set to 0); this script
      writes all of them explicitly anyway, including S(n, 0) = 0

Example (run from the repository folder):
    python tools/sha_to_icgem.py gggrx_1200a_sha.tab -o data/grgm1200a_deg20.gfc \\
        --max-degree 20 --model-name GRGM1200A

The SHADR table is sorted by degree, so the script stops reading at the first
row above the maximum degree. That means only the first few kilobytes of the
(very large) GRGM1200A table are needed.
"""
from __future__ import print_function

import argparse
import decimal
import math
import sys

# where the GRGM1200A table used for data/grgm1200a_deg10.gfc and data/grgm1200a_deg20.gfc comes from
GRGM1200A_URL = ("https://pds-geosciences.wustl.edu/grail/grail-l-lgrs-5-rdr-v1/"
                 "grail_1001/shadr/gggrx_1200a_sha.tab")

# default output; the file name must match gravity.file_pattern in config.yaml
DEFAULT_OUTPUT = "data/grgm1200a_deg20.gfc"

# conversion factors from the SHADR units to SI (exact powers of ten)
KM_TO_M = 10 ** 3
KM3_TO_M3 = 10 ** 9

# header keywords that Orekit 10.3 reads when a header line has two tokens;
# any key ending in "gravity_constant" is also read as GM
ICGEM_KEYS = ("product_type", "radius", "max_degree", "tide_system", "norm",
              "end_of_head")
ICGEM_TIDE_SYSTEMS = ("zero_tide", "tide_free", "unknown")

# tolerance used to check that C00 is 1 when the table gives it
C00_TOLERANCE = 1.0e-12


def _to_float(text):
    """Parses a number, accepting the Fortran 'D' exponent as Orekit does."""
    value = float(text.strip().replace("D", "E").replace("d", "e"))
    if not math.isfinite(value):
        raise ValueError("non-finite value in SHADR table: %r" % text)
    return value


def _scale(value, factor):
    """Multiplies by a power of ten in decimal arithmetic, so the result is
    the double nearest to the exact product (a binary multiplication can be
    one unit off in the last place)."""
    return float(decimal.Decimal(repr(value)) * factor)


def _split_record(line):
    """Splits one SHADR record on commas and/or white space."""
    return line.replace(",", " ").split()


def parse_shadr_header(line):
    """Reads the SHADR header record and returns its values as a dictionary.

    The values stay in the SHADR units (km and km^3/s^2).
    """
    fields = _split_record(line)
    if len(fields) < 8:
        raise ValueError("SHADR header needs 8 fields, found %d: %r"
                         % (len(fields), line.strip()))
    header = {
        "radius_km": _to_float(fields[0]),
        "gm_km3s2": _to_float(fields[1]),
        "gm_sigma_km3s2": _to_float(fields[2]),
        "degree": int(fields[3]),
        "order": int(fields[4]),
        "norm_flag": int(fields[5]),
        "ref_lon_deg": _to_float(fields[6]),
        "ref_lat_deg": _to_float(fields[7]),
    }
    if header["radius_km"] <= 0.0 or header["gm_km3s2"] <= 0.0:
        raise ValueError("SHADR header has a non-positive radius or GM")
    return header


def read_shadr(lines, max_degree):
    """Reads a SHADR table up to (and including) max_degree.

    lines can be any iterable of text lines (for example an open file). The
    function stops at the first coefficient row with a degree above
    max_degree, because SHADR tables are sorted by degree.

    Returns (header, coefficients) where coefficients is a dictionary
    {(n, m): (C, S, sigma C, sigma S)}. A missing coefficient is not an error
    here; build_icgem checks for completeness.
    """
    if max_degree < 0:
        raise ValueError("max_degree must not be negative")

    header = None
    coefficients = {}
    for lineNumber, line in enumerate(lines, start=1):
        # PDS records end in a pad of spaces and a carriage return
        if not line.strip():
            continue
        if header is None:
            header = parse_shadr_header(line)
            if header["degree"] < max_degree:
                raise ValueError("the table only goes to degree %d, %d was asked for"
                                 % (header["degree"], max_degree))
            continue

        fields = _split_record(line)
        n = int(fields[0])
        if n > max_degree:
            # the table is sorted by degree, so everything after this is unused
            break
        if len(fields) != 6:
            raise ValueError("line %d: a SHADR coefficient row needs 6 fields, found %d"
                             % (lineNumber, len(fields)))
        m = int(fields[1])
        if m < 0 or m > n:
            raise ValueError("line %d: order %d is not valid for degree %d"
                             % (lineNumber, m, n))
        if (n, m) in coefficients:
            raise ValueError("line %d: coefficient (%d, %d) appears twice"
                             % (lineNumber, n, m))
        coefficients[(n, m)] = tuple(_to_float(f) for f in fields[2:6])

    if header is None:
        raise ValueError("the SHADR table is empty")
    return header, coefficients


def _check_comment(line):
    """Makes sure Orekit will ignore a free-text header line.

    Orekit reads a header line as a keyword only when it splits into exactly
    two tokens, so a comment such as "radius 5" would change the field.
    """
    tokens = line.split()
    if len(tokens) == 2 and (tokens[0] in ICGEM_KEYS
                             or tokens[0].endswith("gravity_constant")):
        raise ValueError("comment line would be read as an ICGEM keyword: %r" % line)
    if "\n" in line or "\r" in line:
        raise ValueError("comment lines must not contain line breaks: %r" % line)


def _format_value(value):
    """Formats a value with 17 significant figures (an exact round trip)."""
    return "%23.16e" % value


def build_icgem(header, coefficients, max_degree, model_name,
                comments=(), tide_system="unknown"):
    """Builds the text of an ICGEM file from the output of read_shadr.

    The radius and GM are converted from km and km^3/s^2 to m and m^3/s^2.
    C00 is written as 1 when the table leaves it out (coefficients are
    normalised by GM). Degree 1 is written as 0 when the table leaves it out
    (the origin is the centre of mass). Any other missing coefficient is an
    error, because Orekit is told not to allow missing coefficients.
    """
    if header["norm_flag"] == 1:
        norm = "fully_normalized"
    elif header["norm_flag"] == 0:
        norm = "unnormalized"
    else:
        raise ValueError("unsupported SHADR normalisation flag %d" % header["norm_flag"])
    if header["ref_lon_deg"] != 0.0 or header["ref_lat_deg"] != 0.0:
        # Orekit has no way to use a shifted reference point
        raise ValueError("the SHADR reference longitude and latitude must be 0")
    if tide_system not in ICGEM_TIDE_SYSTEMS:
        raise ValueError("tide_system must be one of %s" % (ICGEM_TIDE_SYSTEMS,))
    if not model_name or len(model_name.split()) != 1:
        raise ValueError("model_name must be a single word")

    # fill the coefficients that a gravity table may leave out
    coefficients = dict(coefficients)
    if (0, 0) in coefficients:
        c00 = coefficients[(0, 0)][0]
        if abs(c00 - 1.0) > C00_TOLERANCE:
            raise ValueError("C00 is %r, but a gravity field normalised by GM needs 1" % c00)
    elif max_degree >= 0:
        coefficients[(0, 0)] = (1.0, 0.0, 0.0, 0.0)
    for m in range(0, 2):
        if max_degree >= 1 and (1, m) not in coefficients:
            coefficients[(1, m)] = (0.0, 0.0, 0.0, 0.0)

    missing = [(n, m) for n in range(max_degree + 1) for m in range(n + 1)
               if (n, m) not in coefficients]
    if missing:
        raise ValueError("missing coefficients (n, m): %s" % missing[:10])

    radius_m = _scale(header["radius_km"], KM_TO_M)
    gm_m3s2 = _scale(header["gm_km3s2"], KM3_TO_M3)

    out = []
    # free text first: Orekit ignores these lines (checked by _check_comment)
    for comment in comments:
        _check_comment(comment)
        out.append(comment)
    out.append("")
    out.append("begin_of_head ==================================================================")
    out.append("product_type              gravity_field")
    out.append("modelname                 %s" % model_name)
    # Orekit accepts any key that ends in "gravity_constant"; the ICGEM
    # standard name is used so other ICGEM readers also accept the file
    # repr gives the shortest text that reads back to the same double
    out.append("earth_gravity_constant    %r" % gm_m3s2)
    out.append("radius                    %r" % radius_m)
    out.append("max_degree                %d" % max_degree)
    out.append("errors                    calibrated")
    out.append("norm                      %s" % norm)
    out.append("tide_system               %s" % tide_system)
    out.append("")
    out.append("key   L    M          C                       S                 "
               "    sigma C                 sigma S")
    out.append("end_of_head ====================================================================")
    for n in range(max_degree + 1):
        for m in range(n + 1):
            c, s, sigma_c, sigma_s = coefficients[(n, m)]
            if m == 0:
                # S(n, 0) multiplies sin(0) = 0, so it has no effect
                s, sigma_s = 0.0, 0.0
            out.append("gfc %4d %4d %s %s %s %s" % (
                n, m, _format_value(c), _format_value(s),
                _format_value(sigma_c), _format_value(sigma_s)))
    return "\n".join(out) + "\n"


def default_comments(header, max_degree, model_name, source_url):
    """Provenance lines for the head of the ICGEM file."""
    comments = [
        "Gravity field %s truncated to degree and order %d." % (model_name, max_degree),
        "Converted from a PDS SHADR table with tools/sha_to_icgem.py.",
        "Source: %s" % source_url,
        "SHADR table header: reference radius %.16g km, GM %.17g km^3/s^2;"
        % (header["radius_km"], header["gm_km3s2"]),
        "both are converted to SI units (m, m^3/s^2) in the keywords below.",
    ]
    if source_url == GRGM1200A_URL:
        # notes that only apply to the GRAIL GRGM1200A table
        comments += [
            "Model GRGM1200A: data set GRAIL-L-LGRS-5-RDR-V1.0, product GGGRX_1200A_SHA.TAB,",
            "GSFC Level-2 team, Lemoine et al. (2014), doi:10.1002/2014GL060027.",
            "The PDS label quotes GM = 4902.80011526323 km^3/s^2; this file uses the value",
            "from the table header instead.",
            "Uncertainties are the calibrated values from the table (formal values x 1.635).",
            "Frame: lunar principal-axes (PA) frame of the DE430 ephemeris. Orekit's Moon",
            "body-oriented frame follows the IAU rotation model instead. The offset between",
            "them is of the order of arcminutes, which is negligible at degree 10.",
        ]
    return comments


def convert_file(source_path, output_path, max_degree, model_name,
                 source_url=GRGM1200A_URL, tide_system="unknown"):
    """Reads a SHADR file and writes the ICGEM file. Returns the ICGEM text."""
    with open(source_path, "r") as source:
        header, coefficients = read_shadr(source, max_degree)
    comments = default_comments(header, max_degree, model_name, source_url)
    text = build_icgem(header, coefficients, max_degree, model_name,
                       comments=comments, tide_system=tide_system)
    # newline="\n" keeps Unix line ends on every operating system
    with open(output_path, "w", newline="\n") as output:
        output.write(text)
    return text


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Convert a PDS SHADR gravity table into an ICGEM .gfc file.")
    parser.add_argument("source", help="SHADR .tab file (only its first rows are needed)")
    parser.add_argument("-o", "--output", default=DEFAULT_OUTPUT,
                        help="ICGEM file to write (default: %(default)s)")
    parser.add_argument("--max-degree", type=int, default=20,
                        help="truncation degree and order (default: %(default)s)")
    parser.add_argument("--model-name", default="GRGM1200A",
                        help="model name written to the header (default: %(default)s)")
    parser.add_argument("--source-url", default=GRGM1200A_URL,
                        help="source URL written to the header comments")
    parser.add_argument("--tide-system", default="unknown", choices=ICGEM_TIDE_SYSTEMS,
                        help="tide_system keyword (default: %(default)s)")
    args = parser.parse_args(argv)

    convert_file(args.source, args.output, args.max_degree, args.model_name,
                 source_url=args.source_url, tide_system=args.tide_system)
    print("wrote %s (degree and order %d)" % (args.output, args.max_degree))
    return 0


if __name__ == "__main__":
    sys.exit(main())
