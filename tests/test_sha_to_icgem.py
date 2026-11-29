"""Tests for tools/sha_to_icgem.py (PDS SHADR table -> ICGEM .gfc file).

All SHADR tables here are synthetic. The function parse_icgem_like_orekit is
a small Python copy of the parsing rules in Orekit 10.3 ICGEMFormatReader and
PotentialCoefficientsReader (missingCoefficientsAllowed = false), so the tests
can check that Orekit would accept the output without a JVM.
"""
import importlib.util
import math
import os
import random
import re

import pytest

import config

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOL_PATH = os.path.join(REPO_DIR, "tools", "sha_to_icgem.py")
GFC_PATH = os.path.join(REPO_DIR, "data", "grgm1200a_deg20.gfc")


def _load_tool():
    # load by path: "tools" is not a package, and another installed package
    # with the same name must not be picked up instead
    spec = importlib.util.spec_from_file_location("sha_to_icgem", TOOL_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sha = _load_tool()


# ---------------------------------------------------------------------------
# Python copy of the Orekit 10.3 ICGEM parsing rules
# ---------------------------------------------------------------------------
class OrekitParseError(Exception):
    pass


# java.lang.Double.parseDouble accepts these decimal forms (after D -> E)
_JAVA_DOUBLE = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?[fFdD]?$")


def _java_double(text):
    text = text.upper().replace("D", "E")
    if not _JAVA_DOUBLE.match(text):
        raise OrekitParseError("NumberFormatException: %r" % text)
    return float(text)


def parse_icgem_like_orekit(text, max_parse_degree=10 ** 6, max_parse_order=10 ** 6):
    """Parses ICGEM text with the same rules as Orekit 10.3.

    Returns a dictionary with mu, ae, normalized, tide_system, c and s
    (triangular lists). Raises OrekitParseError where Orekit would throw.
    """
    normalized = True
    tide_system = "unknown"
    mu = float("nan")
    ae = float("nan")
    in_header = True
    c = None
    s = None
    ok_coeffs = False
    nan = float("nan")

    for line_number, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        tab = line.split()
        if in_header:
            if len(tab) == 2 and tab[0] == "product_type":
                if tab[1] != "gravity_field":
                    raise OrekitParseError("line %d: %s" % (line_number, line))
            elif len(tab) == 2 and tab[0].endswith("gravity_constant"):
                mu = _java_double(tab[1])
            elif len(tab) == 2 and tab[0] == "radius":
                ae = _java_double(tab[1])
            elif len(tab) == 2 and tab[0] == "max_degree":
                degree = min(max_parse_degree, int(tab[1]))
                order = min(max_parse_order, degree)
                c = [[nan] * (min(order, n) + 1) for n in range(degree + 1)]
                s = [[nan] * (min(order, n) + 1) for n in range(degree + 1)]
            elif len(tab) == 2 and tab[0] == "tide_system":
                if tab[1] not in ("zero_tide", "tide_free", "unknown"):
                    raise OrekitParseError("line %d: %s" % (line_number, line))
                tide_system = tab[1]
            elif len(tab) == 2 and tab[0] == "norm":
                if tab[1] == "fully_normalized":
                    normalized = True
                elif tab[1] == "unnormalized":
                    normalized = False
                else:
                    raise OrekitParseError("line %d: %s" % (line_number, line))
            elif len(tab) == 2 and tab[0] == "end_of_head":
                in_header = False
            # every other header line is ignored
        else:
            if len(tab) == 7 and tab[0] == "gfc":
                if c is None:
                    # Java would throw a NullPointerException here
                    raise OrekitParseError("gfc line before max_degree")
                i = int(tab[1])
                j = int(tab[2])
                if i < len(c) and j < len(c[i]):
                    for array, field in ((c, tab[3]), (s, tab[4])):
                        value = _java_double(field)
                        old = array[i][j]
                        if math.isnan(old) or old == 0.0:
                            array[i][j] = value
                        else:
                            raise OrekitParseError("duplicated coefficient %d %d" % (i, j))
                    ok_coeffs = True
            else:
                # Orekit 10.3 also accepts gfct/dot/trnd/asin/acos lines; the
                # converter never writes them, so they count as errors here
                raise OrekitParseError("line %d: %s" % (line_number, line))

    if math.isnan(ae) or math.isnan(mu) or not ok_coeffs:
        raise OrekitParseError("unexpected file format")

    # setRawCoefficients: default values, then no NaN may remain
    def set_if_unset(array, i, j, value):
        if len(array) > i and len(array[i]) > j and (math.isnan(array[i][j]) or array[i][j] == 0.0):
            array[i][j] = value

    set_if_unset(c, 0, 0, 1.0)
    set_if_unset(s, 0, 0, 0.0)
    set_if_unset(c, 1, 0, 0.0)
    set_if_unset(s, 1, 0, 0.0)
    set_if_unset(c, 1, 1, 0.0)
    set_if_unset(s, 1, 1, 0.0)
    for name, array in (("C", c), ("S", s)):
        for i, row in enumerate(array):
            for j, value in enumerate(row):
                if math.isnan(value):
                    raise OrekitParseError("missing coefficient %s %d %d" % (name, i, j))
    return {"mu": mu, "ae": ae, "normalized": normalized,
            "tide_system": tide_system, "c": c, "s": s}


# ---------------------------------------------------------------------------
# synthetic SHADR tables
# ---------------------------------------------------------------------------
def _pds_record(text, width):
    # PDS records: data, a pad of spaces, then CR LF
    return text.ljust(width) + "\r\n"


def make_shadr(degree=12, radius_km=1700.0, gm_km3s2=5000.0, norm_flag=1,
               ref_lon=0.0, ref_lat=0.0, first_degree=1, seed=1,
               fortran_exponent=False):
    """Builds a synthetic SHADR table and the coefficients it contains."""
    rng = random.Random(seed)
    header = "%23.16e,%23.16e,%23.16e,%5d,%5d,%5d,%23.16e,%23.16e" % (
        radius_km, gm_km3s2, 1.0e-6, degree, degree, norm_flag, ref_lon, ref_lat)
    lines = [_pds_record(header, 242)]
    coefficients = {}
    for n in range(first_degree, degree + 1):
        for m in range(n + 1):
            if n <= 1:
                values = (0.0, 0.0, 0.0, 0.0)
            else:
                values = (rng.uniform(-1e-4, 1e-4),
                          0.0 if m == 0 else rng.uniform(-1e-4, 1e-4),
                          rng.uniform(1e-13, 1e-11),
                          0.0 if m == 0 else rng.uniform(1e-13, 1e-11))
            coefficients[(n, m)] = values
            row = "%5d,%5d,%23.16e,%23.16e,%23.16e,%23.16e" % ((n, m) + values)
            if fortran_exponent:
                row = row.replace("e", "D")
            lines.append(_pds_record(row, 120))
    return "".join(lines), coefficients


def convert(text, max_degree=4, model_name="SYNTH", **kwargs):
    header, coefficients = sha.read_shadr(text.splitlines(True), max_degree)
    return sha.build_icgem(header, coefficients, max_degree, model_name, **kwargs)


# ---------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------
def test_header_values_are_converted_to_si():
    text, _ = make_shadr(radius_km=1738.0, gm_km3s2=4902.8001224453001)
    field = parse_icgem_like_orekit(convert(text))
    assert field["ae"] == 1738000.0
    assert field["mu"] == pytest.approx(4.9028001224453e12, rel=1e-15)
    assert field["normalized"] is True
    assert field["tide_system"] == "unknown"


def test_gm_conversion_adds_no_binary_rounding():
    text, _ = make_shadr(gm_km3s2=4902.8001224453)
    gfc = convert(text)
    assert "earth_gravity_constant    4902800122445.3\n" in gfc


def test_header_keywords_and_two_token_end_of_head():
    gfc = convert(make_shadr()[0], max_degree=3)
    lines = [line.split() for line in gfc.splitlines()]
    keys = [tokens[0] for tokens in lines if tokens]
    # Orekit leaves the header only on a two-token end_of_head line
    end = [tokens for tokens in lines if tokens and tokens[0] == "end_of_head"]
    assert len(end) == 1 and len(end[0]) == 2
    # max_degree must come before the first coefficient
    assert keys.index("max_degree") < keys.index("gfc")
    for key in ("product_type", "modelname", "earth_gravity_constant", "radius",
                "max_degree", "errors", "norm", "tide_system", "key"):
        assert key in keys[:keys.index("end_of_head")]
    # every line after the header is a seven token gfc line
    after = [tokens for tokens in lines[[t[:1] for t in lines].index(["end_of_head"]) + 1:] if tokens]
    assert all(len(tokens) == 7 and tokens[0] == "gfc" for tokens in after)


def test_truncation_and_coefficients_round_trip():
    text, coefficients = make_shadr(degree=12)
    gfc = convert(text, max_degree=5)
    field = parse_icgem_like_orekit(gfc)
    assert len(field["c"]) == 6
    assert "max_degree                5" in gfc
    assert not re.search(r"^gfc\s+6\s", gfc, re.M)
    gfc_rows = [line for line in gfc.splitlines() if line.startswith("gfc")]
    assert len(gfc_rows) == sum(n + 1 for n in range(6))
    for n in range(2, 6):
        for m in range(n + 1):
            # 17 significant figures give an exact round trip
            assert field["c"][n][m] == coefficients[(n, m)][0]
            assert field["s"][n][m] == coefficients[(n, m)][1]


def test_reading_stops_at_first_row_above_max_degree():
    text, _ = make_shadr(degree=6)
    # anything after the first unused row must not be read (the real table is
    # very large and a partial download ends in a cut line)
    lines = text.splitlines(True)
    cut = next(k for k, line in enumerate(lines) if line.lstrip().startswith("5,"))
    partial = "".join(lines[:cut + 1]) + "    5,    1, not a number"
    header, coefficients = sha.read_shadr(partial.splitlines(True), 4)
    assert max(n for n, _ in coefficients) == 4


def test_c00_is_added_when_absent():
    text, _ = make_shadr(first_degree=1)
    field = parse_icgem_like_orekit(convert(text))
    assert field["c"][0][0] == 1.0
    assert re.search(r"^gfc\s+0\s+0\s+1\.0+e\+00\s", convert(text), re.M)


def test_degree_one_is_added_when_absent():
    text, _ = make_shadr(first_degree=2)
    gfc = convert(text)
    field = parse_icgem_like_orekit(gfc)
    assert field["c"][1] == [0.0, 0.0] and field["s"][1] == [0.0, 0.0]
    assert re.search(r"^gfc\s+1\s+1\s", gfc, re.M)


def test_c00_given_as_one_is_kept_once():
    text, _ = make_shadr(first_degree=1)
    lines = text.splitlines(True)
    c00 = _pds_record("%5d,%5d,%23.16e,%23.16e,%23.16e,%23.16e" % (0, 0, 1.0, 0.0, 0.0, 0.0), 120)
    gfc = convert("".join([lines[0], c00] + lines[1:]))
    assert len(re.findall(r"^gfc\s+0\s+0\s", gfc, re.M)) == 1
    assert parse_icgem_like_orekit(gfc)["c"][0][0] == 1.0


def test_c00_other_than_one_is_rejected():
    text, _ = make_shadr(first_degree=1)
    lines = text.splitlines(True)
    c00 = _pds_record("%5d,%5d,%23.16e,%23.16e,%23.16e,%23.16e" % (0, 0, 0.5, 0.0, 0.0, 0.0), 120)
    with pytest.raises(ValueError, match="C00"):
        convert("".join([lines[0], c00] + lines[1:]))


def test_missing_coefficient_is_rejected():
    text, _ = make_shadr()
    lines = [line for line in text.splitlines(True) if not line.lstrip().startswith("3,    2,")]
    with pytest.raises(ValueError, match="missing"):
        convert("".join(lines))


def test_duplicate_coefficient_is_rejected():
    text, _ = make_shadr()
    lines = text.splitlines(True)
    with pytest.raises(ValueError, match="twice"):
        convert("".join(lines[:5] + [lines[4]] + lines[5:]))


def test_table_degree_below_max_degree_is_rejected():
    text, _ = make_shadr(degree=3)
    with pytest.raises(ValueError, match="only goes to degree"):
        convert(text, max_degree=10)


def test_normalisation_flag_and_reference_point():
    text, _ = make_shadr(norm_flag=0)
    gfc = convert(text)
    assert "norm                      unnormalized" in gfc
    assert parse_icgem_like_orekit(gfc)["normalized"] is False
    with pytest.raises(ValueError, match="normalisation"):
        convert(make_shadr(norm_flag=2)[0])
    with pytest.raises(ValueError, match="reference"):
        convert(make_shadr(ref_lon=10.0)[0])


def test_fortran_exponents_are_accepted():
    text, coefficients = make_shadr(fortran_exponent=True)
    field = parse_icgem_like_orekit(convert(text))
    assert field["c"][3][2] == coefficients[(3, 2)][0]


def test_comment_that_looks_like_a_keyword_is_rejected():
    text, _ = make_shadr()
    with pytest.raises(ValueError, match="keyword"):
        convert(text, comments=["radius 5"])
    with pytest.raises(ValueError, match="keyword"):
        convert(text, comments=["moon_gravity_constant 1"])
    # a comment with any other token count is ignored by Orekit
    field = parse_icgem_like_orekit(convert(text, comments=["radius of the Moon in km"]))
    assert field["ae"] == 1700000.0


def test_default_comments_do_not_change_the_field():
    text, _ = make_shadr()
    header, coefficients = sha.read_shadr(text.splitlines(True), 4)
    comments = sha.default_comments(header, 4, "SYNTH", sha.GRGM1200A_URL)
    assert any("principal-axes" in line for line in comments)
    gfc = sha.build_icgem(header, coefficients, 4, "SYNTH", comments=comments)
    field = parse_icgem_like_orekit(gfc)
    assert field["ae"] == 1700000.0 and field["mu"] == 5.0e12


def test_python_parser_is_strict():
    # sanity checks that the Orekit copy fails where Orekit fails
    gfc = convert(make_shadr()[0])
    with pytest.raises(OrekitParseError):
        parse_icgem_like_orekit(gfc.replace("end_of_head ====", "end_of_head\n===="))
    with pytest.raises(OrekitParseError):
        parse_icgem_like_orekit(re.sub(r"^gfc\s+3\s+2\s.*\n", "", gfc, flags=re.M))
    with pytest.raises(OrekitParseError):
        parse_icgem_like_orekit(gfc + "a comment after the header\n")
    with pytest.raises(OrekitParseError):
        parse_icgem_like_orekit(gfc.replace("radius ", "radius_km "))


def test_cli_writes_file(tmp_path):
    text, coefficients = make_shadr(degree=5)
    source = tmp_path / "synthetic_sha.tab"
    source.write_bytes(text.encode("ascii"))
    output = tmp_path / "out.gfc"
    assert sha.main([str(source), "-o", str(output), "--max-degree", "3",
                     "--model-name", "SYNTH", "--source-url", "synthetic"]) == 0
    raw = output.read_bytes()
    assert b"\r" not in raw
    field = parse_icgem_like_orekit(raw.decode("ascii"))
    assert len(field["c"]) == 4
    assert field["c"][3][3] == coefficients[(3, 3)][0]
    assert b"Source: synthetic" in raw


def test_default_output_name_matches_config_pattern():
    assert re.match(config.settings.gravity.file_pattern, os.path.basename(sha.DEFAULT_OUTPUT))
    assert re.match(config.settings.gravity.file_pattern, os.path.basename(GFC_PATH))
    assert os.path.dirname(GFC_PATH) == config.settings.gravity.data_dir


@pytest.mark.shipped_data
def test_committed_lunar_field_parses_like_orekit():
    # checks the shipped data file (public NASA model data, not synthetic).
    # The default run skips it (see pytest.ini); run it with
    #   pytest -m shipped_data
    with open(GFC_PATH, "r") as f:
        field = parse_icgem_like_orekit(f.read(), config.settings.gravity.degree, config.settings.gravity.order)
    assert field["ae"] == 1738000.0
    assert field["mu"] == pytest.approx(4.9028e12, rel=1e-4)
    assert len(field["c"]) == config.settings.gravity.degree + 1
    # lunar J2 = -sqrt(5) * C20 is about 2.03e-4 (the Earth value is 1.08e-3)
    assert -math.sqrt(5.0) * field["c"][2][0] == pytest.approx(2.03e-4, rel=0.01)
