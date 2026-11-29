# Lunar gravity field data

This folder contains the lunar gravity field that `propagator.py` uses.
`orekit_setup.moon_gravity_provider()` loads it with an Orekit
`ICGEMFormatReader` for the file name pattern `config.GRAVITY_FILE_PATTERN`
(`gravity.file_pattern` in `config.yaml`, now `^grgm1200a_deg20\.gfc$`),
from the folder `gravity.data_dir`.

Do not use `orekit-data.zip` for the lunar field. That archive contains only
the EIGEN-6S field, which is an Earth gravity field.

## `grgm1200a_deg20.gfc`

The same model, made in the same way, truncated to degree and order 20
(the first 40 kB of the table, `--max-degree 20`). Its coefficients up to
degree 10 are the same as those of `grgm1200a_deg10.gfc`. It is used since
the semi-major axis can go down to 3500 km (1760 km altitude), where the
terms from degree 11 to 20 are no longer small. At degree 20 the rotation
between the PA frame and the IAU frame (see Frame below) is still of the
order of arcminutes and is not corrected.

## `grgm1200a_deg10.gfc`

The field of the first run (`gravity.degree` 10).

| Item | Value |
| --- | --- |
| Model | GRGM1200A (GSFC, GRAIL primary and extended mission data) |
| Reference | Lemoine et al. (2014), Geophys. Res. Lett., doi:10.1002/2014GL060027 |
| PDS data set | GRAIL-L-LGRS-5-RDR-V1.0, product `GGGRX_1200A_SHA.TAB` |
| Source URL | <https://pds-geosciences.wustl.edu/grail/grail-l-lgrs-5-rdr-v1/grail_1001/shadr/gggrx_1200a_sha.tab> |
| Label | `gggrx_1200a_sha.lbl` in the same PDS folder |
| Truncation | degree and order 10 (the full model goes to 1200) |
| Format | ICGEM, `norm fully_normalized`, `errors calibrated`, `tide_system unknown` |
| Reference radius | 1738.0 km (`radius 1738000.0` m in the file) |
| GM | 4902.8001224453001 km^3/s^2 from the table header (`earth_gravity_constant 4902800122445.3` m^3/s^2 in the file) |

Notes:

- The PDS label quotes GM = 4902.80011526323 km^3/s^2. The table header
  gives 4902.8001224453001 km^3/s^2. The file uses the table header value.
  The difference is about 1.5e-9 relative and has no effect on the results.
- The ICGEM keyword is `earth_gravity_constant` because the ICGEM format
  names it so for every body. Orekit accepts any key that ends in
  `gravity_constant`.
- The SHADR table starts at degree 1. The converter adds C00 = 1 (the
  coefficients are normalised by GM). Degree 1 is zero because the origin is
  the centre of mass.
- The uncertainties are the calibrated values of the table (the formal values
  multiplied by 1.635).

### Frame

GRGM1200A is given in the lunar principal-axes (PA) frame of the DE430
ephemeris. Orekit's Moon body-oriented frame
(`CelestialBodyFactory.getMoon().getBodyOrientedFrame()`) follows the IAU
rotation model, which is close to the mean-Earth/polar-axis frame. The two
frames differ by angles of the order of arcminutes. At degree 10 the effect
of this rotation on the force is negligible for this study, so no frame
correction is applied.

## How to make the file again

The SHADR table is sorted by degree, so only the first rows are necessary.
The full table is very large (about 88 MB). Download only the first 20 kB and
convert them:

```sh
mkdir -p /tmp/grgm1200a
curl -r 0-20000 -o /tmp/grgm1200a/gggrx_1200a_sha_head.tab \
    https://pds-geosciences.wustl.edu/grail/grail-l-lgrs-5-rdr-v1/grail_1001/shadr/gggrx_1200a_sha.tab
python tools/sha_to_icgem.py /tmp/grgm1200a/gggrx_1200a_sha_head.tab \
    -o data/grgm1200a_deg10.gfc --max-degree 10 --model-name GRGM1200A
```

The converter (`tools/sha_to_icgem.py`) stops at the first row above the
maximum degree, and it gives an error if a coefficient is missing or appears
twice. To use a higher degree, download more bytes (each row is 122 bytes),
change `--max-degree` and the file name, and change `gravity.degree`,
`gravity.order` and `gravity.file_pattern` in `config.yaml`.
