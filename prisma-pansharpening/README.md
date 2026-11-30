# PRISMA Hyperspectral Pansharpening

This directory contains the **PRISMA hyperspectral pansharpening workflow** developed within the **TERRAVISION Horizon Europe project**. The workflow enhances the spatial resolution of PRISMA hyperspectral imagery from **30 m to 5 m** by exploiting the high-spatial-resolution PRISMA panchromatic image acquired simultaneously with the hyperspectral image.

## Methodology

The workflow combines the spectral information contained in the **PRISMA hyperspectral data** with the higher-resolution spatial information provided by **PRISMA 5 m panchromatic band** using the **Gram-Schmidt Pan Sharpening** method.

```text

                    PRISMA
                      │
                      ▼
                Find/download manually
                      │
                      │
SENTINEL-2 ───► Find/download
                      │
                      ▼
                Preprocessing
                      │
          ┌───────────┴──────────┐
          │                      │
        PRISMA                   S2
          │                      │
          └───────────┬──────────┘
                      ▼
               Co-registration
                      │
                      ▼  
            Common-area cropping
                      │
                      ▼  
            Pansharpening stage 1
                      │
                      ▼  
               Optional AOI crop
                      │
                      ▼  
         Pansharpening reconstruction
                      │
                      ▼
                 GeoTIFF/COG
                      │
                      ├──────────────► S3
                      │
                      ▼
                  STAC Item
                      │
                      ▼
                 STAC Catalog
```

## Hyperspectral preprocessing

DN values are converted to reflectance, and spectral metadata and error masks are reordered together. Bands flagged invalid, with zero wavelength, in the intervals 406–424, 1317–1533 or 1784–2035 nm, or with at least 10% defective pixels are excluded. Cross-track illumination correction uses separate VNIR/SWIR column profiles (20% sampling, minimum 30 samples, Gaussian sigma 8 columns, gains 0.8–1.25, seed 42). Additive-noise SNR screening retains bands at or above 10 dB. These are experimental preprocessing choices; validate their effect on mineral absorption features. Error matrix orientation assumes the same raw axes as the DN cube and requires confirmation on real HE5 data. Defective pixels are exported as zero nodata for compatibility with the current production pipeline. Production GSA is not yet fully mask-aware. Use a fresh tmp directory when changing preprocessing.

## Data

The workflow uses:

* **PRISMA Level-2D (L2D) hyperspectral VNIR/SWIR** products at 30 m spatial resolution, retrieved from the PRISMA ASI service.
* **Sentinel-2  Level-2A (L2A)** multispectral imagery at 10 m spatial resolution, retrieved from the Copernicus Data Space Ecosystem (CDSE) STAC catalogue and used to correct geolocation.

## Installation

Clone via:
```bash
      git clone https://github.com/mariadek/terravision-super-resolution.git
      cd terravision-super-resolution/prisma-pansharpening
```

1. Create a Python environment (conda):
```bash
      conda env create -f environment.yml
      conda activate pansharp
```

2. Install dependencies with pip
```bash
      pip install -r requirements.txt
```

## Authentication

The workflow downloads data from the Copernicus Data Space Ecosystem (CDSE) and requires authentication.

Credentials should be provided through environment variables and should not be stored directly in the source code or committed to Git.

1. Copernicus Data Space Ecosystem (CDSE)

Create a free CDSE account:

   1. Go to the [Copernicus Data Space Ecosystem](https://dataspace.copernicus.eu/).
   2. Click Register and create an account.
   3. Verify your email address using the verification email sent by CDSE.
   4. Use the email/username and password associated with your account as your CDSE credentials.

For additional information, see the official CDSE registration documentation.

2. Configure environment variables

Before running the workflow, define the credentials as environment variables.

Using a .env file

If the project supports loading a .env file, create a file named .env in the project root:

CDSE_USERNAME=your_cdse_username
CDSE_PASSWORD=your_cdse_password
ICCS_STAC_USERNAME=your_iccs_username
ICCS_STAC_PASSWORD=your_iccs_password

Make sure .env is included in .gitignore:

.env

Important: Never commit usernames, passwords, access tokens, or other credentials to the repository.

A .env.example file can be committed to show which variables are required without exposing credentials:

CDSE_USERNAME=
CDSE_PASSWORD=
ICCS_STAC_USERNAME=
ICCS_STAC_PASSWORD=

## Usage

### Python 
Run with a custom configuration file:

```bash
      python src/main.py --user_input ./examples/La_Zarza_aoi.json --config ./configs/config.yaml
```
Or run without specifying a configuration file:
```bash
      python src/main.py --user_input ./examples/La_Zarza_aoi.json
```
**Note**: The --config argument is optional.

### Docker
```bash
      PRISMA_FILE=examples/La_Zarza_aoi.json CONFIG_FILE=configs/config.yaml docker compose run --rm prisma_pansharp
```
## Outputs

The uploaded pipeline currently writes production GeoTIFFs in its temporary processing directory; publication and final COG export are not active in this version. Validation reports are written separately to `outputs/validation`.

The primary output is a spatially enhanced **PRISMA hyperspectral product** with a target spatial resolution of **5 m**.

## Reduced-resolution validation

An optional assessment follows the EnMAP workflow, adapted to PRISMA's **6x**
ratio. It uses the original retained/coregistered **30 m HS** cube and the raw
**5 m PRISMA PAN**, before orthogonalization or PAN adjustment. It does not
require a final 5 m pansharpened product and makes no claim of independent
5 m reference accuracy. Sentinel-2 is only the geometric reference, not PAN
input for this experiment.

Install in the existing processing environment:

```bash
pip install -r requirements-validation.txt
```

Run from `prisma-pansharpening/` without download or publication credentials:

```bash
python src/validate_prisma.py \
  --hs /path/retained_coregistered_PRISMA_30m.tif \
  --pan /path/raw_coregistered_PRISMA_PAN_5m.tif \
  --output-dir outputs/validation/site_scene
```

Inputs must share a north-up CRS, a 6x pixel-size ratio and integer alignment
on the fine grid. The validator rejects fractional offsets rather than
silently resampling them. Coregister and mask clouds/invalid reflectance first.
A common 30 m footprint is trimmed to complete 6x6 cells. Both inputs are
Gaussian-smoothed and block-averaged by six: **180 m HS + 30 m PAN -> 30 m HS**.
The original 30 m observations are the withheld reference. The existing PRISMA
GSA functions fit all retained bands on the degraded pair and reconstruct using
the production float32 second-stage routine. Bilinear interpolation of the
same 180 m HS cube supplies the baseline.

Gaussian sigma defaults to 1.5 pixels of each source grid, with
radius=ceil(3*sigma), reflective boundaries and strict valid support. This is an
assumed Wald-style operator, not a calibrated PRISMA MTF. Strip reads include
halos to avoid filtering seams. Invalid degraded inputs produce an unavailable
result with a reason: the existing GSA requires a fully valid rectangle. Missing
values are not filled. GSA fitting still loads the common degraded pair in
memory; select an appropriate valid crop for large scenes.

Enable the optional pipeline step in `configs/config.yaml`:

```yaml
validation:
  enabled: true
  modes: [reduced]
  output_directory: outputs/validation
  border: 0
  metric_divisor: 1
  degradation_sigma: 1.5
  bands: null
```

Then use the normal `src/main.py` command. Validation runs after registration
and common cropping, before first-stage GSA. With AOI cropping enabled it
validates the raw pair in the requested AOI. It does not change the normal
production output or publish validation intermediates. Disabled validation
imports no add-on dependencies. `--modes reduced` is an optional standalone
compatibility flag; full-resolution assessment is not supported.

### Metrics and outputs

- Per-band RMSE and arithmetic mean band RMSE, in source units divided by
  `metric_divisor` (default 1; do not apply a DN scale to already scaled reflectance).
- SAM: mean valid nonzero-spectrum angle in degrees.
- ERGAS: whole-footprint relative error with the scale ratio fixed at **6**.
- Q2n: sewar multiband index averaged over complete valid 32x32 blocks;
  incomplete, invalid and undefined support is reported explicitly.

No PyTorch, TorchMetrics, full-resolution QNR or RQNR dependency is introduced.
`--bands` takes unique 1-based indices in the RETAINED cube and limits metrics
only. Reconstruction always uses all retained bands. `--border` excludes outer
30 m reference pixels. Keep masks, scaling, band selection and degradation
fixed across comparisons. Errors/SAM/ERGAS are pooled over valid pixels, not
averaged by reconstruction chunk. Undefined metrics are null.

Each run allocates a fresh numbered folder to preserve earlier outputs:

- `metrics.json`: scores, input paths, selected bands, window/trim, degradation
  and unavailable-result explanations.
- `metrics.csv`: model/bilinear multiband scores and per-band RMSE.
- `reduced/reference_30m.tif`: retained original HS reference.
- `reduced/input_180m.tif`, `reduced/guidance_30m.tif`: degraded inputs.
- `reduced/*Pansharpened.tif`: reconstructed 30 m HS cube.
- `reduced/bilinear_30m.tif`: baseline; other files are GSA intermediates.

Wavelength/FWHM metadata are passed to the reconstructed product when present.
Record the code commit, source products, registration, band screening and
validation configuration with reported results. Scores quantify reconstruction
at **30 m**, subject to scale-transfer assumptions, rather than observed 5 m
spectral accuracy.

Run numerical and GeoTIFF integration checks with:

```bash
python -m unittest discover -s tests -v
```

## License

This workflow is distributed under the same open-source license as the main TERRAVISION Super-Resolution repository. See the [`LICENSE`](../LICENSE) file for details.

