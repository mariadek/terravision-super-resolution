# PRISMA Hyperspectral Pansharpening

Part of the [TERRAVISION Super-Resolution Workflows](../README.md), developed within the Horizon Europe TERRAVISION project.

This workflow combines PRISMA Level-2A hyperspectral observations at nominal 30 m pixel spacing with the simultaneously acquired 5 m panchromatic (PAN) image to reconstruct a hyperspectral product on a 5 m grid. Sentinel-2 imagery supports geolocation correction. The workflow is intended to support mining and environmental Earth observation applications while retaining spectral information as far as possible.

## Methodology

The implementation uses adaptive Gram–Schmidt component substitution, a classical data-fusion method rather than a trained neural network. The nominal spatial scale factor is 6.

1. Prepare PRISMA VNIR/SWIR and PAN data and obtain suitable Sentinel-2 imagery for geolocation correction.
2. Co-register imagery and crop to the common area.
3. Downsample PAN to the hyperspectral grid and estimate synthetic intensity using least-squares regression on centered hyperspectral bands.
4. Orthogonalize the centered hyperspectral bands with respect to the synthetic intensity and preceding Gram–Schmidt components.
5. Adjust the high-resolution PAN mean and standard deviation to match the synthetic intensity.
6. Optionally crop to the area of interest (AOI), interpolate the orthogonal components to the PAN grid, substitute the adjusted PAN intensity and invert the transform. Reconstruction supports padded spatial chunks.
7. Export the reconstructed hyperspectral raster and optionally publish to S3 and STAC.

See [`src/pansharpening.py`](src/pansharpening.py) for the implementation.

```mermaid
flowchart TD
    A[PRISMA L2A HS 30 m and PAN 5 m] --> C[Preprocessing and co-registration]
    B[Sentinel-2 L2A geolocation reference] --> C
    C --> D[Common-area crop]
    D --> E[Synthetic intensity and Gram-Schmidt transform]
    E --> F[PAN gain and bias adjustment]
    F --> G[Optional AOI crop and inverse transform on 5 m grid]
    G --> H[GeoTIFF / COG]
    H -.-> I[Optional S3 and STAC publication]
```

## Input data

| Dataset | Nominal pixel spacing | Role |
| --- | --- | --- |
| PRISMA L2A VNIR/SWIR | 30 m | Hyperspectral information |
| PRISMA PAN | 5 m | Spatial detail for fusion |
| Sentinel-2 L2A | 10 m reference bands | Geolocation correction |

Obtain PRISMA products manually from the [ASI PRISMA portal](https://prisma.asi.it/) and place them in the configured `input.prisma_directory` (default `data/PRISMA_RAW_DATA/`). Sentinel-2 data are retrieved through the [Copernicus Data Space Ecosystem](https://dataspace.copernicus.eu/). Access and redistribution are subject to the respective provider terms. Do not assume the software license covers satellite data.

## Installation

Run commands from the workflow directory:

```bash
git clone https://github.com/mariadek/terravision-super-resolution.git
cd terravision-super-resolution/prisma-pansharpening
conda env create -f environment.yml
conda activate pansharpen
python -m pip install -r requirements.txt
```

Alternatively, install Docker and Docker Compose and build the supplied image:

```bash
docker compose build prisma_pansharp
```

The environment and container specifications are provided, but dependencies are not fully locked. Exact cross-platform reproducibility has not been established.

## Authentication

Register for CDSE access and configure credentials locally. ICCS and S3 credentials may also be needed when using the corresponding services.

```dotenv
CDSE_USERNAME=
CDSE_PASSWORD=
ICCS_USERNAME=
ICCS_PASSWORD=
AWS_ACCESS_KEY_ID=
AWS_SECRET_ACCESS_KEY=
```

Store real credentials in an untracked `.env` file or inject them through a secure environment. Never commit secrets. For native execution, ensure the variables are exported or loaded by the application.

**Docker configuration note:** the current `docker-compose.yml` references `.env.example`. Change that `env_file` entry locally to `.env` before running with real credentials. Keep `.env.example` free of secrets and ensure `.env` is ignored by Git.

## Configuration

Review [`configs/config.yaml`](configs/config.yaml) before execution.

| Parameter | Repository default | Purpose |
| --- | --- | --- |
| `input.prisma_directory` | `data/PRISMA_RAW_DATA/` | Local PRISMA input directory |
| `input.sen2_data_root` | `data/sentinel2/sentinel-2-l2a` | Sentinel-2 data location |
| `search.min_overlap` | 70 | Minimum overlap search setting |
| `search.max_cloud_cover` | 20 | Maximum cloud cover search setting |
| `search.max_time_difference_hours` | 1 | Acquisition time difference limit |
| `processing.crop_to_aoi` | `True` | Enable AOI cropping |
| `processing.pansharpening.max_workers` | 2 | Worker configuration |
| `output_directory` | `outputs` | Output directory |
| `output_COG` | `True` | Enable COG output |
| `cleanup_data_tmp` | `False` | Retain temporary data |
| `storage.s3.enabled` | `True` | Enable S3 publication |
| `stac.enabled` | `True` | Enable STAC publication |

For local-only processing, copy the configuration to `configs/local.yaml` and set both `storage.s3.enabled` and `stac.enabled` to `False` while retaining the other settings. The default configuration targets project infrastructure and may require permissions unavailable to external users. The legacy `input.enmap_data_root` key is present in the current configuration; it is not a PRISMA input requirement established by the entry point.

## Usage

The entry point expects a JSON object containing both `aoi` and `prisma_scenes`. Use the supplied [`examples/La_Zarza_aoi.json`](examples/La_Zarza_aoi.json) as a starting point and verify that the listed PRISMA scenes are available locally.

### Python

```bash
python src/main.py --user_input examples/La_Zarza_aoi.json --config configs/local.yaml
```

The optional `--config` argument defaults to `configs/config.yaml`; use the local configuration above to avoid unintended external publication.

### Docker

After preparing the local configuration and credential file:

```bash
PRISMA_FILE=examples/La_Zarza_aoi.json CONFIG_FILE=configs/local.yaml docker compose run --rm prisma_pansharp
```

Despite its name, `PRISMA_FILE` must point to the input JSON, not a PRISMA ZIP archive. The current Compose defaults should not be relied on: explicitly supply both variables.

## Outputs

The primary output is a reconstructed hyperspectral GeoTIFF on the PAN grid, with nominal 5 m pixel spacing. The reconstruction code writes float32 values, band descriptions, wavelength and full width at half maximum (FWHM) metadata, and uses the PAN CRS and transform. It declares zero as nodata; verify masks and valid zero-valued pixels before analysis. COG conversion and S3/STAC publication are configurable.

## Scientific evaluation

### Status

The following is a recommended validation protocol, not a report of completed experiments. Independent quantitative PRISMA benchmark results are not documented here.

### Reduced-resolution validation

When independent 5 m hyperspectral reference data are unavailable, use a Wald-style reduced-resolution experiment preserving the nominal 6:1 scale ratio:

1. Select representative, co-registered PRISMA HS (30 m) and PAN (5 m) scenes and retain the original 30 m HS as reference.
2. Low-pass filter and downsample HS from 30 m to 180 m and PAN from 5 m to 30 m. Document the degradation operator and its assumptions about sensor spatial response.
3. Apply the same fusion method to the degraded pair to reconstruct HS on the 30 m grid.
4. Compare against the original 30 m HS using a common valid-pixel mask, excluding clouds, invalid bands, nodata and affected borders.
5. Compare against interpolation-only baselines, such as bilinear and bicubic interpolation, using the same inputs and masks.
6. Repeat across independent scenes and report per-band and aggregate results, including VNIR/SWIR performance and variability across sites.

| Metric | Interpretation | Preferred direction |
| --- | --- | --- |
| SAM | Spectral angle between reconstructed and reference spectra | Lower |
| ERGAS | Relative multispectral reconstruction error (scale ratio 6) | Lower |
| RMSE | Radiometric reconstruction error | Lower |
| PSNR | Reconstruction fidelity with documented data range | Higher |
| SSIM | Structural similarity with documented data range | Higher |
| CC | Per-band Pearson correlation | Closer to 1 |

Report SAM units, reflectance scaling, valid band selection, masking and metric aggregation. Handle zero-norm spectra, constant bands and near-zero reference means explicitly. Include spectral profiles and absorption-feature comparisons for mining applications.

### Full-resolution assessment

At 5 m, assess consistency by degrading reconstructed HS back to the original 30 m grid, inspecting spectral distortion, spatial artifacts and PAN alignment. Such checks complement reduced-resolution validation but do not establish true 5 m hyperspectral accuracy. Independent high-resolution hyperspectral observations would be needed for direct reference-based validation.

## Scientific limitations and known issues

- The 5 m output grid does not establish an effective 5 m spectral resolving power. PAN-guided details are estimates rather than independent hyperspectral measurements.
- PAN spectral coverage differs from the full VNIR/SWIR range. Detail injection can distort spectral signatures, especially outside the PAN response range.
- Co-registration errors, clouds, temporal differences in Sentinel-2 reference imagery and invalid bands can affect results.
- The current implementation requires numerical safeguards for zero PAN variance and near-zero Gram–Schmidt projection denominators. Inspect outputs for non-finite values and artifacts.
- Some entry-point messages still refer to EnMAP; this is a known naming issue in the current PRISMA code.
- No uncertainty calibration or independent full-resolution validation is claimed.

## Reproducibility

For each experiment, record the repository commit, input scene identifiers and acquisition times, AOI, configuration (without secrets), software versions, CRS and grid alignment, selected bands, masks, degradation parameters, baseline methods and metric results. Archive configurations and permissible derived outputs according to project data-management requirements.

## References and citation

- Laben, C. A. and Brower, B. V. (2000). *Process for enhancing the spatial resolution of multispectral imagery using pan-sharpening*. US Patent 6,011,875. [Reference](https://patents.google.com/patent/US6011875A/en).
- Wald, L., Ranchin, T. and Mangolini, M. (1997). *Fusion of satellite images of different spatial resolutions: Assessing the quality of resulting images*. Photogrammetric Engineering & Remote Sensing, 63(6), 691–699.

When using this workflow, cite the TERRAVISION repository and the specific release or commit used, alongside the relevant method and data-provider references. A release DOI is not asserted here.

## License and project acknowledgement

The software is distributed under the [MIT license](../LICENSE). Satellite data and third-party dependencies may have separate terms.

This workflow is developed within the Horizon Europe TERRAVISION project. See the [main repository](../README.md) for project information and funding acknowledgement.

## Support

Report reproducible issues through the [repository issue tracker](https://github.com/mariadek/terravision-super-resolution/issues), including the commit, sanitized configuration, environment and relevant logs. Do not include credentials or restricted data.
