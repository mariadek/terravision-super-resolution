# Sentinel-3 LST Thermal Sharpening

Developed within the **TERRAVISION Horizon Europe project**, this workflow estimates land surface temperature (LST) on a 10 m output grid using Sentinel-3 SLSTR Level-2 LST observations (nominally 1 km) and super-resolved Sentinel-2 Level-2A multispectral reflectance. The output is a model-derived estimate, not an independent thermal observation at 10 m.

## Methodology

The workflow adopts the Data Mining Sharpener (DMS) approach of [Gao et al. (2012)](https://doi.org/10.3390/rs4113287). DMS learns relationships between coarse-scale thermal observations and optical reflectance using regression trees. Fine-grid optical predictors are aggregated to the thermal grid for training; the learned relationships are then applied to fine-grid predictors. In the original DMS approach, residual correction improves consistency with the coarse thermal observations. Such consistency must be checked for each implementation and scene.

The nominal linear sharpening ratio is 100 (1,000 m / 10 m). The implementation's scale-factor assumptions require aligned grids with compatible CRS, origins and pixel sizes. Verify alignment before processing.

```mermaid
flowchart TD
  A[Sentinel-3 SLSTR LST - 1 km] --> C[Scene matching and preprocessing]
  B[Sentinel-2 SR reflectance - 10 m] --> C
  C --> D[Aggregate optical predictors to thermal grid]
  D --> E[Fit regression-tree model]
  E --> F[Predict LST on 10 m grid]
  C --> F
  F --> G[Coarse-scale consistency assessment recommended]
  F --> H[GeoTIFF / COG]
  H -. Optional .-> I[S3 / STAC publication]
```

## Input data

| Dataset | Nominal pixel spacing | Role | Provider |
| --- | --- | --- | --- |
| Sentinel-3 SLSTR Level-2 LST | 1 km | Thermal target | [CDSE](https://dataspace.copernicus.eu/) |
| Sentinel-2 L2A super-resolved reflectance | 10 m | Optical predictors | [ICCS STAC collection](https://platform-eo.iccs.gr/stac-browser/stac/collections/sentinel-2-l2a-sr-10m) |

The optical products are derived from the [Sentinel-2 super-resolution workflow](../sentinel2-sr-10m/README.md). Their reconstruction errors may propagate into LST predictions. Record source product identifiers, acquisition times, quality flags, masks and radiometric scales. Apply the providers' data access and redistribution conditions independently of the software license.

## Installation

Clone the repository and work from this workflow directory:

```bash
git clone https://github.com/mariadek/terravision-super-resolution.git
cd terravision-super-resolution/sentinel3lst-sharpening
```

### Docker (recommended)

Install Docker and Docker Compose v2. The supplied [Dockerfile](Dockerfile) defines a Python 3.11 Conda environment with GDAL, Rasterio, NumPy, SciPy and other geospatial dependencies.

```bash
docker compose build thermalsharpening
```

### Native Python environment

The workflow does not currently have a standalone `environment.yml`. For native execution, reproduce the Conda dependencies listed in the Dockerfile and then install the additional Python requirements:

```bash
python -m pip install -r requirements.txt
```

Use a compatible Python 3.11 environment with GDAL and the required geospatial libraries already installed. Full portability and exact build reproducibility have not yet been demonstrated; the Docker base image currently uses the `latest` tag.

## Authentication

Create a local `.env` file in this workflow directory for Docker Compose. Supply the credentials required by the configured data services:

```dotenv
CDSE_USERNAME=
CDSE_PASSWORD=
ICCS_USERNAME=
ICCS_PASSWORD=
```

For native execution, provide the same values through environment variables. S3 credentials are needed only when authorized S3 publication is configured. Never commit credentials or tokens; verify that `.env` is ignored by Git. Register or request access with the relevant providers before attempting downloads.

## Usage

The input JSON contains an `aoi` GeoJSON Polygon or MultiPolygon and an optional `datetime` string (acquisition date or interval). See [La_Zarza_aoi.json](examples/La_Zarza_aoi.json) for a worked input example. A valid input does not guarantee suitable coincident imagery is available.

### Python

```bash
python src/main.py --user_input examples/La_Zarza_aoi.json --config configs/config.yaml
```

The configuration argument is optional and defaults to `configs/config.yaml`.

### Docker

```bash
USER_INPUT=examples/La_Zarza_aoi.json docker compose run --rm thermalsharpening
```

Compose mounts the workflow directory at `/app` and its `data` directory at `/data`. Native runs may require changing the input directory to a writable local path. Compose currently passes only `--user_input`; the default configuration is used.

## Configuration

Edit [configs/config.yaml](configs/config.yaml) before running.

| Parameter | Default | Description |
| --- | --- | --- |
| `input.directory` | `/data/sentinel3slstr` | Input data location |
| `search.max_cloud_cover` | 10 | Cloud-cover search threshold |
| `search.min_overlap` | 80 | Minimum overlap search threshold |
| `search.max_time_difference_hours` | 1 | Maximum acquisition-time difference |
| `output.directory` | `outputs` | Output directory |
| `output.format` | `GeoTIFF` | Output format |
| `output_COG` | `true` | Cloud-optimized output option |
| `cleanup_data_tmp` | `false` | Temporary-data cleanup option |
| `storage.s3.enabled` | `false` | Optional external object storage |
| `stac.enabled` | `false` | Optional STAC publication |

Keep external publication disabled for local evaluation unless access, authorization and data rights have been confirmed. Scene-level cloud thresholds do not replace pixel-level quality masking.

## Outputs

The workflow produces a spatially sharpened LST raster on a nominal 10 m grid, with optional COG and external publication. Verify CRS, affine transform, nodata, temperature units, scale/offset, valid range and source acquisition metadata before downstream use. Do not interpret LST as air temperature. Retain the native LST and optical inputs for comparison.

## Scientific evaluation

**Status:** the following is a recommended validation protocol. Independent benchmark results are not documented in this README; this section does not imply an implemented automated validator.

### 1. Coarse-resolution thermal consistency

Aggregate the sharpened raster back onto the original LST grid, using matched footprints and valid-pixel masks. Compare with the observed coarse LST. Report the aggregation operator and coverage threshold. A radiance-based approximation can use the fourth root of the mean of absolute temperatures raised to the fourth power (Kelvin), under a constant-emissivity assumption; explicitly document that assumption. If arithmetic temperature averaging is used, state it separately. Coarse consistency is necessary but does not establish fine-scale accuracy, especially when coarse observations are used for residual correction.

### 2. Independent thermal reference

Use temporally matched, quality-controlled airborne thermal measurements or other available thermal satellite products. Landsat or ECOSTRESS may support assessment at their effective thermal resolution, not independent validation at 10 m. Compare at common effective spatial support, accounting for geolocation, emissivity, observation geometry and acquisition-time differences. Use independent fine-resolution airborne or ground observations where practical to assess local temperature variations.

### 3. Reduced-resolution experiments

Degrade a suitable reference thermal image to a coarser scale, aggregate the optical predictors consistently, fit the sharpening model and reconstruct at the original reference scale. Document the degradation operator and scale ratio. Evaluate multiple ratios where data permit; results at smaller ratios cannot establish performance at 100x. Use spatially separated evaluation regions and multiple dates/sites to reduce leakage and assess generalization.

### 4. Metrics and baselines

Compare DMS with nearest-neighbor and bilinear resampling of the same coarse LST. Use identical masks, reference support and temperature units for all methods.

| Metric | Interpretation |
| --- | --- |
| Bias (K) | Mean signed prediction error; near zero preferred |
| MAE (K) | Mean absolute error; lower preferred |
| RMSE (K) | Root mean square error; lower preferred |
| Pearson correlation | Spatial association; higher generally preferred |
| Valid coverage | Fraction of eligible reference pixels evaluated |

Report results separately by site, date and land-cover type, including bare soil, vegetation, water and mine surfaces where relevant. Inspect residual maps, coarse-grid boundary artifacts and temperature distributions. Publish sample counts and uncertainty intervals where feasible; avoid claiming improvement without a baseline comparison.

## Scientific limitations

- A 10 m output pixel spacing is not equivalent to demonstrated 10 m thermal resolving power.
- Temperature–reflectance relationships may vary with moisture, material properties, emissivity, topography, shadows and weather.
- Acquisition-time differences and cloud contamination may introduce systematic errors.
- The 100x nominal ratio amplifies the dependence on optical predictors and their upstream super-resolution quality.
- Thermal anomalies without an optical signature may not be reconstructed. Do not use the output as the sole evidence of a hazardous hotspot.
- Coarse-scale agreement cannot validate the predicted subpixel temperature distribution.

## Reproducibility and project status

Record the Git commit, dependency versions or container digest, input scene identifiers, AOI, dates, configuration, model settings, grid alignment, quality masks and processing logs. Archive eligible evaluation outputs and metrics with the experiment metadata. Automated tests for grid alignment, missing data and thermal consistency, as well as independent multi-site benchmarks, are recommended next steps.

The workflow remains under active development within TERRAVISION.

## Reference

Gao, F., Kustas, W. P., & Anderson, M. C. (2012). A Data Mining Approach for Sharpening Thermal Satellite Imagery over Land. *Remote Sensing*, 4(11), 3287–3319. https://doi.org/10.3390/rs4113287

When using this software, cite the methodology and the [TERRAVISION repository](https://github.com/mariadek/terravision-super-resolution), including the exact release or commit used, and acknowledge the input data providers.

## License

The source code is distributed under the repository's [MIT license](../LICENSE). Input imagery, third-party components and derived data may be subject to additional license conditions.
