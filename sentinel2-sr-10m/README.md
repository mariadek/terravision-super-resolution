# Sentinel-2 Multispectral Super-Resolution (10 m)

[← TERRAVISION Super-Resolution Workflows](../README.md)

## Overview

This workflow is developed within the TERRAVISION Horizon Europe project to support Earth Observation applications in the mining and raw-materials sector. It uses deep learning to reconstruct Sentinel-2 MSI surface-reflectance bands acquired at 20 m and 60 m on a common 10 m pixel grid, guided by higher-resolution spectral observations.

**Status:** Under active development. Independent benchmark results are not yet documented in this README.

## Methodology

The implementation is based on the DSen2 residual convolutional neural network architecture proposed by [Lanaras et al. (2018)](https://doi.org/10.1016/j.isprsjprs.2018.09.018), with dropout added to support optional Monte Carlo uncertainty estimation.

| Model | Input channels | Reconstructed channels | Scale factor |
| --- | ---: | ---: | ---: |
| DSen2Net_2x | 10 | 6 | 2× |
| DSen2Net_6x | 12 | 2 | 6× |

Both models use six residual blocks, 128 feature channels, 3 × 3 convolutions, residual scaling of 0.1 and dropout probability of 0.2. The lower-resolution bands are interpolated to the target grid before residual reconstruction. The native 10 m bands provide spatial guidance.

See [model implementation](src/DSen2_SR_Predict_pytorch.py) and [training artifacts](Training/).

## Input data and spectral bands

The workflow uses Sentinel-2 Level-2A (L2A) multispectral imagery from the [Copernicus Data Space Ecosystem (CDSE)](https://dataspace.copernicus.eu/).

| Native pixel spacing | Bands | Processing |
| --- | --- | --- |
| 10 m | B02, B03, B04, B08 | Native-resolution spatial guidance |
| 20 m | B05, B06, B07, B8A, B11, B12 | 2× super-resolution |
| 60 m | B01, B09 | 6× super-resolution |

B10 is not included in the L2A reflectance product. The intended enhanced product contains 12 spectral bands on a 10 m grid. Band identifiers above describe the spectral content, not a guaranteed raster band order; inspect output metadata before analysis.

## Processing workflow

```text
AOI and acquisition date range
             |
             v
Sentinel-2 L2A search and download (CDSE)
             |
             v
Preprocessing and grid preparation
             |
             v
DSen2 2x and 6x inference
             |
             v
10 m GeoTIFF / COG output
             |
             +--> Optional S3 storage
             +--> Optional STAC publication
```

## Repository structure

```text
sentinel2-sr-10m/
├── configs/             # Workflow configuration
├── examples/            # Example AOI and date inputs
├── src/                 # Processing and model implementation
├── Training/            # Training artifacts and model checkpoints
├── Dockerfile
├── docker-compose.yml
├── environment.yml
├── requirements.txt
└── README.md
```

## Installation

### Clone the repository

```bash
git clone https://github.com/mariadek/terravision-super-resolution.git
cd terravision-super-resolution/sentinel2-sr-10m
```

Run the following commands from this workflow directory.

### Option A — Conda and Python

```bash
conda env create -f environment.yml
conda activate sentinel2sr10m
python -m pip install -r requirements.txt
```

The supplied environment targets Python 3.11 and PyTorch 2.5.1 with CUDA 12.1. GPU acceleration requires compatible NVIDIA hardware and drivers. CPU-only installations may require an alternative PyTorch build. Ensure GDAL supports Sentinel-2 JPEG2000 inputs.

### Option B — Docker

Install Docker and Docker Compose. Create a local `.env` file before using Compose, which references this file explicitly. For authenticated CDSE access, supply the relevant credentials locally:

```dotenv
CDSE_USERNAME=
CDSE_PASSWORD=
```

Optional publication services may require additional ICCS or AWS credentials. Never commit credentials or tokens to GitHub.

```bash
docker compose build sentinel2sr10m
```

The current Compose file does not explicitly request GPU access; GPU-enabled container execution requires compatible NVIDIA container tooling and GPU configuration.

## Configuration

Review [`configs/config.yaml`](configs/config.yaml) before execution.

| Parameter | Default | Description |
| --- | --- | --- |
| `input.directory` | `/data/sentinel2l2a` | Input data directory |
| `search.max_cloud_cover` | `10` | Maximum scene cloud cover (%) |
| `prediction.uncertainty` | `False` | Enable MC dropout estimation |
| `prediction.iterations` | `1` | Number of prediction samples |
| `output.directory` | `outputs` | Output directory |
| `output.format` | `GeoTIFF` | Output raster format |
| `output_COG` | `True` | Enable Cloud Optimized GeoTIFF output |
| `cleanup_data_tmp` | `False` | Temporary data cleanup |
| `storage.s3.enabled` | `False` | Enable S3 storage |
| `stac.enabled` | `False` | Enable STAC publication |

For native execution, adjust the input directory to a writable local path. Docker Compose mounts `./data` at `/data` and the workflow directory at `/app`.

## Usage

The example [`examples/La_Zarza_aoi.json`](examples/La_Zarza_aoi.json) contains a GeoJSON geometry under `aoi` and an acquisition interval under `datetime` (ISO 8601 start/end dates). Coordinates use longitude, latitude order.

### Python

```bash
python src/main.py --user_input ./examples/La_Zarza_aoi.json
```

### Docker Compose

```bash
USER_INPUT=examples/La_Zarza_aoi.json docker compose run --rm sentinel2sr10m
```

Data availability, authentication and local storage capacity affect successful execution.

## Outputs

The primary output is a multispectral Sentinel-2 super-resolution product on a 10 m grid, with GeoTIFF/COG output controlled by configuration. Optional uncertainty estimation is intended to provide per-band predictive dispersion for reconstructed bands. S3 and STAC publication are disabled by default.

Check output CRS, grid alignment, band descriptions, reflectance scaling, nodata handling and valid-pixel masks before downstream use.

## Uncertainty estimation

Monte Carlo dropout estimates predictive variability by repeating inference with dropout active and calculating the sample mean and standard deviation. It does not represent all sources of observation or model error and should not be interpreted as a calibrated confidence interval without validation.

Keep uncertainty disabled for routine runs until the inference implementation is verified. In particular, the current helper uses sample standard deviation, which is undefined for a single prediction, and model evaluation-mode handling requires review. If testing uncertainty, use more than one sample (for example 30), record the sample count and random seed, and check outputs for non-finite values. This is a recommended experimental setting, not a validated default.

## Scientific evaluation

Training checkpoints and logs are available in `Training/`. They do not establish independent generalization performance. The following is a proposed validation protocol, not a report of completed experiments.

1. Select geographically independent held-out Sentinel-2 scenes, including representative mining sites and contrasting land-cover conditions.
2. Apply a documented low-pass filter and downsampling operator to construct reduced-resolution inputs while preserving the original scale ratios. For 2× evaluation, degrade 10 m guidance to 20 m and 20 m targets to 40 m; reconstruct at 20 m. For 6× evaluation, degrade 10 m guidance to 60 m, 20 m inputs to 120 m and 60 m targets to 360 m; reconstruct at 60 m.
3. Compare reconstructions with the original observed target bands at their native resolution and with a bilinear interpolation baseline.
4. Exclude invalid, cloudy and cloud-shadow pixels using consistent masks. Report metrics per band and per scene, together with aggregate statistics.
5. Assess native-scale consistency by degrading the enhanced product back to its original resolution and comparing it with the original observations.

| Recommended metric | Purpose | Preferred direction |
| --- | --- | --- |
| RMSE / MAE | Radiometric reconstruction error | Lower |
| PSNR | Reconstruction fidelity with documented data range | Higher |
| SSIM | Structural similarity | Higher |
| SAM | Spectral angle error for matched band sets | Lower |
| ERGAS | Relative multispectral reconstruction error, using the appropriate scale ratio | Lower |

Report uncertainty calibration separately if uncertainty estimation is enabled. Record the degradation operator, metric conventions, valid-pixel counts and scene selection. No numerical benchmark results are claimed here.

## Scientific limitations

- A 10 m output pixel spacing does not prove an effective 10 m spatial resolution for reconstructed bands.
- Reconstructed values are model estimates, not independent observations at the finer grid.
- Spectral distortion and artificial spatial detail may occur, particularly in heterogeneous mining landscapes or under conditions not represented in training.
- Reduced-resolution validation is an indirect assessment; it cannot establish native-scale accuracy on its own.
- Scene-level cloud-cover filtering does not replace pixel-level quality masking.

## Reproducibility

For each experiment, record the repository commit, checkpoint filename and checksum, Sentinel-2 product identifiers and acquisition dates, AOI, configuration, dependency versions, hardware, random seeds and evaluation protocol. Preserve the original inputs and output metadata subject to data access conditions.

The Dockerfile and environment file provide environment specifications, but dependencies are not fully locked and the base image uses a mutable tag. Exact reproducibility across machines has not been established.

## Reference and citation

Lanaras, C., Bioucas-Dias, J., Galliani, S., Baltsavias, E., & Schindler, K. (2018). Super-resolution of Sentinel-2 images: Learning a globally applicable deep neural network. *ISPRS Journal of Photogrammetry and Remote Sensing*, 146, 305–319. https://doi.org/10.1016/j.isprsjprs.2018.09.018

When using this workflow, cite the original method and the [TERRAVISION software repository](https://github.com/mariadek/terravision-super-resolution), including the exact commit or release used. A software DOI should be added when an archived release becomes available.

## License and project acknowledgement

The workflow is part of the TERRAVISION Horizon Europe project and is distributed under the repository's [MIT license](../LICENSE). Satellite data and third-party assets may be subject to separate access and reuse conditions. Consult the [project repository](../README.md) for project-level funding and acknowledgement information.

Report reproducible issues through the [GitHub issue tracker](https://github.com/mariadek/terravision-super-resolution/issues), including relevant configuration and logs with credentials removed.
