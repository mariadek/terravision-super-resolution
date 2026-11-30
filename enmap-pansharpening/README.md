# EnMAP Hyperspectral Pansharpening

Part of the [TERRAVISION Super-Resolution Workflows](../README.md), developed within the Horizon Europe TERRAVISION project.

This workflow combines EnMAP Level-2A hyperspectral observations at 30 m with Sentinel-2 Level-2A multispectral observations at 10 m to reconstruct a hyperspectral product on a 10 m pixel grid. It supports mineral exploration and environmental monitoring through spatial enhancement of VNIR/SWIR imagery. The output is a derived estimate, not an independent hyperspectral observation at 10 m.

## Methodology

The workflow uses Gram–Schmidt Adaptive (GSA) pansharpening, a component-substitution data fusion method. Unlike PRISMA, EnMAP does not provide a native high-resolution panchromatic band. A synthetic PAN derived from Sentinel-2 multispectral imagery provides spatial guidance.

The method aligns the two sensors geometrically, selects their common footprint, estimates a synthetic intensity from the hyperspectral cube using regression against degraded guidance, performs Gram–Schmidt decomposition, matches the gain and bias of the high-resolution guidance, and reconstructs the retained hyperspectral bands through inverse transformation on the finer grid. Reconstruction is chunked to manage memory. No neural-network training is required.

```mermaid
flowchart TD
    A[EnMAP L2A — 30 m] --> C[Preprocessing and co-registration]
    B[Sentinel-2 L2A — 10 m] --> C
    C --> D[Common footprint and synthetic PAN]
    D --> E[GSA decomposition and PAN adjustment]
    E --> F[Optional AOI crop]
    F --> G[Chunked inverse reconstruction]
    G --> H[10 m hyperspectral GeoTIFF / COG]
    H --> I[Optional S3 and STAC publication]
    D --> J[Optional reduced-resolution validation]
```

## Input data

| Source | Product | Native pixel spacing | Role |
| --- | --- | --- | --- |
| [EnMAP](https://www.enmap.org/) / DLR | Level-2A VNIR/SWIR | 30 m | Spectral information |
| [Copernicus Data Space Ecosystem](https://dataspace.copernicus.eu/) | Sentinel-2 Level-2A | 10 m guidance bands | Spatial information |

Use compatible acquisitions with sufficient overlap, limited cloud contamination and minimal temporal separation. Check registration, retained bands, radiometric scaling and valid-data masks before interpreting results. Data access and redistribution remain subject to provider terms.

## Installation

Run commands from this workflow directory.

```bash
git clone https://github.com/mariadek/terravision-super-resolution.git
cd terravision-super-resolution/enmap-pansharpening
conda env create -f environment.yml
conda activate pansharp
python -m pip install -r requirements.txt
```

The supplied [environment.yml](environment.yml) is a platform-specific environment export with build pins and a machine-specific prefix. It may require adaptation on other platforms. Docker is an alternative; exact cross-platform reproducibility has not been established.

## Authentication

Register with [CDSE](https://dataspace.copernicus.eu/) and the [DLR EOC GeoService](https://sso.eoc.dlr.de/geoservice/selfservice/public/newuser?locale=en), verify the accounts and accept the applicable data terms. Provide credentials through environment variables. Docker Compose reads a local `.env` file in this directory:

```dotenv
CDSE_USERNAME=
CDSE_PASSWORD=
DLR_USERNAME=
DLR_PASSWORD=
ICCS_USERNAME=
ICCS_PASSWORD=
AWS_ACCESS_KEY_ID=
AWS_SECRET_ACCESS_KEY=
```

ICCS and S3 credentials are relevant to configured publication services. Keep `.env` out of version control; never commit secrets. Standalone local validation does not require download or publication credentials.

## Usage

The input JSON contains an `aoi` GeoJSON Polygon or MultiPolygon and an optional `datetime` string (acquisition date or interval). See [La Zarza example](examples/La_Zarza_aoi.json). Bounding-box arrays are not accepted by the current entry point.

### Python

```bash
python src/main.py --user_input examples/La_Zarza_aoi.json --config configs/config.yaml
```

`--config` is optional and defaults to `configs/config.yaml`.

### Docker

With Docker and the Compose plugin installed and `.env` configured:

```bash
docker compose build enmap_pansharp
USER_INPUT=examples/La_Zarza_aoi.json CONFIG_FILE=configs/config.yaml docker compose run --rm enmap_pansharp
```

Pass `CONFIG_FILE` explicitly because Compose otherwise passes an empty configuration argument. The project directory is mounted at `/app`.

## Configuration

See [configs/config.yaml](configs/config.yaml).

| Parameter | Default | Description |
| --- | --- | --- |
| `input.enmap_data_root` | `data/enmap/ENMAP_HSI_L2A` | EnMAP data directory |
| `input.sen2_data_root` | `data/sentinel2/sentinel-2-l2a` | Sentinel-2 data directory |
| `search.min_overlap` | 70 | Minimum overlap (%) |
| `sentinel2_search.max_cloud_cover` | 20 | Maximum cloud cover (%) |
| `sentinel2_search.max_time_difference_hours` | 1 | Acquisition matching tolerance (hours) |
| `processing.crop_to_aoi` | true | Crop to requested AOI |
| `pansharpening.chunk_size` | 128 | Reconstruction chunk size |
| `pansharpening.padding_size` | 16 | Chunk padding |
| `output_directory` | `outputs` | Local output directory |
| `output_COG` | true | Cloud Optimized GeoTIFF output option |
| `cleanup_data_tmp` | false | Temporary data cleanup option |
| `storage.s3.enabled` | false | Optional S3 publication |
| `stac.enabled` | false | Optional STAC publication |
| `validation.enabled` | false | Optional reduced-resolution assessment |

Keep publication disabled for local processing unless authorized to use the destination services.

## Outputs

The primary output is a georeferenced hyperspectral GeoTIFF on the 10 m guidance grid, with optional COG conversion. The reconstruction uses int16 conversion and carries wavelength and full width at half maximum (FWHM) metadata. Verify band order, scaling, no-data values, clipping and metadata before downstream spectral analysis. S3 and STAC publication are optional.

## Scientific evaluation

### Implemented reduced-resolution assessment

The [validator](src/validate_enmap.py) and [metric implementation](src/enmap_validation_metrics.py) support a Wald-style reduced-resolution experiment with a 3:1 scale ratio. No PyTorch or TorchMetrics dependency is required. Full-resolution QNR, RQNR and spectral/spatial QNR distortion are not implemented in this validator; full mode is explicitly rejected.

```mermaid
flowchart TD
    A[Original EnMAP HS — 30 m] --> C[Degraded HS — 90 m]
    B[Raw synthetic PAN — 10 m] --> D[Degraded PAN — 30 m]
    C --> E[GSA reconstruction — 30 m]
    D --> E
    C --> F[Bilinear baseline — 30 m]
    A --> G[Compare with original 30 m observations]
    E --> G
    F --> G
```

Both inputs are degraded by a factor of three using a Gaussian filter (default sigma 1.5 source pixels, radius ceil(3 × sigma), reflective boundaries) followed by 3 × 3 block averaging. This is an assumed degradation operator, not a calibrated sensor modulation transfer function (MTF). Overlapping strip reads preserve filter support; no-data influence is masked.

The common footprint is trimmed on the right and bottom to complete 3 × 3 cells on the original HS grid. The production GSA and reconstruction functions, including int16 conversion, reconstruct 30 m HS from 90 m HS and 30 m PAN. A bilinear baseline uses the same degraded HS input. All retained bands participate in reconstruction; a metric-only subset can be selected.

### Run validation independently

```bash
python -m pip install -r requirements-validation.txt
python src/validate_enmap.py \
  --hs /path/retained_coregistered_EnMAP_30m.tif \
  --pan /path/raw_synthetic_PAN_10m.tif \
  --output-dir outputs/validation/site_scene
```

Use the original retained, co-registered HS cube and raw single-band synthetic PAN, not orthogonalized HS or gain/bias-adjusted PAN. Inputs must share a CRS, north-up grids, a 3:1 pixel-size ratio and alignment to complete fine-grid cells. The validator does not silently correct registration. No final 10 m product is needed.

The existing GSA requires fully valid degraded inputs. Invalid pixels cause an unavailable result with a recorded reason rather than reflectance filling or independent per-tile fits. Select a valid source rectangle where necessary.

### Run validation within the production pipeline

Set the following block in `configs/config.yaml`, install the validation dependencies and run the normal pipeline command:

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

The pipeline passes the retained/coregistered original cube and raw synthetic PAN before temporary-file cleanup. `border` excludes outer reference pixels; `metric_divisor` applies common radiometric scaling; `bands` accepts 1-based retained-band indices or null for all bands. Standalone equivalents are `--border`, `--metric-divisor`, `--degradation-sigma`, and `--bands`. `--modes reduced` is optional. Do not use legacy `full`, `qnr_tile_size` or `--prediction` settings.

### Implemented metrics

| Metric | Interpretation | Desired direction |
| --- | --- | --- |
| RMSE | Per-band RMSE and arithmetic mean of band RMSEs, in source units divided by metric_divisor | Lower |
| SAM | Mean spectral angle in degrees across valid nonzero spectra | Lower |
| ERGAS | Whole-footprint relative reconstruction error, enhancement ratio fixed at 3 | Lower |
| Q2n | Multiband quality index using sewar, averaged over complete valid 32 × 32 blocks | Higher (towards 1) |

RMSE, SAM and ERGAS statistics are pooled over valid reference pixels, not averaged over inference windows. Undefined scores are null; invalid or undefined Q2n blocks and incomplete edges are counted explicitly. Keep masks, scaling, band selection and degradation fixed for fair comparisons.

### Validation outputs

Each run creates a new directory (numbered suffix if the destination already exists), preserving previous results:

```text
outputs/validation/site_scene/
├── metrics.json
├── metrics.csv
└── reduced/
    ├── reference_30m.tif
    ├── input_90m.tif
    ├── guidance_30m.tif
    ├── PANSHARP_*.TIF
    └── bilinear_30m.tif
```

`metrics.json` records input paths, band selection, common window, degradation settings, valid support, scores and unavailable-result reasons. `metrics.csv` records model and baseline multiband metrics and per-band RMSE. Reconstruction and baseline files are generated when valid inputs permit assessment. Validation rasters are experimental intermediates, not production products.

### Recommended additional assessment

Benchmark multiple independent sites and acquisition pairs; report GSA versus bilinear results, valid support and scene-level variability. Examine VNIR/SWIR performance separately, spectral profiles and absorption-feature depth/position for representative minerals, and spatial artifacts at edges and chunk boundaries. PSNR, SSIM and correlation may be added in future; they are not currently reported by the validator. Test numerical stability and metric behavior for constant bands, near-zero means and missing data.

No numerical benchmark results are reported in this README. Reduced-resolution results quantify reconstruction at the observable 30 m reference scale, not independent accuracy of the 10 m product.

## Reproducibility and limitations

Record the Git commit, software versions, input scene identifiers and acquisition times, AOI, retained wavelengths, radiometric scaling, registration settings, configuration, degradation operator, masks and output metrics. Preserve the exact configuration and validation reports with each experiment.

Sentinel-2 guidance has different spectral response functions and acquisition geometry from EnMAP. Temporal differences, clouds, shadows, registration errors and weak PAN correlation with SWIR bands can introduce spectral or spatial artifacts. A 10 m pixel grid does not establish 10 m effective hyperspectral resolution. Assess spectral fidelity before using products for mineral identification or quantitative analysis. The current environment export and Docker base image do not guarantee identical builds across platforms.

## References and citation

- [EnMAP mission](https://www.enmap.org/).
- [Copernicus Data Space Ecosystem](https://dataspace.copernicus.eu/).
- Aiazzi et al. (2007), *Improving component substitution pansharpening through multivariate regression of MS + Pan data*, IEEE Transactions on Geoscience and Remote Sensing.
- Wald et al. (1997), *Fusion of satellite images of different spatial resolutions: Assessing the quality of resulting images*, Photogrammetric Engineering & Remote Sensing.

When using this software, cite the [TERRAVISION repository](https://github.com/mariadek/terravision-super-resolution) with the exact commit or release and acknowledge the original data providers and methods. Follow the project-level funding acknowledgement and applicable data citation requirements.

## License and contributions

Software is distributed under the repository's [MIT license](../LICENSE). Input data and third-party resources are subject to their own terms. Report reproducible issues through [GitHub Issues](https://github.com/mariadek/terravision-super-resolution/issues), including configuration and logs with credentials removed.
