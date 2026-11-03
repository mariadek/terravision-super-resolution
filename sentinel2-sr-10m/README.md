# Sentinel-2 Super Resolution 10m

This directory contains the **Sentinel-2 Super Resolution (10m) workflow** developed within the **TERRAVISION Horizon Europe project**. The workflow enhances the spatial resolution of Sentinel-2 20 and 60m bands by exploiting Sentinel-2 10 m bands.

## Methodology

This thermal sharpening workflow is based on the Data Mining Sharpener (DMS) approach proposed by [Gao et al., 2006](https://doi.org/10.3390/rs4113287). This method utilises SR Sentinel-2 L2A multispectral data as independent features, which are aggregated to match the native 1 km spatial resolution of Sentinel-3 LST data.

```text

                  SENTINEL-2-L2A
                         │
                         ▼
                   Find/download
                         │                         │
                         ▼
                   Preprocessing
                         │
                         ▼
                   Super Resolution
                         |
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

## Data

The workflow uses:

* **Sentinel-2  Level-2A (L2A)** multispectral imagery retrieved from the CDSE.

## Installation

Clone via:
```bash
      git clone <repo>
```

1. Create a Python environment (conda):
```bash
      conda env create -f environment.yml
      conda activate sentinel2sr10m
```

2. Install dependencies with pip
```bash
      pip install -r requirements.txt
```

## Usage

### Python 
```bash
      python src/main.py --user_input ./examples/La_Zarza_aoi.json
```
### Docker
```bash
      USER_INPUT=examples/La_Zarza_aoi.json docker compose run --rm sentinel2sr10m
```
## Outputs

The primary output is a spatially enhanced **Sentinel-2 SR product** with a target spatial resolution of **10 m**.

## Evaluation


## License

This workflow is distributed under the same open-source license as the main TERRAVISION Super-Resolution repository. See the [`LICENSE`](../LICENSE) file for details.
