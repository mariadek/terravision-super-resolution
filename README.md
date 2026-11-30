# TERRAVISION Super-Resolution Workflows

<p align="left">
  <img src="figures/TERRAVISION MAIN LOGO 2Colours_1 positive.png" alt="TERRAVISION Logo" height="70">
</p>

Spatial enhancement and data-fusion workflows for multispectral, hyperspectral and thermal Earth Observation (EO) data, developed within the **TERRAVISION Horizon Europe project**.

## Overview

TERRAVISION aims to improve the sustainability, efficiency and environmental performance of the mining industry through the integration of satellite, airborne and ground-based observations across the mining value chain.

This repository provides machine learning, deep learning and image-fusion methodologies for enhancing satellite imagery while aiming to preserve spectral fidelity and physical consistency. Applications include mineral exploration, environmental monitoring, risk assessment and post-closure monitoring.

## Available workflows

| Workflow | Input data | Target pixel spacing | Method |
| --- | --- | --- | --- |
| [Sentinel-2](sentinel2-sr-10m/) | MSI, 10/20/60 m | 10 m | DSen2 residual neural networks |
| [PRISMA](prisma-pansharpening/) | 30 m hyperspectral and 5 m PAN | 5 m | Hyperspectral pansharpening |
| [EnMAP](enmap-pansharpening/) | 30 m hyperspectral and 10 m Sentinel-2 | 10 m | Hyperspectral fusion using synthetic PAN |
| [Sentinel-3 LST](sentinel3lst-sharpening/) | Approximately 1 km LST and 10 m Sentinel-2 | 10 m | Data Mining Sharpener (DMS) |

## Getting started

```bash
git clone https://github.com/mariadek/terravision-super-resolution.git
cd terravision-super-resolution
```

Each workflow has its own dependencies, configuration and execution instructions:

- [Sentinel-2 installation and usage](sentinel2-sr-10m/README.md)
- [PRISMA installation and usage](prisma-pansharpening/README.md)
- [EnMAP installation, usage and validation](enmap-pansharpening/README.md)
- [Sentinel-3 LST installation and usage](sentinel3lst-sharpening/README.md)

Review the relevant configuration before execution. Access to satellite products may require provider accounts and acceptance of data access conditions. External storage and catalogue publication may require additional credentials; disable these options when not needed. Never commit credentials to the repository.

## Repository structure

```text
terravision-super-resolution/
├── sentinel2-sr-10m/          # Multispectral super-resolution
├── prisma-pansharpening/       # PRISMA hyperspectral fusion
├── enmap-pansharpening/        # EnMAP hyperspectral fusion
├── sentinel3lst-sharpening/    # Thermal sharpening
├── figures/                   # Repository illustrations
├── LICENSE
└── README.md
```

## Scientific validation

| Workflow | Current documented status |
| --- | --- |
| Sentinel-2 | Training artifacts available; independent benchmark results not documented |
| PRISMA | Evaluation methodology described; benchmark results not documented |
| EnMAP | Reduced-resolution validation implemented, including RMSE, SAM, ERGAS and Q2n |
| Sentinel-3 LST | Independent quantitative benchmark results not documented |

The EnMAP reduced-resolution experiment reconstructs imagery at 30 m from degraded 90 m hyperspectral inputs and compares it with observed 30 m imagery. This evaluates performance under simulated degradation and does not directly establish accuracy at the native 10 m output grid.

### Scientific limitations

Target pixel spacing must not be interpreted as independently demonstrated effective spatial resolution. Enhanced products are derived estimates, not direct observations at the finer grid. In particular, sharpened Sentinel-3 LST products do not constitute independent 10 m thermal measurements.

Assess spectral fidelity, spatial consistency, uncertainty and applicability to the intended use before interpreting enhanced products. Performance may vary across sites, acquisition conditions and input data quality.

## Reproducibility and data access

For each experiment, record the repository commit, software environment, configuration, input product identifiers, acquisition dates, model weights where applicable, preprocessing operations and evaluation settings. Retain the output metadata, coordinate reference system and quality masks.

Satellite imagery and third-party datasets remain subject to their respective provider terms. The repository software license does not automatically grant redistribution rights for these inputs or third-party model artifacts.

## Project status

**Under active development.** Workflows, models and evaluation procedures may evolve as the TERRAVISION project progresses. The presence of an implementation does not imply completion of scientific validation or operational readiness.

## Citation

When using this software, reference the TERRAVISION Super-Resolution Workflows repository, the exact commit or release used, and the relevant original scientific methods described in the workflow documentation.

Repository: https://github.com/mariadek/terravision-super-resolution

## License

The repository software is distributed under the [MIT License](LICENSE), subject to any separately identified third-party terms.

## Contributions and contact

Use [GitHub Issues](https://github.com/mariadek/terravision-super-resolution/issues) to report bugs, request clarification or propose improvements. Include the workflow, software environment, configuration (without credentials) and steps to reproduce the issue.

## Funding and acknowledgements

This software is developed within the TERRAVISION Horizon Europe project.

<!-- Before public release, insert the official EU emblem, contractual funding statement, verified grant agreement number and required disclaimer, in accordance with the project grant agreement. -->
