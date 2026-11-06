# EnMAP Hyperspectral Pansharpening

This directory contains the **EnMAP hyperspectral pansharpening workflow** developed within the **TERRAVISION Horizon Europe project**. The workflow enhances the spatial resolution of EnMAP hyperspectral imagery from **30 m to 10 m** by exploiting high-spatial-resolution **Sentinel-2 multispectral imagery**.

## Methodology

The workflow combines the spectral information contained in the **EnMAP hyperspectral data** with the higher-resolution spatial information provided by **Sentinel-2 10 m multispectral bands** using the **Gram-Schmidt Pan Sharpening** method.

```text

                    ENMAP
                      │
                      ▼
                Find/download
                      │
                      │
SENTINEL-2 ───► Find/download
                      │
                      ▼
                Preprocessing
                      │
          ┌───────────┴──────────┐
          │                      │
        EnMAP                   S2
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

## Data

The workflow uses:

* **EnMAP Level-2A (L2A) hyperspectral VNIR/SWIR** products at 30 m spatial resolution, retrieved from the DLR STAC catalogue.
* **Sentinel-2  Level-2A (L2A)** multispectral imagery at 10 m spatial resolution, retrieved from the Copernicus Data Space Ecosystem (CDSE) STAC catalogue and used to provide the high-resolution spatial information for pansharpening.

## Installation

Clone via:
```bash
      git clone <repo>
```

1. Create a Python environment (conda):
```bash
      conda env create -f environment.yml
      conda activate pansharpen
```

2. Install dependencies with pip
```bash
      pip install -r requirements.txt
```

## Authentication

The workflow downloads data from the Copernicus Data Space Ecosystem (CDSE) and the DLR EOC GeoService. Both services require authentication.

Credentials should be provided through environment variables and should not be stored directly in the source code or committed to Git.

1. Copernicus Data Space Ecosystem (CDSE)

Create a free CDSE account:

   1. Go to the [Copernicus Data Space Ecosystem](https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/auth?client_id=account-console&redirect_uri=https%3A%2F%2Fidentity.dataspace.copernicus.eu%2Fauth%2Frealms%2FCDSE%2Faccount%2F%23%2Fpersonal-info&state=cea959f4-c939-4f39-bce0-a8757d65d783&response_mode=query&response_type=code&scope=openid&nonce=dc375623-e3cc-4a9a-9f98-40062ef5a9a7&code_challenge=Mm9RCZVAMuUcSbIxg74tyrOXFhJoQ9VC6VEN7EEtP_I&code_challenge_method=S256).
   2. Click Register and create an account.
   3. Verify your email address using the verification email sent by CDSE.
   4. Use the email/username and password associated with your account as your CDSE credentials.

For additional information, see the official CDSE registration documentation.

2. DLR EOC GeoService

Access to the required DLR products also requires a registered account.

   1. Open the appropriate [DLR EOC GeoService registration page](https://sso.eoc.dlr.de/geoservice/selfservice/public/newuser?locale=en).
   2. Complete the registration form using a valid email address.
   3. Follow the verification link/instructions sent by email.
   4. Accept the applicable data protection and license conditions.
   5. Use the resulting username and password as your DLR credentials.

See the DLR EOC GeoService Data Guide for additional information.

3. Configure environment variables

Before running the workflow, define the credentials as environment variables.

Using a .env file

If the project supports loading a .env file, create a file named .env in the project root:

CDSE_USERNAME=your_cdse_username
CDSE_PASSWORD=your_cdse_password
DLR_USERNAME=your_dlr_username
DLR_PASSWORD=your_dlr_password
ICCS_USERNAME=your_iccs_username
ICCS_PASSWORD=your_iccs_password

Make sure .env is included in .gitignore:

.env

Important: Never commit usernames, passwords, access tokens, or other credentials to the repository.

A .env.example file can be committed to show which variables are required without exposing credentials:

CDSE_USERNAME=
CDSE_PASSWORD=
DLR_USERNAME=
DLR_PASSWORD=
ICCS_USERNAME=
ICCS_PASSWORD=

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
      USER_INPUT=examples/La_Zarza_aoi.json CONFIG=configs/config.yaml docker compose run --rm enmap_pansharp
```
## Outputs

The primary output is a spatially enhanced **EnMAP hyperspectral product** with a target spatial resolution of **10 m**.

## Evaluation

The quality of the pansharpened EnMAP products can be evaluated using complementary **spectral and spatial quality metrics** to assess both the preservation of hyperspectral information and the improvement in spatial detail.

Example evaluation metrics include:

* **Spectral Angle Mapper (SAM):** measures the spectral similarity between reference and reconstructed hyperspectral pixels. Lower values indicate better spectral preservation.
* **ERGAS (Erreur Relative Globale Adimensionnelle de Synthèse):** measures the overall relative reconstruction error across spectral bands. Lower values indicate better reconstruction quality.
* **Peak Signal-to-Noise Ratio (PSNR):** quantifies reconstruction quality based on the difference between reference and reconstructed imagery. Higher values indicate better performance.
* **Structural Similarity Index (SSIM):** evaluates the preservation of spatial structure, contrast, and local image characteristics. Higher values indicate greater structural similarity.
* **Correlation Coefficient (CC):** measures the correlation between reference and reconstructed spectral bands. Values closer to 1 indicate stronger agreement.
* **Root Mean Square Error (RMSE):** measures the magnitude of reconstruction errors between reference and predicted data. Lower values indicate better agreement.

Where high-resolution reference hyperspectral data are not available, evaluation can also be performed using **reduced-resolution experiments**, in which the original EnMAP data are spatially degraded and subsequently reconstructed to enable comparison against a known reference.

## License

This workflow is distributed under the same open-source license as the main TERRAVISION Super-Resolution repository. See the [`LICENSE`](../LICENSE) file for details.

## Reduced-resolution validation only

This validation update performs **only reduced-resolution assessment**, with
RMSE, SAM, ERGAS and Q2n. It has no PyTorch or TorchMetrics dependency and does
not run full-resolution QNR, spectral/spatial QNR distortion or RQNR.

Install the add-on in the existing EnMAP environment:

```bash
pip install -r requirements-validation.txt
```

### Run independently on local data

```bash
python src/validate_enmap.py \
  --hs /path/retained_coregistered_EnMAP_30m.tif \
  --pan /path/raw_synthetic_PAN_10m.tif \
  --output-dir outputs/validation/site_scene
```

No final 10m pansharpened image is needed. Use the original retained EnMAP
bands and raw Sentinel-2-derived synthetic PAN after geometric alignment,
not the orthogonalized HS or gain/bias-adjusted PAN. Inputs must share a CRS,
a north-up 3x grid ratio and alignment to complete 10m cells. Registration is
not silently inferred or corrected by validation.

### Run automatically with the existing pipeline

Replace any previous validation block with:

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

Then run the existing `src/main.py` command. The pipeline passes the original
retained/coregistered 30m cube and raw 10m synthetic PAN to validation before
removing temporary files. The validator does not assess the normal 10m output.
The standalone command works without download/STAC/S3 credentials. Remove old
`full`, `qnr_tile_size` and `--prediction` settings from validation commands;
`--modes reduced` is optional. Full mode is explicitly rejected.

### Experimental setup and outputs

The common footprint is selected on the original 30m grid and trimmed on its
right/bottom edges to complete 3x3 cells. The HS and PAN are each degraded by
3, producing **90m HS and 30m PAN inputs**. Degradation uses a Gaussian with
sigma=1.5 source pixels (configurable), radius=ceil(3*sigma), reflective boundary
padding and 3x3 block averaging. This is an assumed Wald-style operator, not a
calibrated EnMAP MTF. Overlapping strip reads preserve filter support between
strips; no-data influence is masked.

The existing repository GSA and reconstruction functions generate a **30m HS
reconstruction** from the degraded inputs, including the production method's
int16 conversion. It is compared with the original observed 30m cube. A
bilinear interpolation baseline upsamples the same 90m HS to the reference
30m grid. All retained bands participate in GSA; `bands` optionally restricts
only the metric calculation, with 1-based retained-band indices. The default
uses every retained band.

The existing GSA method requires completely valid degraded input arrays. If
there are invalid pixels, validation records an unavailable result and its
reason; it does not fill missing reflectance or substitute independent
per-tile GSA fits. Select a valid source rectangle for such scenes.

Metrics are calculated as follows:

* **RMSE:** per-band reconstruction error and arithmetic mean of band RMSEs,
  in source units divided by the common `metric_divisor`.
* **SAM:** mean spectral angle in degrees across valid, nonzero pixel spectra.
* **ERGAS:** whole-footprint per-band MSE normalized by squared reference means,
  with the enhancement ratio fixed at 3.
* **Q2n:** sewar's multiband index averaged over complete valid 32x32 blocks.
  Invalid/undefined blocks and incomplete edges are counted explicitly.

Error/SAM/ERGAS statistics are pooled across all valid reference pixels rather
than averaged from inference windows. Undefined scores are null. `border`
excludes outer pixels on the 30m reference grid. Keep evaluation bands,
degradation, masks and radiometric scaling fixed between experiments. Results
measure reconstruction at the observable **30m reference scale**, not independent
accuracy of a native 10m product.

Each run preserves earlier results by allocating a new numbered folder:

* `metrics.json`: metrics, input paths, band selection, scale, source window,
  degradation parameters, valid support and any unavailable-result reason.
* `metrics.csv`: model/bilinear multiband scores and per-band RMSE.
* `reduced/reference_30m.tif`: original observations used as the reference.
* `reduced/input_90m.tif` and `reduced/guidance_30m.tif`: degraded inputs.
* `reduced/PANSHARP_*.TIF`: reconstructed 30m hyperspectral cube.
* `reduced/bilinear_30m.tif`: baseline reconstruction.

Progress bars cover degradation, metric calculation and the repository's
chunked reconstruction. Validation GeoTIFFs are experimental intermediates,
not additional production products.
