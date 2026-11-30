from pathlib import Path

import h5py
import numpy as np
import rasterio
from tqdm import tqdm
from rasterio.transform import from_origin
import logging

from pyproj import Transformer
from shapely.geometry import Polygon

logger = logging.getLogger(__name__)

from scipy.ndimage import gaussian_filter1d


def correct_cross_track_illumination(
    cube,
    band_origin,
    sample_mask=None,
    sample_fraction=0.20,
    min_samples_per_column=30,
    smoothing_sigma=8.0,
    max_gain=1.25,
    random_state=42,
):
    """
    Sample-based cross-track illumination correction for PRISMA.

    Parameters
    ----------
    cube : ndarray
        Reflectance cube (rows, columns, bands).
        Columns are assumed to be the cross-track direction.

    band_origin : array-like
        "VNIR" or "SWIR" for each spectral band.

    sample_mask : ndarray, optional
        Boolean array (rows, columns) identifying suitable
        reference pixels. True means eligible for sampling.

    sample_fraction : float
        Fraction of eligible pixels sampled per column.

    min_samples_per_column : int
        Minimum valid samples required for each column.

    smoothing_sigma : float
        Gaussian smoothing along cross-track columns.

    max_gain : float
        Maximum multiplicative correction. Gains are limited
        to [1/max_gain, max_gain].

    random_state : int
        Random seed for reproducible sampling.

    Returns
    -------
    corrected : ndarray
        Corrected reflectance cube.

    gains : ndarray
        Multiplicative gains (columns, bands).
    """

    cube = np.asarray(cube, dtype=np.float32)
    band_origin = np.asarray(band_origin)

    if cube.ndim != 3:
        raise ValueError("Expected (rows, columns, bands)")

    rows, columns, bands = cube.shape

    if band_origin.shape != (bands,):
        raise ValueError("band_origin length must match bands")

    if not 0 < sample_fraction <= 1:
        raise ValueError("sample_fraction must be in (0, 1]")

    if max_gain < 1:
        raise ValueError("max_gain must be >= 1")

    if sample_mask is None:
        sample_mask = np.ones((rows, columns), dtype=bool)
    else:
        sample_mask = np.asarray(sample_mask, dtype=bool)

        if sample_mask.shape != (rows, columns):
            raise ValueError("Invalid sample_mask shape")

    rng = np.random.default_rng(random_state)

    corrected = cube.copy()

    gains = np.ones(
        (columns, bands),
        dtype=np.float64,
    )

    for sensor in ("VNIR", "SWIR"):

        indices = np.flatnonzero(band_origin == sensor)

        if indices.size == 0:
            continue

        sensor_cube = cube[:, :, indices]

        n_bands = len(indices)

        column_medians = np.full(
            (columns, n_bands),
            np.nan,
            dtype=np.float64,
        )

        # ---------------------------------------------
        # Sample reference pixels for each column
        # ---------------------------------------------

        for col in range(columns):

            valid_rows = np.flatnonzero(
                sample_mask[:, col]
                & np.isfinite(sensor_cube[:, col, :]).all(axis=1)
                & (sensor_cube[:, col, :] > 0).all(axis=1)
            )

            if len(valid_rows) < min_samples_per_column:
                continue

            n_samples = min(
                len(valid_rows),
                max(
                    min_samples_per_column,
                    int(len(valid_rows) * sample_fraction),
                ),
            )

            selected = rng.choice(
                valid_rows,
                size=n_samples,
                replace=False,
            )

            column_medians[col] = np.median(
                sensor_cube[selected, col, :],
                axis=0,
            )

        # ---------------------------------------------
        # Estimate reference spectrum
        # ---------------------------------------------

        valid_columns = np.isfinite(
            column_medians
        ).all(axis=1)

        if valid_columns.sum() < 2:
            raise ValueError(
                f"Insufficient reference columns for {sensor}"
            )

        reference_spectrum = np.median(
            column_medians[valid_columns],
            axis=0,
        )

        # ---------------------------------------------
        # Calculate and smooth correction factors
        # ---------------------------------------------

        for j, band_idx in enumerate(indices):

            profile = column_medians[:, j]

            valid = (
                np.isfinite(profile)
                & (profile > 0)
            )

            if valid.sum() < 2:
                continue

            x = np.arange(columns)

            # Fill missing column statistics
            interpolated = np.interp(
                x,
                x[valid],
                profile[valid],
            )

            # Smooth spatial profile, not spectral values
            smoothed = gaussian_filter1d(
                interpolated,
                sigma=smoothing_sigma,
                mode="nearest",
            )

            gain = reference_spectrum[j] / np.maximum(
                smoothed,
                1e-8,
            )

            gain = np.clip(
                gain,
                1.0 / max_gain,
                max_gain,
            )

            gains[:, band_idx] = gain

        # ---------------------------------------------
        # Apply gains to this sensor's bands
        # ---------------------------------------------

        corrected[:, :, indices] = (
            sensor_cube
            * gains[:, indices][None, :, :]
        )

    return corrected, gains

def filter_bands_by_snr(cube, noise_type="additive", min_snr_db=10):
    """
    Estimate noise and remove hyperspectral bands with low SNR.

    Parameters
    ----------
    cube : ndarray
        Shape (rows, bands, columns).
        Pixels containing NaN or infinity are excluded.
    noise_type : {"additive", "poisson"}
        Noise model.
    min_snr_db : float
        Minimum acceptable SNR in decibels.

    Returns
    -------
    dict
        cube:
            Filtered cube, shape (rows, retained_bands, columns).
        snr_db:
            Estimated SNR for every input band.
        keep_bands:
            Boolean mask of retained bands.
    """

    def est_additive_noise(r):
        small = 1e-6
        n_bands, n_pixels = r.shape

        w = np.zeros_like(r, dtype=np.float64)

        RR = r @ r.T
        RRi = np.linalg.pinv(
            RR + small * np.eye(n_bands)
        )

        for i in range(n_bands):
            if abs(RRi[i, i]) <= np.finfo(float).tiny:
                raise ValueError("Degenerate noise regression")
            XX = (
                RRi
                - np.outer(RRi[:, i], RRi[i, :])
                / RRi[i, i]
            )

            RRa = RR[:, i].copy()
            RRa[i] = 0

            beta = XX @ RRa
            beta[i] = 0

            w[i, :] = r[i, :] - beta @ r

        Rw = np.diag(np.mean(w**2, axis=1))

        return w, Rw

    cube = np.asarray(cube)

    if cube.ndim != 3:
        raise ValueError(
            "cube must have shape (rows, bands, columns)"
        )

    if noise_type not in ("additive", "poisson"):
        raise ValueError(
            "noise_type must be 'additive' or 'poisson'"
        )

    bands = cube.shape[1]

    if bands < 2:
        raise ValueError(
            "At least two bands are required"
        )

    # Shape: (pixels, bands)
    pixels = np.moveaxis(
        cube, 1, -1
    ).reshape(-1, bands)

    valid = np.isfinite(pixels).all(axis=1)

    if valid.sum() < 2:
        raise ValueError(
            "Not enough valid pixels to estimate noise"
        )

    # Shape: (bands, valid pixels)
    y = pixels[valid].astype(np.float64).T

    if noise_type == "poisson":

        if np.any(y < 0):
            raise ValueError(
                "Poisson noise estimation requires "
                "nonnegative data"
            )

        sqy = np.sqrt(y)

        u, _ = est_additive_noise(sqy)

        w = 2 * np.abs(sqy - u) * u

        Rw = (w @ w.T) / y.shape[1]

    else:
        w, Rw = est_additive_noise(y)

    observed_var = np.var(
        y, axis=1, ddof=1
    )

    noise_var = np.var(
        w, axis=1, ddof=1
    )

    signal_var = np.maximum(
        observed_var - noise_var,
        0
    )

    snr_db = np.full(
        bands,
        np.nan
    )

    positive_noise = noise_var > 0

    with np.errstate(
        divide="ignore",
        invalid="ignore"
    ):
        snr_db[positive_noise] = (
            10
            * np.log10(
                signal_var[positive_noise]
                / noise_var[positive_noise]
            )
        )

    snr_db[
        (noise_var == 0)
        & (signal_var > 0)
    ] = np.inf

    keep = (
        ~np.isnan(snr_db)
        & (snr_db >= min_snr_db)
    )

    return {
        "cube": cube[:, keep, :],
        "snr_db": snr_db,
        "keep_bands": keep,
    }


def generate_PAN(file: str | Path, tmp_dir: str | Path) -> Path:
    """
    Generate a georeferenced PRISMA Panchromatic GeoTIFF
    inside a temporary processing directory.

    Args:
        file: Path to the PRISMA .he5 file.
        tmp_dir: Temporary output directory.

    Returns:
        Path to the generated PAN GeoTIFF.
    """

    file = Path(file)
    tmp_dir = Path(tmp_dir)

    if not file.is_file():
        raise FileNotFoundError(
            f"PRISMA file not found: {file}"
        )

    # Create temporary directory if necessary
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # Automatically generate output filename
    output_path = tmp_dir / f"{file.stem}_PAN.tif"

    if output_path.exists():
        logger.info(
            "Panchromatic image already exists. Skipping panchromatic image creation: %s",
            output_path,
        )
        return output_path

    cube_path = (
        "HDFEOS/SWATHS/PRS_L2D_PCO/"
        "Data Fields/Cube"
    )

    with h5py.File(file, "r") as h5f:

        if cube_path not in h5f:
            raise KeyError(
                f"Panchromatic dataset not found: {cube_path}"
            )

        # Read DN values
        pan_dn = h5f[cube_path][...]

        # Scale to reflectance
        scale_min = float(h5f.attrs["L2ScalePanMin"])
        scale_max = float(h5f.attrs["L2ScalePanMax"])

        pan_reflectance = (
            scale_min
            + pan_dn.astype(np.float32)
            * (scale_max - scale_min)
            / 65535.0
        )

        # Georeferencing
        epsg = int(h5f.attrs["Epsg_Code"])

        xmin = min(
            h5f.attrs["Product_ULcorner_easting"],
            h5f.attrs["Product_LLcorner_easting"],
        )

        ymax = max(
            h5f.attrs["Product_ULcorner_northing"],
            h5f.attrs["Product_URcorner_northing"],
        )

    # PRISMA PAN resolution
    resolution = 5.0

    transform = from_origin(
        float(xmin),
        float(ymax),
        resolution,
        resolution,
    )

    height, width = pan_reflectance.shape

    # Write temporary PAN GeoTIFF
    with rasterio.open(
        output_path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=1,
        dtype="float32",
        crs=f"EPSG:{epsg}",
        transform=transform,
        nodata=0,
        compress="deflate",
        tiled=True,
    ) as dst:

        dst.write(pan_reflectance, 1)
        dst.set_band_description(1, "Panchromatic")

    logger.info(
        "Temporary Panchromatic image created: %s",
        output_path,
    )

    return output_path

def generate_HS(
    file: str | Path,
    tmp_dir: str | Path,
) -> tuple[Path, np.ndarray, np.ndarray, list[float]]:
    """
    Generate a georeferenced and filtered PRISMA hyperspectral GeoTIFF.

    Processing:
        1. Read VNIR and SWIR cubes.
        2. Convert DN to reflectance.
        3. Sort bands by wavelength.
        4. Remove invalid wavelengths and flagged bands.
        5. Remove atmospheric absorption bands:
               1317-1533 nm
               1784-2035 nm
        6. Remove bands with >=10% defective pixels.
        7. Estimate band SNR using additive noise.
        8. Remove bands with SNR < 10 dB.
        9. Write filtered hyperspectral GeoTIFF.

    Parameters
    ----------
    file : str or Path
        Path to the PRISMA .he5 file.
    tmp_dir : str or Path
        Temporary processing directory.

    Returns
    -------
    tuple
        output_path:
            Generated hyperspectral GeoTIFF.
        wavelengths_filtered:
            Retained wavelengths in nanometers.
        fwhm_filtered:
            Retained FWHM values.
        metadata:
            [
                cloud_percentage,
                sea_pixels_percentage,
                sun_azimuth_angle,
            ]
    """

    file = Path(file)
    tmp_dir = Path(tmp_dir)

    # ---------------------------------------------------------
    # Validate paths
    # ---------------------------------------------------------

    if not file.is_file():
        raise FileNotFoundError(
            f"PRISMA file not found: {file}"
        )

    tmp_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = tmp_dir / f"{file.stem}_HS_v2.tif"

    if output_path.exists():

        logger.info(
            "Hyperspectral image already exists. "
            "Skipping hyperspectral image creation: %s",
            output_path,
        )

        with rasterio.open(output_path) as src:

            tags = src.tags()

            wavelengths_filtered = np.array(
                [
                    float(value)
                    for value in tags["wavelength"]
                    .strip("{}")
                    .split(",")
                ],
                dtype=float,
            )

            fwhm_filtered = np.array(
                [
                    float(value)
                    for value in tags["fwhm"]
                    .strip("{}")
                    .split(",")
                ],
                dtype=float,
            )

        with h5py.File(file, "r") as h5f:

            cloud_percentage = float(
                h5f.attrs["Cloudy_pixels_percentage"]
            )

            sea_pixels_percentage = float(
                h5f.attrs["Sea_pixels_percentage"]
            )

            sun_azimuth_angle = float(
                h5f.attrs["Sun_azimuth_angle"]
            )

        metadata = [
            cloud_percentage,
            sea_pixels_percentage,
            sun_azimuth_angle,
        ]

        return (
            output_path,
            wavelengths_filtered,
            fwhm_filtered,
            metadata,
        )

    # ---------------------------------------------------------
    # HDF5 dataset paths
    # ---------------------------------------------------------

    base_path = "HDFEOS/SWATHS/PRS_L2D_HCO/Data Fields"

    vnir_cube_path = f"{base_path}/VNIR_Cube"
    swir_cube_path = f"{base_path}/SWIR_Cube"

    vnir_error_path = (
        f"{base_path}/VNIR_PIXEL_L2_ERR_MATRIX"
    )

    swir_error_path = (
        f"{base_path}/SWIR_PIXEL_L2_ERR_MATRIX"
    )

    # ---------------------------------------------------------
    # Read PRISMA data
    # ---------------------------------------------------------

    with h5py.File(file, "r") as h5f:

        required_datasets = [
            vnir_cube_path,
            swir_cube_path,
            vnir_error_path,
            swir_error_path,
        ]

        for dataset in required_datasets:

            if dataset not in h5f:
                raise KeyError(
                    f"Required PRISMA dataset not found: {dataset}"
                )

        # -----------------------------------------------------
        # Georeferencing
        # -----------------------------------------------------

        epsg = int(
            h5f.attrs["Epsg_Code"]
        )

        xmin = min(
            h5f.attrs["Product_ULcorner_easting"],
            h5f.attrs["Product_LLcorner_easting"],
        )

        ymax = max(
            h5f.attrs["Product_ULcorner_northing"],
            h5f.attrs["Product_URcorner_northing"],
        )

        # -----------------------------------------------------
        # Product metadata
        # -----------------------------------------------------

        cloud_percentage = float(
            h5f.attrs["Cloudy_pixels_percentage"]
        )

        sea_pixels_percentage = float(
            h5f.attrs["Sea_pixels_percentage"]
        )

        sun_azimuth_angle = float(
            h5f.attrs["Sun_azimuth_angle"]
        )

        # -----------------------------------------------------
        # Spectral metadata
        # -----------------------------------------------------

        wavelengths = np.concatenate(
            [
                h5f.attrs["List_Cw_Vnir"][::-1],
                h5f.attrs["List_Cw_Swir"][::-1],
            ]
        ).astype(float)

        fwhm = np.concatenate(
            [
                h5f.attrs["List_Fwhm_Vnir"][::-1],
                h5f.attrs["List_Fwhm_Swir"][::-1],
            ]
        ).astype(float)

        flags = np.concatenate(
            [
                h5f.attrs["CNM_VNIR_SELECT"][::-1],
                h5f.attrs["CNM_SWIR_SELECT"][::-1],
            ]
        ).astype(float)

        band_origin = np.concatenate(
            [
                np.full(len(h5f.attrs["List_Cw_Vnir"]), "VNIR"),
                np.full(len(h5f.attrs["List_Cw_Swir"]), "SWIR"),
            ]
        )

        sorted_idx = np.argsort(wavelengths)

        wavelengths = wavelengths[sorted_idx]
        fwhm = fwhm[sorted_idx]
        flags = flags[sorted_idx]
        band_origin = band_origin[sorted_idx]

        # -----------------------------------------------------
        # Read VNIR and SWIR cubes
        # -----------------------------------------------------

        vnir_dn = h5f[vnir_cube_path][...]
        swir_dn = h5f[swir_cube_path][...]

        # Shape: rows x columns x bands

        vnir_dn = np.swapaxes(
            vnir_dn,
            1,
            2,
        )[:, :, ::-1]

        swir_dn = np.swapaxes(
            swir_dn,
            1,
            2,
        )[:, :, ::-1]

        # -----------------------------------------------------
        # Convert DN to reflectance
        # -----------------------------------------------------

        vnir_min = float(
            h5f.attrs["L2ScaleVnirMin"]
        )

        vnir_max = float(
            h5f.attrs["L2ScaleVnirMax"]
        )

        swir_min = float(
            h5f.attrs["L2ScaleSwirMin"]
        )

        swir_max = float(
            h5f.attrs["L2ScaleSwirMax"]
        )

        vnir_reflectance = (
            vnir_min
            + vnir_dn.astype(np.float32)
            * (vnir_max - vnir_min)
            / 65535.0
        )

        swir_reflectance = (
            swir_min
            + swir_dn.astype(np.float32)
            * (swir_max - swir_min)
            / 65535.0
        )

        cube = np.concatenate(
            [
                vnir_reflectance,
                swir_reflectance,
            ],
            axis=2,
        )

        cube = cube[:, :, sorted_idx]

        # -----------------------------------------------------
        # Invalid wavelengths and flags
        # -----------------------------------------------------

        zero_wavelength_indices = np.flatnonzero(
            wavelengths == 0.0
        )

        zero_flagged_indices = np.flatnonzero(
            flags == 0
        )

        # -----------------------------------------------------
        # Atmospheric absorption filtering
        # -----------------------------------------------------

        atmospheric_absorption_mask = (
            (
                (wavelengths >= 406)
                & (wavelengths <= 424)
            )
            |
            (
                (wavelengths >= 1317)
                & (wavelengths <= 1533)
            )
            |
            (
                (wavelengths >= 1784)
                & (wavelengths <= 2035)
            )
        )

        atmospheric_absorption_indices = np.flatnonzero(
            atmospheric_absorption_mask
        )

        # -----------------------------------------------------
        # Pixel error masks
        # -----------------------------------------------------

        # Assumes error datasets use the same raw axes as the DN cubes.
        vnir_error = np.swapaxes(h5f[vnir_error_path][...], 1, 2)[:, :, ::-1]
        swir_error = np.swapaxes(h5f[swir_error_path][...], 1, 2)[:, :, ::-1]
        if vnir_error.shape != vnir_dn.shape or swir_error.shape != swir_dn.shape:
            raise ValueError("Error matrix and DN cube shapes differ")
        error_mask = np.concatenate([vnir_error, swir_error], axis=2)[:, :, sorted_idx] != 0
        cube[error_mask] = np.nan
        defective_fraction = error_mask.mean(axis=(0, 1))

        invalid_bands = np.flatnonzero(
            defective_fraction >= 0.10
        )

    # ---------------------------------------------------------
    # Combine initial bands to remove
    # ---------------------------------------------------------

    bands_to_remove = np.unique(
        np.concatenate(
            [
                zero_wavelength_indices,
                zero_flagged_indices,
                atmospheric_absorption_indices,
                invalid_bands,
            ]
        )
    )

    all_bands = np.arange(
        cube.shape[2]
    )

    bands_to_keep = np.setdiff1d(
        all_bands,
        bands_to_remove,
    )

    if len(bands_to_keep) < 2:
        raise ValueError(
            "Not enough valid hyperspectral bands remain "
            "after initial filtering."
        )

    # ---------------------------------------------------------
    # Apply initial filtering
    # ---------------------------------------------------------

    img_filtered = cube[
        :,
        :,
        bands_to_keep,
    ]

    wavelengths_filtered = wavelengths[
        bands_to_keep
    ]

    fwhm_filtered = fwhm[
        bands_to_keep
    ]

    logger.info(
        "Initial filtering removed %d bands.",
        len(bands_to_remove),
    )

    # ---------------------------------------------------------
    # Cross-track illumination correction
    # ---------------------------------------------------------

    band_origin_filtered = band_origin[bands_to_keep]

    img_filtered, cross_track_gains = (
        correct_cross_track_illumination(
            cube=img_filtered,
            band_origin=band_origin_filtered,
            sample_fraction=0.20,
            min_samples_per_column=30,
            smoothing_sigma=8.0,
            max_gain=1.25,
            random_state=42,
        )
    )


    # ---------------------------------------------------------
    # SNR filtering
    # ---------------------------------------------------------

    logger.info(
        "Estimating hyperspectral band SNR..."
    )

    # Convert:
    # (rows, columns, bands)
    # to
    # (rows, bands, columns)

    cube_for_snr = np.transpose(
        img_filtered,
        (0, 2, 1),
    )

    snr_result = filter_bands_by_snr(
        cube_for_snr,
        noise_type="additive",
        min_snr_db=10,
    )

    snr_keep = snr_result["keep_bands"]
    snr_db = snr_result["snr_db"]

    if np.count_nonzero(snr_keep) < 2:
        raise ValueError(
            "Fewer than two hyperspectral bands remain "
            "after SNR filtering."
        )

    logger.info(
        "Removed %d bands with SNR < 10 dB.",
        np.count_nonzero(~snr_keep),
    )

    # Convert back:
    # (rows, bands, columns)
    # to
    # (rows, columns, bands)

    img_filtered = np.transpose(
        snr_result["cube"],
        (0, 2, 1),
    )

    # Update spectral metadata

    wavelengths_filtered = wavelengths_filtered[
        snr_keep
    ]

    fwhm_filtered = fwhm_filtered[
        snr_keep
    ]

    # Preserve original band indices

    bands_to_keep = bands_to_keep[
        snr_keep
    ]
    band_origin_filtered = band_origin[bands_to_keep]

    logger.info(
        "Final hyperspectral cube contains %d bands.",
        img_filtered.shape[2],
    )

    # ---------------------------------------------------------
    # Prepare data for GeoTIFF
    # ---------------------------------------------------------

    img_filtered = np.nan_to_num(
        img_filtered,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    ).astype(np.float32)

    # ---------------------------------------------------------
    # Raster geotransform
    # ---------------------------------------------------------

    resolution = 30.0

    transform = from_origin(
        float(xmin),
        float(ymax),
        resolution,
        resolution,
    )

    # ---------------------------------------------------------
    # Write hyperspectral GeoTIFF
    # ---------------------------------------------------------

    with rasterio.open(
        output_path,
        "w",
        driver="GTiff",
        height=img_filtered.shape[0],
        width=img_filtered.shape[1],
        count=img_filtered.shape[2],
        dtype="float32",
        crs=f"EPSG:{epsg}",
        transform=transform,
        nodata=0,
        compress="deflate",
        predictor=2,
        tiled=True,
        blockxsize=256,
        blockysize=256,
        interleave="band",
    ) as dst:

        dst.update_tags(
            wavelength=(
                "{"
                + ",".join(
                    f"{value:.5f}"
                    for value in wavelengths_filtered
                )
                + "}"
            ),
            wavelength_units="nanometers",
            preprocessing_version="2",
            snr_db="{" + ",".join(str(v) for v in snr_db[snr_keep]) + "}",
            band_origin="{" + ",".join(band_origin_filtered) + "}",
            fwhm=(
                "{"
                + ",".join(
                    f"{value:.5f}"
                    for value in fwhm_filtered
                )
                + "}"
            ),
        )

        for band_idx in tqdm(
            range(img_filtered.shape[2]),
            desc="Writing HS bands",
        ):

            dst.write(
                img_filtered[:, :, band_idx],
                band_idx + 1,
            )

            dst.set_band_description(
                band_idx + 1,
                (
                    f"Band {bands_to_keep[band_idx] + 1} "
                    f"[{band_origin_filtered[band_idx]}] "
                    f"({wavelengths_filtered[band_idx]:.5f} nm)"
                ),
            )

    logger.info(
        "Temporary hyperspectral image created: %s",
        output_path,
    )

    metadata = [
        cloud_percentage,
        sea_pixels_percentage,
        sun_azimuth_angle,
    ]

    return (
        output_path,
        wavelengths_filtered,
        fwhm_filtered,
        metadata,
    )

def get_raster_footprint_wgs84(
    raster_path: str | Path,
) -> Polygon:
    """
    Get the footprint of a raster and transform it to WGS84.

    Args:
        raster_path:
            Path to the input raster.

    Returns:
        Shapely Polygon representing the raster footprint
        in EPSG:4326 (longitude, latitude).

    Raises:
        FileNotFoundError:
            If the raster does not exist.
        ValueError:
            If the raster has no CRS.
    """

    raster_path = Path(raster_path)

    if not raster_path.is_file():
        raise FileNotFoundError(
            f"Raster not found: {raster_path}"
        )

    # ---------------------------------------------------------
    # Read raster bounds and CRS
    # ---------------------------------------------------------

    with rasterio.open(raster_path) as src:
        bounds = src.bounds
        crs = src.crs

    if crs is None:
        raise ValueError(
            f"Raster has no CRS: {raster_path}"
        )

    # ---------------------------------------------------------
    # Transform coordinates to WGS84
    # ---------------------------------------------------------

    transformer = Transformer.from_crs(
        crs,
        "EPSG:4326",
        always_xy=True,
    )

    ul = transformer.transform(
        bounds.left,
        bounds.top,
    )

    ur = transformer.transform(
        bounds.right,
        bounds.top,
    )

    lr = transformer.transform(
        bounds.right,
        bounds.bottom,
    )

    ll = transformer.transform(
        bounds.left,
        bounds.bottom,
    )

    # ---------------------------------------------------------
    # Create footprint
    # ---------------------------------------------------------

    footprint = Polygon([
        ul,
        ur,
        lr,
        ll,
    ])

    return footprint