import numpy as np
import logging
from pathlib import Path
import math
import rasterio
from skimage.transform import resize
from enmap_pansharpening.download.models import PreprocessedPair

from dataclasses import dataclass

logger = logging.getLogger(__name__)

@dataclass
class PansharpeningParameters:
    means: np.ndarray
    coeffs: np.ndarray
    wavelength: list[str]
    fwhm: list[float]

@dataclass
class PansharpeningResult:
    hs_path: Path
    pan_path: Path
    means: np.ndarray
    coeffs: np.ndarray

def alpha_estimation(a, imageHR0):
    a = np.asarray(a, dtype=np.float64)
    imageHR0 = np.asarray(imageHR0, dtype=np.float64)
    if not np.isfinite(a).all() or not np.isfinite(imageHR0).all():
        raise ValueError("Least-squares inputs must be finite")
    if a.ndim != 3 or imageHR0.shape != a.shape[:2]:
        raise ValueError("Incompatible least-squares input shapes")
    design = a.reshape(-1, a.shape[2], order="F")
    target = imageHR0.reshape(-1, 1, order="F")
    return np.linalg.lstsq(design, target, rcond=None)[0]

def orthogonalize_hyperspectral(HS, I):
    HS = np.asarray(HS, dtype=np.float64)
    I = np.asarray(I, dtype=np.float64)
    if HS.ndim != 3 or I.shape != HS.shape[:2] or not HS.size:
        raise ValueError("Incompatible or empty HS/intensity arrays")
    if not np.isfinite(HS).all() or not np.isfinite(I).all():
        raise ValueError("HS and intensity must be finite")
    H, W, B = HS.shape
    flat = HS.reshape(-1, B)
    intensity = I.ravel()
    means = flat.mean(axis=0)
    centered = flat - means
    orth = np.zeros_like(centered)
    coeffs = []
    # Relative tolerance: suppress projections onto numerically null bases.
    tol = 1e-12
    reference = max(np.linalg.norm(centered, axis=0).max(), np.linalg.norm(intensity))
    def projection(v, basis):
        norm = np.linalg.norm(basis)
        if norm == 0 or norm <= tol * reference:
            return 0.0
        return float(np.dot(v, basis / norm) / norm)
    for b in range(B):
        v = centered[:, b].copy()
        ci = projection(v, intensity)
        v -= ci * intensity
        previous = []
        for j in range(b):
            c = projection(v, orth[:, j])
            v -= c * orth[:, j]
            previous.append(c)
        orth[:, b] = v
        coeffs.append({"coeff_I": ci, "coeffs_prev": previous})
    return orth.reshape(H, W, B), means, coeffs


def read_hs_file(hs_file_path):
    """Read hyperspectral raster."""

    with rasterio.open(hs_file_path) as src:
        HS = src.read()

        profile = src.profile.copy()
        descriptions = src.descriptions
        nodata = src.nodata
        crs = src.crs
        transform = src.transform

    # Rasterio: (bands, rows, cols)
    # Convert to: (rows, cols, bands)
    HS = np.moveaxis(HS, 0, -1)

    return {
        "data": HS,
        "profile": profile,
        "descriptions": descriptions,
        "nodata": nodata,
        "crs": crs,
        "transform": transform,
    }


def read_pan_file(pan_file_path):
    """Read panchromatic raster."""

    with rasterio.open(pan_file_path) as src:
        PAN = src.read(1)

        profile = src.profile.copy()
        nodata = src.nodata
        crs = src.crs
        transform = src.transform

    return {
        "data": PAN,
        "profile": profile,
        "nodata": nodata,
        "crs": crs,
        "transform": transform,
    }


def calculate_synthetic_intensity(
    HS,
    PAN,
    alpha_estimation
):
    """Calculate the synthetic PAN/intensity image."""

    HS = np.asarray(HS, dtype=np.float64)
    PAN = np.asarray(PAN, dtype=np.float64)
    r_im, c_im, _ = HS.shape

    # Downsample PAN to HS resolution
    pan_in_down = resize(
        PAN,
        (r_im, c_im),
        order=2,
        preserve_range=True
    )

    # Center HS and PAN
    imageLR0 = HS - np.mean(
        HS,
        axis=(0, 1),
        keepdims=True
    )

    imageHR0 = pan_in_down - np.mean(pan_in_down)

    # Estimate optimal weights
    a = np.dstack(
        (
            imageLR0,
            np.ones((r_im, c_im))
        )
    )

    alpha = alpha_estimation(a, imageHR0)
    alpha = np.reshape(alpha, (1, 1, len(alpha)))

    # Calculate synthetic intensity
    kk2 = np.tile(
        alpha,
        (r_im, c_im, 1)
    )

    kk = np.dstack(
        (
            imageLR0,
            np.ones((r_im, c_im))
        )
    )

    I = np.sum(kk * kk2, axis=2)

    I0 = I - np.mean(I)

    return I, I0


def orthogonalize_hs(
    HS,
    I0,
    orthogonalize_hyperspectral
):
    """Orthogonalize HS bands using Gram-Schmidt."""

    HS_orth, means, coeffs = orthogonalize_hyperspectral(
        HS,
        I0
    )

    return HS_orth, means, coeffs


def adjust_pan(PAN, I):
    """Match PAN statistics; reject scenes without usable spatial guidance."""
    PAN = np.asarray(PAN, dtype=np.float64)
    I = np.asarray(I, dtype=np.float64)
    if not PAN.size or not I.size or not np.isfinite(PAN).all() or not np.isfinite(I).all():
        raise ValueError("PAN and intensity must be nonempty and finite")
    pan_std = np.std(PAN)
    intensity_std = np.std(I)
    if pan_std <= 1e-12 * np.max(np.abs(PAN)) or intensity_std <= 1e-12 * np.max(np.abs(I)):
        raise ValueError("Constant or nearly constant PAN/intensity: sharpening is undefined")
    gain = intensity_std / pan_std
    bias = np.mean(I) - np.mean(PAN) * gain
    adjusted = PAN * gain + bias
    if not np.isfinite(adjusted).all():
        raise ValueError("Nonfinite adjusted PAN")
    return adjusted, gain, bias


def save_single_band(
    array,
    output_path,
    profile,
    nodata=None
):
    """Save a single-band raster."""

    profile = profile.copy()

    profile.update(
        dtype=array.dtype,
        count=1,
        compress="lzw",
        tiled=True,
        blockxsize=256,
        blockysize=256,
        nodata=nodata
    )

    with rasterio.open(
        output_path,
        "w",
        **profile
    ) as dst:
        dst.write(array, 1)


def save_multiband(
    array,
    output_path,
    profile,
    descriptions=None,
    nodata=None
):
    """Save a multiband raster."""

    # Convert (rows, cols, bands)
    # -> (bands, rows, cols)
    if array.ndim == 3:
        array_rio = np.transpose(
            array,
            (2, 0, 1)
        )
    else:
        array_rio = array[np.newaxis, :, :]

    profile = profile.copy()

    profile.update(
        dtype=array_rio.dtype,
        count=array_rio.shape[0],
        compress="lzw",
        tiled=True,
        blockxsize=256,
        blockysize=256,
        nodata=nodata
    )

    with rasterio.open(
        output_path,
        "w",
        **profile
    ) as dst:

        dst.write(array_rio)

        if descriptions is not None:
            for i, desc in enumerate(
                descriptions,
                start=1
            ):
                if desc is not None:
                    dst.set_band_description(i, desc)


def get_output_path(file_path, suffix):
    """Create an output path by adding a suffix before .tiff."""

    file_path = Path(file_path)

    return file_path.with_name(
        file_path.stem + suffix + file_path.suffix
    )

def get_scaled_slice(subset, ratio):
    (r_start, r_end), (c_start, c_end) = subset
    r_start_hr = int(r_start * ratio)
    r_end_hr = int(r_end * ratio)
    c_start_hr = int(c_start * ratio)
    c_end_hr = int(c_end * ratio)
    return ((r_start_hr, r_end_hr), (c_start_hr, c_end_hr))

def invert_orthogonalization(HS_orth, means, proj_coeffs, I_flat):
    H, W, B = HS_orth.shape
    HS_orth_flat = np.asarray(HS_orth, dtype=np.float64).reshape(-1, B)
    reconstructed = np.zeros_like(HS_orth_flat)

    for b in range(B):
        v = HS_orth_flat[:, b].copy()
        v += proj_coeffs[b]["coeff_I"] * I_flat

        for i, coeff in enumerate(proj_coeffs[b]["coeffs_prev"]):
            v += coeff * HS_orth_flat[:, i]

        v += means[b]
        reconstructed[:, b] = v

    return reconstructed.reshape(H, W, B)


def save_adjusted_pan(
    pan_path,
    pan_adjusted,
    pan,
):
    """Save the adjusted PseudoPAN image."""

    output_path = get_output_path(
        pan_path,
        "_adjusted",
    )

    save_single_band(
        pan_adjusted,
        output_path,
        pan["profile"],
        pan["nodata"],
    )

    return output_path

def save_orthogonalized_hs(
    hs_path,
    hs_orthogonalized,
    hs,
):
    """Save the orthogonalized hyperspectral image."""

    output_path = get_output_path(
        hs_path,
        "_ortho",
    )

    save_multiband(
        hs_orthogonalized,
        output_path,
        hs["profile"],
        hs["descriptions"],
        hs["nodata"],
    )

    return output_path

def process_pansharpening_pair(
    hs_path,
    pan_path,
) -> PansharpeningResult:

    hs = read_hs_file(hs_path)
    pan = read_pan_file(pan_path)

    intensity, intensity_lowres = (
        calculate_synthetic_intensity(
            hs["data"],
            pan["data"],
            alpha_estimation,
        )
    )

    hs_orthogonalized, means, coeffs = (
        orthogonalize_hyperspectral(
            hs["data"],
            intensity_lowres,
        )
    )

    pan_adjusted, _, _ = adjust_pan(
        pan["data"],
        intensity,
    )

    hs_output = save_orthogonalized_hs(
        hs_path,
        hs_orthogonalized,
        hs,
    )

    pan_output = save_adjusted_pan(
        pan_path,
        pan_adjusted,
        pan,
    )

    return PansharpeningResult(
        hs_path=hs_output,
        pan_path=pan_output,
        means=means,
        coeffs=coeffs,
    )

def pansharpen(
    pair: PreprocessedPair,
):
    """Perform first-stage EnMAP pansharpening."""

    logger.info(
        "Starting first-stage pansharpening"
    )

    images = []
    products = []

    result = process_pansharpening_pair(
        pair.enmap_path,
        pair.sentinel2_pan_path,
    )

    images = [
            result.hs_path,
            result.pan_path,
        ]
    

    products = PansharpeningParameters(
            means=result.means,
            coeffs=result.coeffs,
            wavelength=pair.wavelength,
            fwhm=pair.fwhm,
        )

    logger.info(
        "First-stage pansharpening completed"
    )

    return images, products