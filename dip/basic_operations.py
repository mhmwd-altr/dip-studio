"""Basic image processing operations written in the academic lab style."""

import numpy as np


def _validate_image(img):
    """Validate and normalize an input image array without mutating the original."""
    arr = np.asarray(img)
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]
    elif arr.ndim == 3 and arr.shape[2] == 4:
        # Drop alpha channel if an RGBA array is passed directly
        arr = arr[:, :, :3]

    if arr.ndim not in (2, 3) or (arr.ndim == 3 and arr.shape[2] != 3):
        raise ValueError(
            f"Expected a 2D grayscale or 3-channel RGB image, got shape {arr.shape}."
        )
    if arr.size == 0:
        raise ValueError("Input image cannot be empty.")
    return arr.copy()


def rgb_to_grayscale(img):
    """Convert an RGB image to grayscale using Gray = 0.299*R + 0.587*G + 0.114*B."""
    arr = _validate_image(img)
    if arr.ndim == 2:
        return np.clip(arr, 0, 255).astype(np.uint8)

    r = arr[:, :, 0].astype(np.float64)
    g = arr[:, :, 1].astype(np.float64)
    b = arr[:, :, 2].astype(np.float64)

    gray = 0.299 * r + 0.587 * g + 0.114 * b
    return np.clip(gray, 0, 255).astype(np.uint8)


def binary_threshold(img, threshold=128):
    """Convert an image to binary (0 or 255) using the given threshold."""
    if isinstance(threshold, bool) or not (0 <= threshold <= 255):
        raise ValueError("Threshold must be between 0 and 255.")

    # Thresholding requires grayscale; convert RGB automatically
    gray = rgb_to_grayscale(img)
    binary = np.where(gray >= threshold, 255, 0).astype(np.uint8)
    return binary


def adjust_brightness(img, bias=50):
    """Adjust image brightness by adding a bias and clipping values to [0, 255]."""
    arr = _validate_image(img)
    bright = arr.astype(np.int32) + int(round(bias))
    return np.clip(bright, 0, 255).astype(np.uint8)


def _stretch_channel(channel):
    """Stretch a single 2D channel linearly to span [0, 255]."""
    ch = channel.astype(np.float64)
    r_min = np.min(ch)
    r_max = np.max(ch)

    if r_max > r_min:
        stretched = (ch - r_min) * 255.0 / (r_max - r_min)
        return np.clip(stretched, 0, 255).astype(np.uint8)
    return np.clip(ch, 0, 255).astype(np.uint8)


def contrast_stretching(img):
    """Enhance image contrast via min-max stretching (per channel for RGB)."""
    arr = _validate_image(img)
    if arr.ndim == 2:
        return _stretch_channel(arr)

    stretched = np.zeros_like(arr, dtype=np.uint8)
    for c in range(3):
        stretched[:, :, c] = _stretch_channel(arr[:, :, c])
    return stretched


def histogram_equalization(img):
    """Equalize intensity histogram (automatically converts RGB to grayscale)."""
    gray = rgb_to_grayscale(img)

    # Compute intensity histogram for values 0..255
    hist = np.bincount(gray.ravel(), minlength=256)
    cdf = hist.cumsum()

    nonzero_cdf = cdf[cdf > 0]
    if nonzero_cdf.size == 0:
        return gray

    cdf_min = nonzero_cdf.min()
    total_pixels = gray.size

    if total_pixels > cdf_min:
        lut = np.round((cdf - cdf_min) * 255.0 / (total_pixels - cdf_min))
        lut = np.clip(lut, 0, 255).astype(np.uint8)
    else:
        # Constant image: keep original intensity unchanged
        return gray

    return lut[gray]


def gamma_correction(img, gamma=0.5):
    """Apply power-law gamma correction: s = 255 * (r / 255) ** gamma."""
    if isinstance(gamma, bool) or gamma <= 0:
        raise ValueError("Gamma must be greater than 0.")

    arr = _validate_image(img)
    normalized = arr.astype(np.float64) / 255.0
    corrected = np.power(normalized, float(gamma))
    return np.clip(corrected * 255.0, 0, 255).astype(np.uint8)
