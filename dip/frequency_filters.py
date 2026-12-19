"""Frequency domain filtering using NumPy 2D FFT and explicit filter masks."""

import numpy as np

from dip.basic_operations import _validate_image


def _validate_cutoff(cutoff):
    """Validate frequency cutoff radius D0 > 0."""
    if isinstance(cutoff, bool) or not isinstance(cutoff, (int, float, np.number)):
        raise ValueError("cutoff must be a positive number.")
    value = float(cutoff)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError("cutoff must be greater than 0.")
    return value


def _validate_order(order):
    """Validate Butterworth filter order n >= 1."""
    if isinstance(order, bool) or not isinstance(order, (int, np.integer)):
        raise ValueError("order must be an integer >= 1.")
    value = int(order)
    if value < 1 or value > 10:
        raise ValueError("order must be between 1 and 10.")
    return value


def _validate_strength(strength):
    """Validate sharpening emphasis strength >= 0."""
    if isinstance(strength, bool) or not isinstance(strength, (int, float, np.number)):
        raise ValueError("strength must be a non-negative number.")
    value = float(strength)
    if not np.isfinite(value) or value < 0.0:
        raise ValueError("strength must be >= 0.")
    return value


def _frequency_distance_grid(rows, cols):
    """Compute Euclidean distance D(u, v) from the centered frequency origin."""
    crow, ccol = rows // 2, cols // 2
    u = np.arange(rows, dtype=np.float64) - crow
    v = np.arange(cols, dtype=np.float64) - ccol
    grid_u, grid_v = np.meshgrid(u, v, indexing="ij")
    return np.sqrt(grid_u**2 + grid_v**2)


def _filter_2d_fft(channel, mask, use_real=False):
    """Transform a 2D channel via FFT, multiply by mask, and invert back."""
    # 1. Compute 2D FFT and shift zero-frequency component to the center
    freq = np.fft.fft2(channel.astype(np.float64))
    freq_shifted = np.fft.fftshift(freq)

    # 2. Apply frequency mask
    filtered_shifted = freq_shifted * mask

    # 3. Shift back and compute inverse 2D FFT
    freq_ishifted = np.fft.ifftshift(filtered_shifted)
    spatial = np.fft.ifft2(freq_ishifted)

    result = np.real(spatial) if use_real else np.abs(spatial)
    return np.clip(np.round(result), 0, 255).astype(np.uint8)


def _apply_frequency_mask(img, mask_builder, use_real=False):
    """Build the frequency mask for image dimensions and apply to grayscale or RGB."""
    arr = _validate_image(img)
    rows, cols = arr.shape[:2]

    distances = _frequency_distance_grid(rows, cols)
    mask = mask_builder(distances)

    if arr.ndim == 2:
        return _filter_2d_fft(arr, mask, use_real=use_real)

    output = np.zeros_like(arr, dtype=np.uint8)
    for c in range(3):
        output[:, :, c] = _filter_2d_fft(arr[:, :, c], mask, use_real=use_real)
    return output


def ideal_low_pass(img, cutoff=30):
    """Apply an Ideal Low-Pass Filter in the frequency domain."""
    d0 = _validate_cutoff(cutoff)
    return _apply_frequency_mask(img, lambda d: (d <= d0).astype(np.float64))


def ideal_high_pass(img, cutoff=30):
    """Apply an Ideal High-Pass Filter in the frequency domain."""
    d0 = _validate_cutoff(cutoff)
    return _apply_frequency_mask(img, lambda d: (d > d0).astype(np.float64))


def gaussian_low_pass(img, cutoff=30):
    """Apply a Gaussian Low-Pass Filter in the frequency domain."""
    d0 = _validate_cutoff(cutoff)
    return _apply_frequency_mask(
        img, lambda d: np.exp(-(d**2) / (2.0 * (d0**2)))
    )


def gaussian_high_pass(img, cutoff=30):
    """Apply a Gaussian High-Pass Filter in the frequency domain."""
    d0 = _validate_cutoff(cutoff)
    return _apply_frequency_mask(
        img, lambda d: 1.0 - np.exp(-(d**2) / (2.0 * (d0**2)))
    )


def _butterworth_hp_mask(distances, d0, n):
    """Build a Butterworth High-Pass mask with safe handling at D(u, v) = 0."""
    mask = np.zeros_like(distances, dtype=np.float64)
    nonzero = distances > 0
    mask[nonzero] = 1.0 / (1.0 + (d0 / distances[nonzero]) ** (2 * n))
    return mask


def butterworth_low_pass(img, cutoff=30, order=2):
    """Apply a Butterworth Low-Pass Filter of order n in the frequency domain."""
    d0 = _validate_cutoff(cutoff)
    n = _validate_order(order)
    return _apply_frequency_mask(
        img, lambda d: 1.0 / (1.0 + (d / d0) ** (2 * n))
    )


def butterworth_high_pass(img, cutoff=30, order=2):
    """Apply a Butterworth High-Pass Filter of order n in the frequency domain."""
    d0 = _validate_cutoff(cutoff)
    n = _validate_order(order)
    return _apply_frequency_mask(img, lambda d: _butterworth_hp_mask(d, d0, n))


def butterworth_high_pass_sharpening(img, cutoff=30, order=2, strength=1.0):
    """Sharpen an image using Butterworth high-frequency emphasis: H = 1 + k * H_hp."""
    d0 = _validate_cutoff(cutoff)
    n = _validate_order(order)
    k = _validate_strength(strength)
    return _apply_frequency_mask(
        img,
        lambda d: 1.0 + k * _butterworth_hp_mask(d, d0, n),
        use_real=True,
    )
