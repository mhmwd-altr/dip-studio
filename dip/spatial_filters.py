"""Spatial domain filtering algorithms written with explicit kernels and padding."""

import numpy as np

from dip.basic_operations import _validate_image


def _validate_kernel_size(kernel_size):
    """Ensure kernel_size is an odd integer >= 3."""
    if isinstance(kernel_size, bool) or not isinstance(kernel_size, (int, np.integer)):
        raise ValueError("kernel_size must be an odd integer >= 3.")
    size = int(kernel_size)
    if size < 3 or size % 2 == 0:
        raise ValueError("kernel_size must be an odd integer >= 3 (e.g., 3, 5, 7).")
    if size > 15:
        raise ValueError("kernel_size must not exceed 15.")
    return size


def _apply_channel_filter(arr, filter_fn, kernel_size):
    """Apply a 2D spatial filter function to grayscale or each RGB channel."""
    if arr.ndim == 2:
        return filter_fn(arr, kernel_size)

    output = np.zeros_like(arr, dtype=np.uint8)
    for c in range(3):
        output[:, :, c] = filter_fn(arr[:, :, c], kernel_size)
    return output


def _average_2d(channel, kernel_size):
    """Convolve a single 2D channel with a normalized box averaging kernel."""
    height, width = channel.shape
    pad = kernel_size // 2

    # Build explicit uniform averaging mask
    kernel = np.ones((kernel_size, kernel_size), dtype=np.float64) / (
        kernel_size * kernel_size
    )

    # Replicate border pixels so output preserves input dimensions without black borders
    padded = np.pad(channel.astype(np.float64), pad_width=pad, mode="edge")
    accumulator = np.zeros((height, width), dtype=np.float64)

    for ki in range(kernel_size):
        for kj in range(kernel_size):
            accumulator += padded[ki : ki + height, kj : kj + width] * kernel[ki, kj]

    return np.clip(np.round(accumulator), 0, 255).astype(np.uint8)


def average_filter(img, kernel_size=3):
    """Smooth an image using an explicit kernel_size x kernel_size averaging mask."""
    size = _validate_kernel_size(kernel_size)
    arr = _validate_image(img)
    return _apply_channel_filter(arr, _average_2d, size)


def _median_2d(channel, kernel_size):
    """Replace each pixel in a 2D channel with the median of its k x k neighborhood."""
    height, width = channel.shape
    pad = kernel_size // 2
    padded = np.pad(channel, pad_width=pad, mode="edge")

    # Gather all k*k shifted neighbor views for each pixel
    neighbors = []
    for ki in range(kernel_size):
        for kj in range(kernel_size):
            neighbors.append(padded[ki : ki + height, kj : kj + width])

    neighborhood_stack = np.stack(neighbors, axis=-1)
    sorted_neighbors = np.sort(neighborhood_stack, axis=-1)
    median_index = (kernel_size * kernel_size) // 2
    return sorted_neighbors[:, :, median_index].astype(np.uint8)


def median_filter(img, kernel_size=3):
    """Remove salt-and-pepper noise using a manual neighborhood median filter."""
    size = _validate_kernel_size(kernel_size)
    arr = _validate_image(img)
    return _apply_channel_filter(arr, _median_2d, size)


def add_salt_and_pepper_noise(img, amount=0.06):
    """Inject synthetic salt-and-pepper noise into an image for filter testing."""
    if isinstance(amount, bool) or not isinstance(amount, (int, float, np.number)):
        raise ValueError("amount must be a number between 0 and 0.5.")
    ratio = float(amount)
    if not np.isfinite(ratio) or not (0.0 < ratio <= 0.5):
        raise ValueError("amount must be between 0.0 and 0.5.")

    arr = _validate_image(img)
    noisy = arr.copy()
    height, width = arr.shape[:2]

    rng = np.random.default_rng()
    half = ratio / 2.0
    random_grid = rng.random((height, width))
    salt_mask = random_grid < half
    pepper_mask = (random_grid >= half) & (random_grid < ratio)

    if arr.ndim == 2:
        noisy[salt_mask] = 255
        noisy[pepper_mask] = 0
    else:
        noisy[salt_mask] = [255, 255, 255]
        noisy[pepper_mask] = [0, 0, 0]

    return noisy.astype(np.uint8)
