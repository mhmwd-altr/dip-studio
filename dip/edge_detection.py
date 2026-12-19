"""Edge detection algorithms written with manual 3x3 kernel convolution."""

import numpy as np

from dip.basic_operations import rgb_to_grayscale

SOBEL_GX = np.array(
    [
        [-1, 0, 1],
        [-2, 0, 2],
        [-1, 0, 1],
    ],
    dtype=np.float64,
)

SOBEL_GY = np.array(
    [
        [-1, -2, -1],
        [0, 0, 0],
        [1, 2, 1],
    ],
    dtype=np.float64,
)

LAPLACIAN_KERNEL = np.array(
    [
        [0, -1, 0],
        [-1, 4, -1],
        [0, -1, 0],
    ],
    dtype=np.float64,
)


def convolve_3x3(gray_float, kernel):
    """Convolve a 2D float64 image with a 3x3 kernel using edge-replicated padding."""
    height, width = gray_float.shape
    padded = np.pad(gray_float, pad_width=1, mode="edge")
    output = np.zeros((height, width), dtype=np.float64)

    for ki in range(3):
        for kj in range(3):
            output += padded[ki : ki + height, kj : kj + width] * kernel[ki, kj]

    return output


def _normalize_to_uint8(response):
    """Scale a non-negative edge response map to [0, 255] uint8 safely."""
    max_val = float(np.max(response))
    if max_val <= 0.0:
        return np.zeros(response.shape, dtype=np.uint8)
    scaled = (response / max_val) * 255.0
    return np.clip(np.round(scaled), 0, 255).astype(np.uint8)


def sobel_edge_detection(img):
    """Detect edges using manual horizontal and vertical 3x3 Sobel kernels."""
    # 1. Convert RGB input to grayscale automatically
    gray = rgb_to_grayscale(img).astype(np.float64)

    # 2. Convolve with horizontal (Gx) and vertical (Gy) Sobel masks
    gradient_x = convolve_3x3(gray, SOBEL_GX)
    gradient_y = convolve_3x3(gray, SOBEL_GY)

    # 3. Compute gradient magnitude and normalize to [0, 255]
    magnitude = np.sqrt(gradient_x**2 + gradient_y**2)
    return _normalize_to_uint8(magnitude)


def laplacian_edge_detection(img):
    """Detect edges using a manual 4-neighborhood 3x3 Laplacian kernel."""
    # 1. Convert RGB input to grayscale automatically
    gray = rgb_to_grayscale(img).astype(np.float64)

    # 2. Apply 3x3 Laplacian convolution
    laplacian = convolve_3x3(gray, LAPLACIAN_KERNEL)

    # 3. Take absolute magnitude and normalize to [0, 255]
    return _normalize_to_uint8(np.abs(laplacian))
