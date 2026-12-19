"""Image segmentation algorithms following the lab notebook examples."""

import numpy as np
from scipy import ndimage
from sklearn.neighbors import KNeighborsClassifier

from dip.basic_operations import _validate_image, rgb_to_grayscale
from dip.edge_detection import SOBEL_GX, SOBEL_GY, convolve_3x3

# Representative RGB training colors and display palette matching the lab example
_KNN_TRAIN_X = np.array(
    [
        [255, 0, 0],
        [250, 10, 10],
        [0, 255, 0],
        [10, 250, 10],
        [0, 0, 255],
        [10, 10, 250],
    ],
    dtype=np.float64,
)
_KNN_TRAIN_Y = np.array([0, 0, 1, 1, 2, 2], dtype=np.int32)
_KNN_CLASS_COLORS = np.array(
    [
        [220, 40, 40],   # Class 0: Red region
        [40, 180, 75],   # Class 1: Green region
        [40, 90, 220],   # Class 2: Blue region
    ],
    dtype=np.uint8,
)


def edge_based_segmentation(img, threshold=0.15):
    """Segment objects via smoothing, Sobel gradient thresholding, and hole filling."""
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float, np.number)):
        raise ValueError("threshold must be a number between 0 and 1.")
    thresh_val = float(threshold)
    if not np.isfinite(thresh_val) or not (0.0 <= thresh_val <= 1.0):
        raise ValueError("threshold must be between 0.0 and 1.0.")

    # 1. Convert to grayscale and normalize to [0.0, 1.0]
    gray = rgb_to_grayscale(img).astype(np.float64) / 255.0

    # 2. Smooth lightly before computing Sobel gradients
    smoothed = ndimage.gaussian_filter(gray, sigma=1.0)
    gx = convolve_3x3(smoothed, SOBEL_GX)
    gy = convolve_3x3(smoothed, SOBEL_GY)
    magnitude = np.sqrt(gx**2 + gy**2)

    # 3. Threshold edge magnitude and fill enclosed interior holes
    edges = magnitude > thresh_val
    filled = ndimage.binary_fill_holes(edges)

    return np.where(filled, 255, 0).astype(np.uint8)


def knn_color_segmentation(img, k=3):
    """Segment an image by classifying RGB pixel features with KNN."""
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
        raise ValueError("k must be an integer between 1 and 6.")
    n_neighbors = int(k)
    if n_neighbors < 1 or n_neighbors > len(_KNN_TRAIN_X):
        raise ValueError(f"k must be between 1 and {len(_KNN_TRAIN_X)}.")

    # 1. Ensure a 3-channel RGB image (expand grayscale cleanly if needed)
    arr = _validate_image(img)
    if arr.ndim == 2:
        rgb = np.stack([arr, arr, arr], axis=-1)
    else:
        rgb = arr

    height, width = rgb.shape[:2]

    # 2. Train KNN classifier on RGB color samples
    knn = KNeighborsClassifier(n_neighbors=n_neighbors)
    knn.fit(_KNN_TRAIN_X, _KNN_TRAIN_Y)

    # 3. Predict pixel classes and reconstruct RGB segmented image
    pixels = rgb.reshape(-1, 3).astype(np.float64)
    labels = knn.predict(pixels)
    segmented_rgb = _KNN_CLASS_COLORS[labels].reshape(height, width, 3)

    return segmented_rgb.astype(np.uint8)
