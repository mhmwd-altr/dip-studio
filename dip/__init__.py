"""Digital Image Processing algorithms package (Phases 1 & 2)."""

from dip.basic_operations import (
    adjust_brightness,
    binary_threshold,
    contrast_stretching,
    gamma_correction,
    histogram_equalization,
    rgb_to_grayscale,
)
from dip.edge_detection import laplacian_edge_detection, sobel_edge_detection
from dip.frequency_filters import (
    butterworth_high_pass,
    butterworth_high_pass_sharpening,
    butterworth_low_pass,
    gaussian_high_pass,
    gaussian_low_pass,
    ideal_high_pass,
    ideal_low_pass,
)
from dip.processor import (
    apply_algorithm,
    get_available_algorithms,
    get_user_goals,
    resolve_algorithm,
)
from dip.segmentation import edge_based_segmentation, knn_color_segmentation
from dip.spatial_filters import average_filter, median_filter

__all__ = [
    "rgb_to_grayscale",
    "binary_threshold",
    "adjust_brightness",
    "contrast_stretching",
    "histogram_equalization",
    "gamma_correction",
    "average_filter",
    "median_filter",
    "sobel_edge_detection",
    "laplacian_edge_detection",
    "ideal_low_pass",
    "ideal_high_pass",
    "gaussian_low_pass",
    "gaussian_high_pass",
    "butterworth_low_pass",
    "butterworth_high_pass",
    "butterworth_high_pass_sharpening",
    "edge_based_segmentation",
    "knn_color_segmentation",
    "apply_algorithm",
    "resolve_algorithm",
    "get_available_algorithms",
    "get_user_goals",
]
