"""Dispatcher mapping algorithm names and user-facing goals to DIP functions."""

import math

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
from dip.segmentation import edge_based_segmentation, knn_color_segmentation
from dip.spatial_filters import average_filter, median_filter


def _parse_int_param(params, name, default):
    """Parse an integer parameter from request parameters."""
    raw = params.get(name, default)
    if raw is None or raw == "":
        return default
    if isinstance(raw, (bool, float)):
        raise ValueError(f"Parameter '{name}' must be an integer.")
    try:
        return int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Parameter '{name}' must be an integer.") from exc


def _parse_float_param(params, name, default):
    """Parse a float parameter from request parameters."""
    raw = params.get(name, default)
    if raw is None or raw == "":
        return default
    if isinstance(raw, bool):
        raise ValueError(f"Parameter '{name}' must be a number.")
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Parameter '{name}' must be a number.") from exc
    if not math.isfinite(value):
        raise ValueError(f"Parameter '{name}' must be a finite number.")
    return value


ALGORITHMS = {
    "rgb_to_grayscale": {
        "label": "Convert to Grayscale",
        "category": "basic",
        "requires_grayscale": False,
        "description": "Convert RGB image to grayscale using 0.299R + 0.587G + 0.114B.",
        "parameters": [],
        "handler": lambda img, params: rgb_to_grayscale(img),
    },
    "binary_threshold": {
        "label": "Black & White (Binary)",
        "category": "basic",
        "requires_grayscale": True,
        "description": "Convert image to binary using thresholding (default T = 128).",
        "parameters": [
            {"name": "threshold", "type": "int", "default": 128, "min": 0, "max": 255, "step": 1}
        ],
        "handler": lambda img, params: binary_threshold(
            img, threshold=_parse_int_param(params, "threshold", 128)
        ),
    },
    "adjust_brightness": {
        "label": "Brighter / Darker",
        "category": "basic",
        "requires_grayscale": False,
        "description": "Adjust brightness by adding bias and clipping to [0, 255].",
        "parameters": [
            {"name": "bias", "type": "int", "default": 50, "min": -255, "max": 255, "step": 1}
        ],
        "handler": lambda img, params: adjust_brightness(
            img, bias=_parse_int_param(params, "bias", 50)
        ),
    },
    "contrast_stretching": {
        "label": "Improve Contrast (Stretching)",
        "category": "basic",
        "requires_grayscale": False,
        "description": "Stretch pixel intensities linearly to span the full [0, 255] range.",
        "parameters": [],
        "handler": lambda img, params: contrast_stretching(img),
    },
    "histogram_equalization": {
        "label": "Improve Contrast (Histogram Equalization)",
        "category": "basic",
        "requires_grayscale": True,
        "description": "Equalize the image intensity histogram to improve global contrast.",
        "parameters": [],
        "handler": lambda img, params: histogram_equalization(img),
    },
    "gamma_correction": {
        "label": "Fix Dark / Bright Image (Gamma)",
        "category": "basic",
        "requires_grayscale": False,
        "description": "Apply power-law gamma correction (gamma < 1 brightens, gamma > 1 darkens).",
        "parameters": [
            {"name": "gamma", "type": "float", "default": 0.5, "min": 0.1, "max": 5.0, "step": 0.1}
        ],
        "handler": lambda img, params: gamma_correction(
            img, gamma=_parse_float_param(params, "gamma", 0.5)
        ),
    },
    "average_filter": {
        "label": "Blur / Smooth (Average Filter)",
        "category": "spatial",
        "requires_grayscale": False,
        "description": "Smooth image using an explicit k x k averaging mask.",
        "parameters": [
            {"name": "kernel_size", "type": "int", "default": 3, "min": 3, "max": 15, "step": 2}
        ],
        "handler": lambda img, params: average_filter(
            img, kernel_size=_parse_int_param(params, "kernel_size", 3)
        ),
    },
    "median_filter": {
        "label": "Remove Noise (Median Filter)",
        "category": "spatial",
        "requires_grayscale": False,
        "description": "Remove salt-and-pepper noise using neighborhood median filtering.",
        "parameters": [
            {"name": "kernel_size", "type": "int", "default": 3, "min": 3, "max": 15, "step": 2}
        ],
        "handler": lambda img, params: median_filter(
            img, kernel_size=_parse_int_param(params, "kernel_size", 3)
        ),
    },
    "sobel_edge_detection": {
        "label": "Edge Detection (Sobel)",
        "category": "edge",
        "requires_grayscale": True,
        "description": "Detect edges using horizontal and vertical 3x3 Sobel kernels.",
        "parameters": [],
        "handler": lambda img, params: sobel_edge_detection(img),
    },
    "laplacian_edge_detection": {
        "label": "Edge Detection (Laplacian)",
        "category": "edge",
        "requires_grayscale": True,
        "description": "Detect edges using a manual 4-neighborhood 3x3 Laplacian kernel.",
        "parameters": [],
        "handler": lambda img, params: laplacian_edge_detection(img),
    },
    "ideal_low_pass": {
        "label": "Ideal Low-Pass Filter (FFT)",
        "category": "frequency",
        "requires_grayscale": False,
        "description": "Blur image by keeping frequencies inside cutoff radius D0.",
        "parameters": [
            {"name": "cutoff", "type": "float", "default": 30.0, "min": 1.0, "max": 250.0}
        ],
        "handler": lambda img, params: ideal_low_pass(
            img, cutoff=_parse_float_param(params, "cutoff", 30.0)
        ),
    },
    "ideal_high_pass": {
        "label": "Ideal High-Pass Filter (FFT)",
        "category": "frequency",
        "requires_grayscale": False,
        "description": "Extract sharp edges/details by removing frequencies inside cutoff D0.",
        "parameters": [
            {"name": "cutoff", "type": "float", "default": 30.0, "min": 1.0, "max": 250.0}
        ],
        "handler": lambda img, params: ideal_high_pass(
            img, cutoff=_parse_float_param(params, "cutoff", 30.0)
        ),
    },
    "gaussian_low_pass": {
        "label": "Gaussian Low-Pass Filter (FFT)",
        "category": "frequency",
        "requires_grayscale": False,
        "description": "Smooth image smoothly in the frequency domain without ringing.",
        "parameters": [
            {"name": "cutoff", "type": "float", "default": 30.0, "min": 1.0, "max": 250.0}
        ],
        "handler": lambda img, params: gaussian_low_pass(
            img, cutoff=_parse_float_param(params, "cutoff", 30.0)
        ),
    },
    "gaussian_high_pass": {
        "label": "Gaussian High-Pass Filter (FFT)",
        "category": "frequency",
        "requires_grayscale": False,
        "description": "Highlight high-frequency details smoothly using a Gaussian mask.",
        "parameters": [
            {"name": "cutoff", "type": "float", "default": 30.0, "min": 1.0, "max": 250.0}
        ],
        "handler": lambda img, params: gaussian_high_pass(
            img, cutoff=_parse_float_param(params, "cutoff", 30.0)
        ),
    },
    "butterworth_low_pass": {
        "label": "Butterworth Low-Pass Filter (FFT)",
        "category": "frequency",
        "requires_grayscale": False,
        "description": "Smooth image with controllable cutoff D0 and Butterworth order n.",
        "parameters": [
            {"name": "cutoff", "type": "float", "default": 30.0, "min": 1.0, "max": 250.0},
            {"name": "order", "type": "int", "default": 2, "min": 1, "max": 10},
        ],
        "handler": lambda img, params: butterworth_low_pass(
            img,
            cutoff=_parse_float_param(params, "cutoff", 30.0),
            order=_parse_int_param(params, "order", 2),
        ),
    },
    "butterworth_high_pass": {
        "label": "Butterworth High-Pass Filter (FFT)",
        "category": "frequency",
        "requires_grayscale": False,
        "description": "Isolate high-frequency edges with controllable cutoff D0 and order n.",
        "parameters": [
            {"name": "cutoff", "type": "float", "default": 30.0, "min": 1.0, "max": 250.0},
            {"name": "order", "type": "int", "default": 2, "min": 1, "max": 10},
        ],
        "handler": lambda img, params: butterworth_high_pass(
            img,
            cutoff=_parse_float_param(params, "cutoff", 30.0),
            order=_parse_int_param(params, "order", 2),
        ),
    },
    "butterworth_high_pass_sharpening": {
        "label": "Sharpen (Butterworth High-Pass)",
        "category": "frequency",
        "requires_grayscale": False,
        "description": "Sharpen edges by boosting Butterworth high-frequency components.",
        "parameters": [
            {"name": "cutoff", "type": "float", "default": 30.0, "min": 1.0, "max": 250.0},
            {"name": "order", "type": "int", "default": 2, "min": 1, "max": 10},
            {"name": "strength", "type": "float", "default": 1.0, "min": 0.0, "max": 5.0},
        ],
        "handler": lambda img, params: butterworth_high_pass_sharpening(
            img,
            cutoff=_parse_float_param(params, "cutoff", 30.0),
            order=_parse_int_param(params, "order", 2),
            strength=_parse_float_param(params, "strength", 1.0),
        ),
    },
    "edge_based_segmentation": {
        "label": "Edge-Based Segmentation",
        "category": "segmentation",
        "requires_grayscale": True,
        "description": "Separate objects using Sobel gradient thresholding and hole filling.",
        "parameters": [
            {"name": "threshold", "type": "float", "default": 0.15, "min": 0.0, "max": 1.0, "step": 0.01}
        ],
        "handler": lambda img, params: edge_based_segmentation(
            img, threshold=_parse_float_param(params, "threshold", 0.15)
        ),
    },
    "knn_color_segmentation": {
        "label": "KNN Color Segmentation",
        "category": "segmentation",
        "requires_grayscale": False,
        "description": "Classify pixels into Red, Green, or Blue regions using KNN.",
        "parameters": [
            {"name": "k", "type": "int", "default": 3, "min": 1, "max": 6}
        ],
        "handler": lambda img, params: knn_color_segmentation(
            img, k=_parse_int_param(params, "k", 3)
        ),
    },
}

USER_GOALS = {
    "convert_grayscale": {
        "label": "Convert to Grayscale",
        "default_algorithm": "rgb_to_grayscale",
        "algorithms": ["rgb_to_grayscale"],
        "description": "Turn a color photo into a grayscale image.",
    },
    "binary": {
        "label": "Black & White (Binary)",
        "default_algorithm": "binary_threshold",
        "algorithms": ["binary_threshold"],
        "description": "Convert the image into pure black and white pixels.",
    },
    "adjust_brightness": {
        "label": "Brighter / Darker",
        "default_algorithm": "adjust_brightness",
        "algorithms": ["adjust_brightness"],
        "description": "Make the image brighter or darker.",
    },
    "improve_contrast": {
        "label": "Improve Contrast",
        "default_algorithm": "contrast_stretching",
        "algorithms": ["contrast_stretching", "histogram_equalization"],
        "description": "Make faded details clearer using stretching or equalization.",
    },
    "fix_exposure": {
        "label": "Fix Dark / Bright Image",
        "default_algorithm": "gamma_correction",
        "algorithms": ["gamma_correction"],
        "description": "Correct underexposed or overexposed images with gamma correction.",
    },
    "remove_noise": {
        "label": "Remove Noise",
        "default_algorithm": "median_filter",
        "algorithms": ["median_filter", "average_filter"],
        "description": "Clean salt-and-pepper speckles or grain from the image.",
    },
    "blur_smooth": {
        "label": "Blur / Smooth",
        "default_algorithm": "average_filter",
        "algorithms": ["average_filter", "gaussian_low_pass", "butterworth_low_pass"],
        "description": "Soften fine details using spatial or frequency smoothing.",
    },
    "detect_edges": {
        "label": "Detect Edges",
        "default_algorithm": "sobel_edge_detection",
        "algorithms": ["sobel_edge_detection", "laplacian_edge_detection"],
        "description": "Highlight object outlines and sharp intensity transitions.",
    },
    "sharpen": {
        "label": "Sharpen",
        "default_algorithm": "butterworth_high_pass_sharpening",
        "algorithms": ["butterworth_high_pass_sharpening"],
        "description": "Enhance crispness and fine details with Butterworth sharpening.",
    },
    "frequency_filters": {
        "label": "Frequency Filters",
        "default_algorithm": "ideal_low_pass",
        "algorithms": [
            "ideal_low_pass",
            "ideal_high_pass",
            "gaussian_low_pass",
            "gaussian_high_pass",
            "butterworth_low_pass",
            "butterworth_high_pass",
            "butterworth_high_pass_sharpening",
        ],
        "description": "Filter low or high spatial frequencies via 2D FFT.",
    },
    "separate_objects": {
        "label": "Separate Objects (Segmentation)",
        "default_algorithm": "edge_based_segmentation",
        "algorithms": ["edge_based_segmentation", "knn_color_segmentation"],
        "description": "Isolate objects by edge-based region filling or KNN color.",
    },
}


def get_available_algorithms():
    """Return metadata for all available algorithms."""
    return [
        {
            "name": name,
            "label": spec["label"],
            "category": spec["category"],
            "requires_grayscale": spec["requires_grayscale"],
            "description": spec["description"],
            "parameters": spec["parameters"],
        }
        for name, spec in ALGORITHMS.items()
    ]


def get_user_goals():
    """Return user-facing goal options mapped to backend algorithms."""
    return [
        {
            "name": name,
            "label": spec["label"],
            "default_algorithm": spec["default_algorithm"],
            "algorithms": spec["algorithms"],
            "description": spec["description"],
        }
        for name, spec in USER_GOALS.items()
    ]


def resolve_algorithm(algorithm_name=None, goal_name=None, params=None):
    """Resolve an explicit algorithm name or user goal into a valid algorithm key."""
    safe_params = params if isinstance(params, dict) else {}

    if algorithm_name:
        if algorithm_name not in ALGORITHMS:
            supported = ", ".join(ALGORITHMS.keys())
            raise ValueError(
                f"Unknown algorithm '{algorithm_name}'. Supported algorithms: {supported}."
            )
        if goal_name:
            if goal_name not in USER_GOALS:
                supported_goals = ", ".join(USER_GOALS.keys())
                raise ValueError(
                    f"Unknown goal '{goal_name}'. Supported goals: {supported_goals}."
                )
            if algorithm_name not in USER_GOALS[goal_name]["algorithms"]:
                raise ValueError(
                    f"Algorithm '{algorithm_name}' is not part of goal '{goal_name}'."
                )
        return algorithm_name

    if goal_name:
        if goal_name not in USER_GOALS:
            supported_goals = ", ".join(USER_GOALS.keys())
            raise ValueError(
                f"Unknown goal '{goal_name}'. Supported goals: {supported_goals}."
            )
        goal_spec = USER_GOALS[goal_name]
        variant = safe_params.get("variant")
        if variant:
            if variant not in goal_spec["algorithms"]:
                raise ValueError(
                    f"Variant '{variant}' is not valid for goal '{goal_name}'."
                )
            return variant
        return goal_spec["default_algorithm"]

    raise ValueError("Missing 'algorithm' or 'goal' parameter.")


def apply_algorithm(img, algorithm_name=None, params=None, goal_name=None):
    """Run an algorithm (selected directly or via user goal) on an image array."""
    safe_params = params if isinstance(params, dict) else {}
    resolved = resolve_algorithm(
        algorithm_name=algorithm_name,
        goal_name=goal_name,
        params=safe_params,
    )
    return ALGORITHMS[resolved]["handler"](img, safe_params)
