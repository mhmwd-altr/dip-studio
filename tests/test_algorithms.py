"""Unit tests for Phase 1 image processing algorithms."""

import unittest

import numpy as np

from dip import (
    adjust_brightness,
    apply_algorithm,
    average_filter,
    binary_threshold,
    contrast_stretching,
    gamma_correction,
    histogram_equalization,
    median_filter,
    rgb_to_grayscale,
)


class TestBasicOperations(unittest.TestCase):
    """Tests for basic image operations."""

    def test_rgb_to_grayscale_formula_and_immutability(self):
        rgb = np.array(
            [
                [[255, 0, 0], [0, 255, 0]],
                [[0, 0, 255], [100, 150, 200]],
            ],
            dtype=np.uint8,
        )
        snapshot = rgb.copy()

        gray = rgb_to_grayscale(rgb)

        self.assertTrue(np.array_equal(rgb, snapshot))
        self.assertEqual(gray.shape, (2, 2))
        self.assertEqual(gray.dtype, np.uint8)
        self.assertEqual(gray[0, 0], int(0.299 * 255))
        self.assertEqual(gray[0, 1], int(0.587 * 255))
        self.assertEqual(gray[1, 0], int(0.114 * 255))
        self.assertEqual(gray[1, 1], int(0.299 * 100 + 0.587 * 150 + 0.114 * 200))

    def test_rgb_to_grayscale_accepts_grayscale_input(self):
        gray_in = np.array([[10, 20], [30, 40]], dtype=np.uint8)
        gray_out = rgb_to_grayscale(gray_in)
        self.assertEqual(gray_out.shape, (2, 2))
        self.assertTrue(np.array_equal(gray_in, gray_out))
        self.assertIsNot(gray_in, gray_out)

    def test_binary_threshold_grayscale_and_rgb(self):
        gray = np.array([[0, 127], [128, 255]], dtype=np.uint8)
        snapshot = gray.copy()
        binary = binary_threshold(gray)

        self.assertTrue(np.array_equal(gray, snapshot))
        self.assertEqual(binary.shape, (2, 2))
        np.testing.assert_array_equal(binary, np.array([[0, 0], [255, 255]], dtype=np.uint8))

        # RGB input should automatically convert to grayscale before thresholding
        rgb = np.array([[[250, 250, 250], [10, 10, 10]]], dtype=np.uint8)
        rgb_binary = binary_threshold(rgb, threshold=100)
        self.assertEqual(rgb_binary.shape, (1, 2))
        np.testing.assert_array_equal(rgb_binary, np.array([[255, 0]], dtype=np.uint8))

        with self.assertRaises(ValueError):
            binary_threshold(gray, threshold=256)

    def test_adjust_brightness_clipping_and_channels(self):
        rgb = np.array([[[10, 200, 250], [0, 100, 255]]], dtype=np.uint8)
        snapshot = rgb.copy()

        bright = adjust_brightness(rgb, bias=50)
        dark = adjust_brightness(rgb, bias=-50)

        self.assertTrue(np.array_equal(rgb, snapshot))
        self.assertEqual(bright.shape, rgb.shape)
        np.testing.assert_array_equal(
            bright, np.array([[[60, 250, 255], [50, 150, 255]]], dtype=np.uint8)
        )
        np.testing.assert_array_equal(
            dark, np.array([[[0, 150, 200], [0, 50, 205]]], dtype=np.uint8)
        )

        gray = np.array([[20, 240]], dtype=np.uint8)
        self.assertEqual(adjust_brightness(gray, bias=30).shape, (1, 2))

    def test_contrast_stretching_grayscale_rgb_and_constant(self):
        gray = np.array([[50, 100], [100, 150]], dtype=np.uint8)
        stretched = contrast_stretching(gray)
        self.assertEqual(stretched.shape, (2, 2))
        self.assertEqual(stretched.min(), 0)
        self.assertEqual(stretched.max(), 255)
        self.assertEqual(stretched[0, 1], 127)

        rgb = np.array(
            [
                [[20, 100, 200], [120, 200, 200]],
            ],
            dtype=np.uint8,
        )
        rgb_stretched = contrast_stretching(rgb)
        self.assertEqual(rgb_stretched.shape, rgb.shape)
        # Channel 0 stretched from [20, 120] -> [0, 255]; Channel 2 constant -> unchanged
        self.assertEqual(rgb_stretched[0, 0, 0], 0)
        self.assertEqual(rgb_stretched[0, 1, 0], 255)
        self.assertEqual(rgb_stretched[0, 0, 2], 200)

    def test_histogram_equalization_expands_dynamic_range(self):
        low_contrast = np.array(
            [
                [100, 100, 110, 110],
                [120, 120, 130, 130],
            ],
            dtype=np.uint8,
        )
        snapshot = low_contrast.copy()
        eq = histogram_equalization(low_contrast)

        self.assertTrue(np.array_equal(low_contrast, snapshot))
        self.assertEqual(eq.shape, low_contrast.shape)
        self.assertEqual(eq.min(), 0)
        self.assertEqual(eq.max(), 255)

        # Constant image should remain constant
        constant = np.full((4, 4), 77, dtype=np.uint8)
        np.testing.assert_array_equal(histogram_equalization(constant), constant)

        # RGB input automatically converts to grayscale
        rgb = np.stack([low_contrast, low_contrast, low_contrast], axis=-1)
        eq_rgb = histogram_equalization(rgb)
        self.assertEqual(eq_rgb.shape, low_contrast.shape)

    def test_gamma_correction_brightens_and_darkens(self):
        gray = np.array([[0, 128, 255]], dtype=np.uint8)
        brightened = gamma_correction(gray, gamma=0.5)
        darkened = gamma_correction(gray, gamma=2.0)

        self.assertEqual(brightened.shape, gray.shape)
        self.assertGreater(brightened[0, 1], gray[0, 1])
        self.assertLess(darkened[0, 1], gray[0, 1])
        self.assertEqual(brightened[0, 0], 0)
        self.assertEqual(brightened[0, 2], 255)

        rgb = np.stack([gray, gray, gray], axis=-1)
        self.assertEqual(gamma_correction(rgb, gamma=0.8).shape, rgb.shape)

        with self.assertRaises(ValueError):
            gamma_correction(gray, gamma=0)


class TestSpatialFilters(unittest.TestCase):
    """Tests for spatial filtering operations and boundary handling."""

    def test_average_filter_boundaries_and_smoothing(self):
        # Uniform image must stay exact everywhere, including borders/corners
        constant = np.full((6, 6, 3), 120, dtype=np.uint8)
        snapshot = constant.copy()
        out_3 = average_filter(constant, kernel_size=3)
        out_5 = average_filter(constant, kernel_size=5)

        self.assertTrue(np.array_equal(constant, snapshot))
        self.assertEqual(out_3.shape, constant.shape)
        self.assertEqual(out_5.shape, constant.shape)
        np.testing.assert_array_equal(out_3, constant)
        np.testing.assert_array_equal(out_5, constant)

        # Impulse in center of 3x3 zero array -> center becomes round(90/9) = 10
        impulse = np.zeros((3, 3), dtype=np.uint8)
        impulse[1, 1] = 90
        smoothed = average_filter(impulse, kernel_size=3)
        self.assertEqual(smoothed.shape, (3, 3))
        self.assertEqual(smoothed[1, 1], 10)

    def test_median_filter_removes_salt_and_pepper_and_preserves_rgb(self):
        clean_rgb = np.full((7, 7, 3), 80, dtype=np.uint8)
        noisy_rgb = clean_rgb.copy()
        noisy_rgb[3, 3] = [255, 0, 255]  # Salt & pepper spike in center
        noisy_rgb[0, 0] = [255, 255, 255]  # Spike at corner boundary

        snapshot = noisy_rgb.copy()
        filtered_3 = median_filter(noisy_rgb, kernel_size=3)
        filtered_5 = median_filter(noisy_rgb, kernel_size=5)

        self.assertTrue(np.array_equal(noisy_rgb, snapshot))
        self.assertEqual(filtered_3.shape, noisy_rgb.shape)
        self.assertEqual(filtered_5.shape, noisy_rgb.shape)
        np.testing.assert_array_equal(filtered_3[3, 3], np.array([80, 80, 80], dtype=np.uint8))
        np.testing.assert_array_equal(filtered_5[3, 3], np.array([80, 80, 80], dtype=np.uint8))
        # Boundary corner with edge replication: 4 copies of 255, 5 copies of 80 -> median is 80
        np.testing.assert_array_equal(filtered_3[0, 0], np.array([80, 80, 80], dtype=np.uint8))

    def test_spatial_filters_validate_kernel_size_and_small_images(self):
        tiny = np.array([[42]], dtype=np.uint8)
        self.assertEqual(average_filter(tiny, kernel_size=3)[0, 0], 42)
        self.assertEqual(median_filter(tiny, kernel_size=3)[0, 0], 42)

        for bad_size in (1, 2, 4, 17):
            with self.assertRaises(ValueError):
                average_filter(tiny, kernel_size=bad_size)
            with self.assertRaises(ValueError):
                median_filter(tiny, kernel_size=bad_size)


class TestProcessorDispatcher(unittest.TestCase):
    """Tests for the unified algorithm dispatcher."""

    def test_apply_algorithm_supports_all_phase1_algorithms(self):
        rgb = np.random.default_rng(42).integers(0, 256, size=(12, 16, 3), dtype=np.uint8)
        for name in (
            "rgb_to_grayscale",
            "binary_threshold",
            "adjust_brightness",
            "contrast_stretching",
            "histogram_equalization",
            "gamma_correction",
            "average_filter",
            "median_filter",
        ):
            out = apply_algorithm(rgb, name)
            self.assertEqual(out.dtype, np.uint8)
            self.assertEqual(out.shape[:2], (12, 16))

        with self.assertRaises(ValueError):
            apply_algorithm(rgb, "nonexistent_filter")


if __name__ == "__main__":
    unittest.main()
