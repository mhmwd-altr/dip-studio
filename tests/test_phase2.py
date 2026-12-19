"""Unit and API integration tests for Phase 2 DIP algorithms and user goals."""

import io
import json
import unittest

import numpy as np
from PIL import Image

from app import create_app
from dip import (
    apply_algorithm,
    butterworth_high_pass,
    butterworth_high_pass_sharpening,
    butterworth_low_pass,
    edge_based_segmentation,
    gaussian_high_pass,
    gaussian_low_pass,
    ideal_high_pass,
    ideal_low_pass,
    knn_color_segmentation,
    laplacian_edge_detection,
    sobel_edge_detection,
)


def _make_test_upload(mode="RGB", fmt="PNG", size=(24, 24)):
    """Generate an in-memory image file with sharp regions for Phase 2 API tests."""
    w, h = size
    if mode == "L":
        arr = np.zeros((h, w), dtype=np.uint8)
        arr[6:18, 6:18] = 220
    else:
        arr = np.zeros((h, w, 3), dtype=np.uint8)
        arr[:, : w // 3] = [240, 15, 15]
        arr[:, w // 3 : 2 * w // 3] = [15, 240, 15]
        arr[:, 2 * w // 3 :] = [15, 15, 240]
    buf = io.BytesIO()
    Image.fromarray(arr, mode=mode).save(buf, format=fmt)
    buf.seek(0)
    return buf


class TestEdgeDetection(unittest.TestCase):
    """Tests for Sobel and Laplacian edge detection."""

    def test_sobel_vertical_and_horizontal_step_edges(self):
        vertical_step = np.zeros((10, 10), dtype=np.uint8)
        vertical_step[:, 5:] = 200
        snapshot = vertical_step.copy()

        edges_v = sobel_edge_detection(vertical_step)
        self.assertTrue(np.array_equal(vertical_step, snapshot))
        self.assertEqual(edges_v.shape, (10, 10))
        self.assertEqual(edges_v.dtype, np.uint8)
        self.assertEqual(edges_v[5, 0], 0)
        self.assertGreater(edges_v[5, 4], 200)
        self.assertGreater(edges_v[5, 5], 200)

        horizontal_step = np.zeros((10, 10), dtype=np.uint8)
        horizontal_step[5:, :] = 200
        edges_h = sobel_edge_detection(horizontal_step)
        self.assertGreater(edges_h[4, 5], 200)

    def test_laplacian_edge_detection_impulse_and_rgb(self):
        img = np.zeros((9, 9, 3), dtype=np.uint8)
        img[4, 4] = [255, 255, 255]
        snapshot = img.copy()

        edges = laplacian_edge_detection(img)
        self.assertTrue(np.array_equal(img, snapshot))
        self.assertEqual(edges.shape, (9, 9))
        self.assertEqual(edges.dtype, np.uint8)
        self.assertEqual(edges[4, 4], 255)
        self.assertEqual(edges[0, 0], 0)

    def test_edge_detectors_handle_constant_image_safely(self):
        constant = np.full((8, 8), 100, dtype=np.uint8)
        np.testing.assert_array_equal(sobel_edge_detection(constant), np.zeros((8, 8), dtype=np.uint8))
        np.testing.assert_array_equal(laplacian_edge_detection(constant), np.zeros((8, 8), dtype=np.uint8))


class TestFrequencyFilters(unittest.TestCase):
    """Tests for all 7 NumPy FFT frequency domain filters."""

    def test_low_and_high_pass_dc_behavior_and_shapes(self):
        constant_gray = np.full((16, 16), 120, dtype=np.uint8)
        constant_rgb = np.full((16, 16, 3), 120, dtype=np.uint8)

        for fn in (ideal_low_pass, gaussian_low_pass, butterworth_low_pass):
            out_g = fn(constant_gray, cutoff=10)
            out_c = fn(constant_rgb, cutoff=10)
            self.assertEqual(out_g.shape, (16, 16))
            self.assertEqual(out_c.shape, (16, 16, 3))
            self.assertEqual(out_g.dtype, np.uint8)
            np.testing.assert_array_equal(out_g, constant_gray)

        for fn in (ideal_high_pass, gaussian_high_pass, butterworth_high_pass):
            out_g = fn(constant_gray, cutoff=10)
            out_c = fn(constant_rgb, cutoff=10)
            self.assertEqual(out_g.shape, (16, 16))
            self.assertEqual(out_c.shape, (16, 16, 3))
            np.testing.assert_array_equal(out_g, np.zeros((16, 16), dtype=np.uint8))

    def test_butterworth_high_pass_sharpening_preserves_dc_and_enhances_edge(self):
        step = np.full((24, 24), 80, dtype=np.uint8)
        step[:, 12:] = 160
        snapshot = step.copy()

        sharpened = butterworth_high_pass_sharpening(step, cutoff=4, order=2, strength=1.0)
        self.assertTrue(np.array_equal(step, snapshot))
        self.assertEqual(sharpened.shape, (24, 24))
        self.assertEqual(sharpened.dtype, np.uint8)
        # Edge contrast across the step should increase compared to original (160 - 80 = 80)
        self.assertGreater(int(sharpened[12, 12]) - int(sharpened[12, 11]), 80)

        rgb_step = np.stack([step, step, step], axis=-1)
        self.assertEqual(
            butterworth_high_pass_sharpening(rgb_step, cutoff=4, order=2, strength=1.0).shape,
            rgb_step.shape,
        )

    def test_frequency_filter_parameter_validation(self):
        img = np.zeros((12, 12), dtype=np.uint8)
        with self.assertRaises(ValueError):
            ideal_low_pass(img, cutoff=0)
        with self.assertRaises(ValueError):
            gaussian_high_pass(img, cutoff=-5)
        with self.assertRaises(ValueError):
            butterworth_low_pass(img, cutoff=10, order=0)
        with self.assertRaises(ValueError):
            butterworth_high_pass_sharpening(img, cutoff=10, order=2, strength=-1)


class TestSegmentation(unittest.TestCase):
    """Tests for edge-based segmentation and KNN color segmentation."""

    def test_edge_based_segmentation_fills_closed_object(self):
        scene = np.zeros((32, 32, 3), dtype=np.uint8)
        scene[8:24, 8:24] = [240, 240, 240]
        snapshot = scene.copy()

        mask = edge_based_segmentation(scene, threshold=0.15)
        self.assertTrue(np.array_equal(scene, snapshot))
        self.assertEqual(mask.shape, (32, 32))
        self.assertEqual(mask.dtype, np.uint8)
        self.assertEqual(mask[16, 16], 255)  # Interior filled
        self.assertEqual(mask[1, 1], 0)      # Outside background remains 0

        with self.assertRaises(ValueError):
            edge_based_segmentation(scene, threshold=1.5)

    def test_knn_color_segmentation_reconstructs_regions(self):
        rgb = np.zeros((9, 12, 3), dtype=np.uint8)
        rgb[:, :4] = [250, 10, 10]   # Red region
        rgb[:, 4:8] = [10, 250, 10]  # Green region
        rgb[:, 8:] = [10, 10, 250]   # Blue region
        snapshot = rgb.copy()

        segmented = knn_color_segmentation(rgb, k=3)
        self.assertTrue(np.array_equal(rgb, snapshot))
        self.assertEqual(segmented.shape, rgb.shape)
        self.assertEqual(segmented.dtype, np.uint8)
        # All 3 regions should receive distinct class colors
        c_red = tuple(segmented[4, 2])
        c_green = tuple(segmented[4, 6])
        c_blue = tuple(segmented[4, 10])
        self.assertEqual(len({c_red, c_green, c_blue}), 3)

        # Grayscale input is also accepted safely
        gray = np.full((6, 6), 128, dtype=np.uint8)
        self.assertEqual(knn_color_segmentation(gray, k=3).shape, (6, 6, 3))

        with self.assertRaises(ValueError):
            knn_color_segmentation(rgb, k=0)
        with self.assertRaises(ValueError):
            knn_color_segmentation(rgb, k=7)


class TestGoalsAndPhase2API(unittest.TestCase):
    """Integration tests for Phase 2 algorithms and user goal mapping."""

    def setUp(self):
        self.app = create_app()
        self.app.config["TESTING"] = True
        self.client = self.app.test_client()

    def test_process_all_phase2_algorithms_via_api(self):
        phase2_cases = [
            ("sobel_edge_detection", "L", {}),
            ("laplacian_edge_detection", "L", {}),
            ("ideal_low_pass", "RGB", {"cutoff": 10}),
            ("ideal_high_pass", "RGB", {"cutoff": 10}),
            ("gaussian_low_pass", "RGB", {"cutoff": 10}),
            ("gaussian_high_pass", "RGB", {"cutoff": 10}),
            ("butterworth_low_pass", "RGB", {"cutoff": 10, "order": 2}),
            ("butterworth_high_pass", "RGB", {"cutoff": 10, "order": 2}),
            ("butterworth_high_pass_sharpening", "RGB", {"cutoff": 10, "order": 2, "strength": 1.2}),
            ("edge_based_segmentation", "L", {"threshold": 0.15}),
            ("knn_color_segmentation", "RGB", {"k": 3}),
        ]

        for alg, expected_mode, params in phase2_cases:
            fmt, ext = ("JPEG", "jpg") if alg == "sobel_edge_detection" else ("PNG", "png")
            resp = self.client.post(
                "/api/process",
                data={
                    "image": (_make_test_upload(mode="RGB", fmt=fmt), f"img.{ext}"),
                    "algorithm": alg,
                    "params": json.dumps(params),
                },
                content_type="multipart/form-data",
            )
            self.assertEqual(resp.status_code, 200, f"Failed for {alg}: {resp.get_json()}")
            payload = resp.get_json()
            self.assertTrue(payload["success"])
            self.assertEqual(payload["algorithm"], alg)
            self.assertEqual(payload["result"]["mode"], expected_mode)
            self.assertEqual(payload["result"]["width"], 24)
            self.assertEqual(payload["result"]["height"], 24)

    def test_goal_based_processing_and_validation(self):
        # Default goal resolution: detect_edges -> sobel_edge_detection
        resp1 = self.client.post(
            "/api/process",
            data={
                "image": (_make_test_upload(mode="L"), "gray.png"),
                "goal": "detect_edges",
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(resp1.status_code, 200)
        d1 = resp1.get_json()
        self.assertEqual(d1["goal"], "detect_edges")
        self.assertEqual(d1["algorithm"], "sobel_edge_detection")

        # Goal + variant selection
        resp2 = self.client.post(
            "/api/process",
            data={
                "image": (_make_test_upload(mode="RGB"), "color.png"),
                "goal": "separate_objects",
                "variant": "knn_color_segmentation",
                "k": "3",
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(resp2.status_code, 200)
        d2 = resp2.get_json()
        self.assertEqual(d2["goal"], "separate_objects")
        self.assertEqual(d2["algorithm"], "knn_color_segmentation")

        # Unknown goal -> 400
        resp3 = self.client.post(
            "/api/process",
            data={
                "image": (_make_test_upload(mode="RGB"), "color.png"),
                "goal": "unknown_goal",
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(resp3.status_code, 400)

        # Mismatched goal + algorithm -> 400
        resp4 = self.client.post(
            "/api/process",
            data={
                "image": (_make_test_upload(mode="RGB"), "color.png"),
                "goal": "detect_edges",
                "algorithm": "median_filter",
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(resp4.status_code, 400)

        # Direct Python apply_algorithm via goal
        arr = np.zeros((16, 16), dtype=np.uint8)
        out = apply_algorithm(arr, goal_name="sharpen")
        self.assertEqual(out.shape, (16, 16))

    def test_salt_and_pepper_noise_endpoint(self):
        resp = self.client.post(
            "/api/noise",
            data={
                "image": (_make_test_upload(mode="RGB", fmt="PNG"), "clean.png"),
                "amount": "0.08",
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 200)
        payload = resp.get_json()
        self.assertTrue(payload["success"])
        self.assertEqual(payload["algorithm"], "salt_and_pepper_noise")

        bad = self.client.post(
            "/api/noise",
            data={
                "image": (_make_test_upload(mode="L", fmt="PNG"), "clean.png"),
                "amount": "0.9",
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(bad.status_code, 400)


if __name__ == "__main__":
    unittest.main()
