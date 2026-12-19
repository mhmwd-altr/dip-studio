"""Integration tests for the Phase 1 Flask API endpoints."""

import base64
import io
import json
import unittest

import numpy as np
from PIL import Image

from app import create_app


def _make_image_bytes(mode="RGB", fmt="PNG", size=(16, 12)):
    """Create an in-memory PNG or JPG image buffer for upload tests."""
    if mode == "L":
        arr = np.linspace(20, 220, size[0] * size[1], dtype=np.uint8).reshape(
            size[1], size[0]
        )
    else:
        arr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
        arr[:, :, 0] = 200
        arr[:, :, 1] = 100
        arr[:, :, 2] = 50
    pil_img = Image.fromarray(arr, mode=mode)
    buf = io.BytesIO()
    pil_img.save(buf, format=fmt)
    buf.seek(0)
    return buf


def _decode_data_url(data_url):
    """Decode a PNG base64 data URL back into a PIL Image."""
    prefix = "data:image/png;base64,"
    assert data_url.startswith(prefix)
    raw = base64.b64decode(data_url[len(prefix) :])
    return Image.open(io.BytesIO(raw))


class TestFlaskAPI(unittest.TestCase):
    """Tests for health check, metadata, upload validation, and processing."""

    def setUp(self):
        self.app = create_app()
        self.app.config["TESTING"] = True
        self.client = self.app.test_client()

    def test_health_and_algorithms_endpoints(self):
        health = self.client.get("/api/health")
        self.assertEqual(health.status_code, 200)
        h_data = health.get_json()
        self.assertEqual(h_data["status"], "ok")
        self.assertEqual(h_data["phase"], 4)
        self.assertEqual(h_data["algorithms_count"], 19)
        self.assertEqual(h_data["goals_count"], 11)

        algs = self.client.get("/api/algorithms")
        self.assertEqual(algs.status_code, 200)
        a_data = algs.get_json()
        self.assertTrue(a_data["success"])
        self.assertEqual(len(a_data["algorithms"]), 19)

        goals = self.client.get("/api/goals")
        self.assertEqual(goals.status_code, 200)
        g_data = goals.get_json()
        self.assertTrue(g_data["success"])
        self.assertEqual(len(g_data["goals"]), 11)

        home = self.client.get("/")
        self.assertEqual(home.status_code, 200)

    def test_process_rgb_png_and_jpg_all_algorithms(self):
        expected_modes = {
            "rgb_to_grayscale": "L",
            "binary_threshold": "L",
            "adjust_brightness": "RGB",
            "contrast_stretching": "RGB",
            "histogram_equalization": "L",
            "gamma_correction": "RGB",
            "average_filter": "RGB",
            "median_filter": "RGB",
        }

        for alg, expected_mode in expected_modes.items():
            fmt, ext = ("JPEG", "jpg") if alg == "median_filter" else ("PNG", "png")
            img_buf = _make_image_bytes(mode="RGB", fmt=fmt, size=(16, 12))
            resp = self.client.post(
                "/api/process",
                data={
                    "image": (img_buf, f"sample.{ext}"),
                    "algorithm": alg,
                },
                content_type="multipart/form-data",
            )
            self.assertEqual(resp.status_code, 200, f"Failed for {alg}: {resp.get_json()}")
            payload = resp.get_json()
            self.assertTrue(payload["success"])
            self.assertEqual(payload["original"]["mode"], "RGB")
            self.assertEqual(payload["result"]["mode"], expected_mode)
            self.assertEqual(payload["result"]["width"], 16)
            self.assertEqual(payload["result"]["height"], 12)

            decoded = _decode_data_url(payload["result"]["data_url"])
            self.assertEqual(decoded.size, (16, 12))

    def test_process_grayscale_and_custom_params(self):
        img_buf = _make_image_bytes(mode="L", fmt="PNG", size=(10, 10))
        resp = self.client.post(
            "/api/process",
            data={
                "image": (img_buf, "gray.png"),
                "algorithm": "median_filter",
                "params": json.dumps({"kernel_size": 5}),
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 200)
        payload = resp.get_json()
        self.assertEqual(payload["original"]["mode"], "L")
        self.assertEqual(payload["result"]["mode"], "L")

        # Direct form field parameter should also work
        img_buf2 = _make_image_bytes(mode="L", fmt="PNG", size=(10, 10))
        resp2 = self.client.post(
            "/api/process",
            data={
                "image": (img_buf2, "gray.png"),
                "algorithm": "binary_threshold",
                "threshold": "100",
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(resp2.status_code, 200)

    def test_upload_and_parameter_validation_errors(self):
        # Missing file
        r1 = self.client.post("/api/process", data={"algorithm": "rgb_to_grayscale"})
        self.assertEqual(r1.status_code, 400)

        # Unsupported extension
        r2 = self.client.post(
            "/api/process",
            data={
                "image": (io.BytesIO(b"hello"), "notes.txt"),
                "algorithm": "rgb_to_grayscale",
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(r2.status_code, 400)

        # Fake PNG bytes
        r3 = self.client.post(
            "/api/process",
            data={
                "image": (io.BytesIO(b"not a real png"), "fake.png"),
                "algorithm": "rgb_to_grayscale",
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(r3.status_code, 400)

        # Unknown algorithm
        r4 = self.client.post(
            "/api/process",
            data={
                "image": (_make_image_bytes(), "valid.png"),
                "algorithm": "sobel_not_in_phase1",
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(r4.status_code, 400)

        # Invalid kernel_size
        r5 = self.client.post(
            "/api/process",
            data={
                "image": (_make_image_bytes(), "valid.png"),
                "algorithm": "average_filter",
                "params": json.dumps({"kernel_size": 4}),
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(r5.status_code, 400)


if __name__ == "__main__":
    unittest.main()
