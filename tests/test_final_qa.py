"""Final QA regression tests covering all 11 goals, variants, chaining, and WSGI."""

import base64
import io
import unittest

import numpy as np
from PIL import Image

from app import create_app
from wsgi import app as wsgi_app


def _make_png_bytes(mode="RGB", size=(20, 20)):
    """Create a PNG image in memory for end-to-end API testing."""
    w, h = size
    if mode == "L":
        arr = np.zeros((h, w), dtype=np.uint8)
        arr[4:16, 4:16] = 210
    else:
        arr = np.full((h, w, 3), [30, 40, 210], dtype=np.uint8)
        arr[4:16, 4:16] = [220, 40, 40]
    buf = io.BytesIO()
    Image.fromarray(arr, mode=mode).save(buf, format="PNG")
    buf.seek(0)
    return buf


def _data_url_to_bytes(data_url):
    """Extract raw PNG bytes from a base64 PNG data URL."""
    prefix = "data:image/png;base64,"
    assert data_url.startswith(prefix)
    return io.BytesIO(base64.b64decode(data_url[len(prefix) :]))


class TestFinalQA(unittest.TestCase):
    """End-to-end verification of all goals, variants, chaining, and limits."""

    def setUp(self):
        self.app = create_app()
        self.app.config["TESTING"] = True
        self.client = self.app.test_client()

    def test_all_11_goals_rgb_and_grayscale(self):
        goals = [g["name"] for g in self.client.get("/api/goals").get_json()["goals"]]
        self.assertEqual(len(goals), 11)

        for mode in ("RGB", "L"):
            for goal in goals:
                resp = self.client.post(
                    "/api/process",
                    data={
                        "image": (_make_png_bytes(mode=mode), f"sample_{mode}.png"),
                        "goal": goal,
                    },
                    content_type="multipart/form-data",
                )
                self.assertEqual(resp.status_code, 200, f"Failed {goal} on {mode}")
                payload = resp.get_json()
                self.assertTrue(payload["success"])
                self.assertEqual(payload["goal"], goal)
                self.assertEqual(payload["result"]["width"], 20)
                self.assertEqual(payload["result"]["height"], 20)

    def test_all_goal_variants_succeed(self):
        goals = self.client.get("/api/goals").get_json()["goals"]
        for goal in goals:
            for variant in goal["algorithms"]:
                resp = self.client.post(
                    "/api/process",
                    data={
                        "image": (_make_png_bytes(mode="RGB"), "variant.png"),
                        "goal": goal["name"],
                        "variant": variant,
                    },
                    content_type="multipart/form-data",
                )
                self.assertEqual(resp.status_code, 200, f"Failed {goal['name']}/{variant}")
                self.assertEqual(resp.get_json()["algorithm"], variant)

    def test_sequential_noise_and_filter_chaining(self):
        # Step 1: Inject salt & pepper noise
        r1 = self.client.post(
            "/api/noise",
            data={"image": (_make_png_bytes(mode="RGB"), "clean.png"), "amount": "0.08"},
            content_type="multipart/form-data",
        )
        self.assertEqual(r1.status_code, 200)
        noisy_bytes = _data_url_to_bytes(r1.get_json()["result"]["data_url"])

        # Step 2: Chain median filter onto noisy PNG
        r2 = self.client.post(
            "/api/process",
            data={
                "image": (noisy_bytes, "chained.png"),
                "goal": "remove_noise",
                "kernel_size": "3",
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(r2.status_code, 200)
        denoised_bytes = _data_url_to_bytes(r2.get_json()["result"]["data_url"])

        # Step 3: Chain sharpening onto denoised PNG
        r3 = self.client.post(
            "/api/process",
            data={
                "image": (denoised_bytes, "chained2.png"),
                "goal": "sharpen",
                "cutoff": "8",
                "order": "2",
                "strength": "1.2",
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(r3.status_code, 200)
        self.assertEqual(r3.get_json()["result"]["mode"], "RGB")

    def test_wsgi_app_and_payload_limit_handler(self):
        self.assertIsNotNone(wsgi_app)
        small_limit_app = create_app()
        small_limit_app.config["TESTING"] = True
        small_limit_app.config["MAX_CONTENT_LENGTH"] = 50
        client = small_limit_app.test_client()

        resp = client.post(
            "/api/process",
            data={"image": (_make_png_bytes(), "big.png"), "algorithm": "rgb_to_grayscale"},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 413)
        self.assertFalse(resp.get_json()["success"])


if __name__ == "__main__":
    unittest.main()
