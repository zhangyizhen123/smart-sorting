"""Synthetic check of vision/scripts/calibrate_lens.py: render checkerboard views
through a known distorted pinhole camera, calibrate, and compare."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

K_TRUE = np.array([[520.0, 0, 322], [0, 520.0, 238], [0, 0, 1]])
DIST_TRUE = np.array([-0.18, 0.05, 0.001, -0.0005, 0.0])


def render_views(out_dir, n=14, seed=3, W=640, H=480):
    ppm, mx = 8, 20
    tex = np.full(((7 * 20 + 2 * mx) * ppm, (9 * 20 + 2 * mx) * ppm), 255, np.uint8)
    for i in range(9):
        for j in range(7):
            if (i + j) % 2 == 0:
                tex[(mx + j * 20) * ppm:(mx + j * 20 + 20) * ppm,
                    (mx + i * 20) * ppm:(mx + i * 20 + 20) * ppm] = 0
    uu, vv = np.meshgrid(np.arange(W), np.arange(H))
    pts = np.stack([uu.ravel(), vv.ravel()], 1).astype(np.float64).reshape(-1, 1, 2)
    rays = np.c_[cv2.undistortPoints(pts, K_TRUE, DIST_TRUE).reshape(-1, 2), np.ones(W * H)]
    rng = np.random.default_rng(seed)
    for k in range(n):
        R, _ = cv2.Rodrigues(rng.uniform([-0.6, -0.6, -0.5], [0.6, 0.6, 0.5]))
        t = np.array([rng.uniform(-90, 30), rng.uniform(-70, 10), rng.uniform(330, 450)])
        s = (R[:, 2] @ t) / (rays @ R[:, 2])
        B = (rays * s[:, None] - t) @ R
        mapx = ((B[:, 0] + mx + 20) * ppm).reshape(H, W).astype(np.float32)
        mapy = ((B[:, 1] + mx + 20) * ppm).reshape(H, W).astype(np.float32)
        img = cv2.remap(tex, mapx, mapy, cv2.INTER_LINEAR, borderValue=180)
        cv2.imwrite(str(Path(out_dir) / ("v%02d.jpg" % k)), cv2.GaussianBlur(img, (3, 3), 0.8))


@unittest.skipIf(cv2 is None, "OpenCV not installed")
class CalibrateLensTest(unittest.TestCase):
    def test_recovers_known_camera(self):
        import calibrate_lens
        with tempfile.TemporaryDirectory() as tmp:
            render_views(tmp)
            out = Path(tmp) / "intr.json"
            self.assertEqual(calibrate_lens.main([tmp, "--out", str(out)]), 0)
            data = json.loads(out.read_text(encoding="utf-8"))
        K = np.array(data["camera_matrix"])
        self.assertLess(data["rms_reprojection_px"], 0.6)
        self.assertLess(abs(K[0, 0] - 520) / 520, 0.02)
        self.assertLess(abs(K[0, 2] - 322), 6)
        self.assertLess(abs(K[1, 2] - 238), 6)
        self.assertTrue(all(e < 1.0 for e in data["per_image_px"].values()))
        # distortion: compare the undistorted position of an image corner, not raw k's
        corner = np.array([[[40.0, 40.0]]])
        est = cv2.undistortPoints(corner, K, np.array(data["dist_coeffs"]))
        true = cv2.undistortPoints(corner, K_TRUE, DIST_TRUE)
        self.assertLess(np.abs(est - true).max() * 520, 3.0)   # < 3 px near the image corner

    def test_too_few_photos(self):
        import calibrate_lens
        with tempfile.TemporaryDirectory() as tmp:
            render_views(tmp, n=4)
            self.assertEqual(calibrate_lens.main([tmp, "--out", str(Path(tmp) / "x.json")]), 1)


if __name__ == "__main__":
    unittest.main()
