"""Tests for the MaixCAM pixel -> gantry calibration math (maixcam/apps/calib_points)."""

import math
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "maixcam" / "apps" / "calib_points"))

import calib_math as cm  # noqa: E402

# A realistic oblique-camera homography: tray-plane gantry mm -> 640x480 pixel.
TRUTH_MM_TO_PX = (2.1, 0.35, 120.0, -0.05, 1.2, 60.0, 0.0002, 0.0021, 1.0)


def mm_to_px(p):
    return cm.project(TRUTH_MM_TO_PX, p)


def grid(nx=3, ny=3, x0=20.0, x1=170.0, y0=-40.0, y1=80.0):
    return [(x0 + (x1 - x0) * i / (nx - 1), y0 + (y1 - y0) * j / (ny - 1))
            for j in range(ny) for i in range(nx)]


class FitTests(unittest.TestCase):
    def test_exact_points_recover_mapping(self):
        mm = grid()
        px = [mm_to_px(p) for p in mm]
        h = cm.fit_homography(px, mm)
        for p, m in zip(px, mm):
            x, y = cm.project(h, p)
            self.assertAlmostEqual(x, m[0], places=6)
            self.assertAlmostEqual(y, m[1], places=6)
        # an unseen point is also mapped correctly
        q = (95.0, 12.5)
        x, y = cm.project(h, mm_to_px(q))
        self.assertAlmostEqual(x, q[0], places=5)
        self.assertAlmostEqual(y, q[1], places=5)

    def test_four_points_minimum(self):
        mm = [(20, -40), (170, -40), (170, 80), (20, 80)]
        px = [mm_to_px(p) for p in mm]
        h = cm.fit_homography(px, mm)
        x, y = cm.project(h, mm_to_px((60, 10)))
        self.assertAlmostEqual(x, 60, places=5)
        self.assertAlmostEqual(y, 10, places=5)
        with self.assertRaises(ValueError):
            cm.fit_homography(px[:3], mm[:3])

    def test_collinear_points_rejected(self):
        mm = [(10.0 * k, 5.0 * k) for k in range(5)]
        px = [mm_to_px(p) for p in mm]
        with self.assertRaises(ValueError):
            cm.fit_homography(px, mm)

    def test_mismatched_lengths_rejected(self):
        with self.assertRaises(ValueError):
            cm.fit_homography([(0, 0)] * 5, [(0, 0)] * 4)

    def test_noise_reported_by_leave_one_out(self):
        rng = random.Random(7)
        mm = grid()
        px = [mm_to_px(p) for p in mm]
        noisy = [(x + rng.gauss(0, 0.8), y + rng.gauss(0, 0.8)) for x, y in px]
        s = cm.summarise(noisy, mm)
        self.assertEqual(s["points"], 9)
        self.assertEqual(len(s["loo_mm"]), 9)
        # ~0.8 px noise at ~2 px/mm -> sub-mm, LOO must be >= fit residual
        self.assertLess(s["loo_rms_mm"], 2.0)
        self.assertGreaterEqual(s["loo_rms_mm"], s["fit_rms_mm"])

    def test_one_bad_point_stands_out(self):
        mm = grid()
        px = [mm_to_px(p) for p in mm]
        px[4] = (px[4][0] + 25.0, px[4][1])  # wrong tap on the centre dot
        loo = cm.leave_one_out_mm(px, mm)
        self.assertEqual(max(range(9), key=lambda k: loo[k]), 4)

    def test_leave_one_out_needs_six(self):
        mm = grid(2, 2) + [(95.0, 20.0)]
        px = [mm_to_px(p) for p in mm]
        self.assertEqual(cm.leave_one_out_mm(px, mm), [])
        self.assertIsNone(cm.summarise(px, mm)["loo_rms_mm"])


class RefineDotTests(unittest.TestCase):
    def image_with_dot(self, w, h, cx, cy, r, bg=200, fg=30):
        return [fg if math.hypot(x - cx, y - cy) <= r else bg for y in range(h) for x in range(w)]

    def test_refines_to_centroid(self):
        img = self.image_with_dot(80, 60, 41.0, 27.0, 5)
        x, y, n = cm.refine_dot(img, 80, 60, 36, 31, radius=15)
        self.assertAlmostEqual(x, 41.0, delta=0.3)
        self.assertAlmostEqual(y, 27.0, delta=0.3)
        self.assertGreater(n, 50)

    def test_flat_window_returns_none(self):
        img = [128] * (40 * 40)
        self.assertIsNone(cm.refine_dot(img, 40, 40, 20, 20))

    def test_tap_far_from_dot_returns_none(self):
        img = self.image_with_dot(120, 80, 100.0, 60.0, 4)
        self.assertIsNone(cm.refine_dot(img, 120, 80, 15, 15, radius=10))

    def test_dark_edge_next_to_dot_does_not_pull_centre(self):
        # 11-30：板上 refine 把窗口里所有暗像素取平均，托盘边/阴影把中心拉偏 10-25 px
        w, h = 120, 100
        img = self.image_with_dot(w, h, 50.0, 40.0, 6)
        for y in range(62, 75):
            for x in range(40, 120):
                img[y * w + x] = 20
        x, y, _ = cm.refine_dot(img, w, h, 58, 48, radius=24)
        self.assertAlmostEqual(x, 50.0, delta=0.5)
        self.assertAlmostEqual(y, 40.0, delta=0.5)

    def test_clamps_at_image_border(self):
        img = self.image_with_dot(50, 50, 2.0, 2.0, 3)
        res = cm.refine_dot(img, 50, 50, 0, 0, radius=10)
        self.assertIsNotNone(res)


if __name__ == "__main__":
    unittest.main()
