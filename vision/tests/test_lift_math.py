"""calib_points/lift_math.py: pure-Python lift fit must agree with scripts/lift_kinematics.py."""

import importlib
import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class LiftMathTest(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, str(ROOT / "maixcam/apps/calib_points"))
        sys.path.insert(0, str(ROOT / "scripts"))
        self.lm = importlib.import_module("lift_math")
        self.lk = importlib.import_module("lift_kinematics")

    def tearDown(self):
        sys.path.remove(str(ROOT / "maixcam/apps/calib_points"))
        sys.path.remove(str(ROOT / "scripts"))

    def test_same_geometry_as_desktop_script(self):
        for name in ("L1", "L2", "A", "B", "BETA_SAFE"):
            self.assertEqual(getattr(self.lm, name), getattr(self.lk, name), name)
        for beta in (0, 3, 20, 42):
            self.assertAlmostEqual(self.lm.height(beta), self.lk.height(beta), places=9)

    def test_recovers_truth_both_directions_with_noise(self):
        rnd = random.Random(1)
        for truth, us in (((150.0, 18.0, 0.1), (1380, 1480, 1580, 1680, 1730)),
                          ((140.0, 25.0, -0.09), (1300, 1400, 1500, 1600, 1700))):
            pts = [(u, self.lk.model(truth, u) + rnd.uniform(-0.4, 0.4)) for u in us]
            s = self.lm.summarise(pts)
            self.assertTrue(s["ok"], s)
            self.assertLess(s["rms_mm"], 0.6)
            self.assertAlmostEqual(s["beta0_deg"], truth[1], delta=1.5)
            self.assertAlmostEqual(s["k_deg_per_us"], truth[2], delta=0.01)
            # safe range keeps beta inside 3..42 deg
            for u in (s["us_safe_min"], s["us_safe_max"]):
                b = truth[1] + truth[2] * (u - 1500)
                self.assertGreater(b, 3.0 - 1.5)
                self.assertLess(b, 42.0 + 1.5)
            for u, mm in s["table"]:
                self.assertAlmostEqual(mm, self.lk.model(truth, u), delta=1.5)

    def test_bad_measurements_are_flagged(self):
        pts = [(1400, 10.0), (1450, 60.0), (1500, 5.0), (1550, 70.0), (1600, 0.0)]
        self.assertFalse(self.lm.summarise(pts)["ok"])
        with self.assertRaises(ValueError):
            self.lm.fit(pts[:3])


if __name__ == "__main__":
    unittest.main()
