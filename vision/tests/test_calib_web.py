"""calib_web 的操作逻辑（web_ops）：用假 STM32 走一遍标定，并检查和 calib_points 一样的保护。"""

import filecmp
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

APPS = Path(__file__).resolve().parents[2] / "maixcam" / "apps"
sys.path.insert(0, str(APPS / "calib_web"))

import web_ops as wo  # noqa: E402
from stm32_link import Stm32Link  # noqa: E402

T = (2.1, 0.35, 120.0, -0.05, 1.2, 60.0, 0.0002, 0.0021, 1.0)


def mm_to_px(x, y):
    w = T[6] * x + T[7] * y + T[8]
    return ((T[0] * x + T[1] * y + T[2]) / w, (T[3] * x + T[4] * y + T[5]) / w)


class Clock:
    def __init__(self):
        self.t = 0

    def now(self):
        return self.t

    def sleep(self, ms):
        self.t += ms


class FakeStm32:
    def __init__(self):
        self.x10 = self.y10 = 0
        self.sent = []
        self.link = None

    def read(self, n):
        return b""

    def write(self, data):
        line = data.decode().strip()
        self.sent.append(line)
        r = "OK"
        if line == "PS":
            r = "POS,%d,%d,0" % (self.x10, self.y10)
        elif line == "SQ":
            r = "SV,0,1500,0"
        elif line.startswith("GX,"):
            _, x, y = line.split(",")
            self.x10, self.y10, r = int(x), int(y), "DONE"
        elif line.startswith(("JX", "JY")):
            d = int(line[2:])
            if line[1] == "X":
                self.x10 += d
            else:
                self.y10 += d
            r = "DONE"
        self.link.feed((r + "\n").encode())


class FakePhoto:
    def __init__(self, dots):
        self.dots = dots

    def save(self, path):
        Path(path).write_bytes(b"jpg")

    def gray(self, x0, y0, w, h):
        return bytes(30 if any(math.hypot(x + x0 - a, y + y0 - b) <= 5 for a, b in self.dots) else 210
                     for y in range(h) for x in range(w))


class WebOpsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.clock = Clock()
        self.dev = FakeStm32()
        self.link = Stm32Link(self.dev, self.clock.now, self.clock.sleep, start_thread=False)
        self.dev.link = self.link
        self.targets = [(x, y) for y in (-40, 20, 80) for x in (20, 95, 170)]
        dots = [mm_to_px(x, y) for x, y in self.targets]
        self.ops = wo.Ops(self.link, lambda: FakePhoto(dots), self.tmp.name, sleep_ms=self.clock.sleep)
        self.ops.init()

    def tearDown(self):
        self.tmp.cleanup()

    def test_copies_match_calib_points(self):
        for name in ("calib_math.py", "lift_math.py", "stm32_link.py"):
            self.assertTrue(filecmp.cmp(APPS / "calib_web" / name, APPS / "calib_points" / name, shallow=False), name)

    def test_full_calibration(self):
        o = self.ops
        with self.assertRaises(wo.OpError):
            o.run("rec", {})                                   # 没有停靠点
        self.dev.x10, self.dev.y10 = 1900, 800
        self.link.query_pos()
        o.run("park", {})
        o.run("lift", {"to": "top"})
        self.assertEqual(self.dev.sent[-1], "SP2,1700")
        o.run("safe", {})
        for i, (x, y) in enumerate(self.targets):
            o.run("go_park", {})
            self.dev.x10, self.dev.y10 = x * 10, y * 10
            if i == 0:
                with self.assertRaises(wo.OpError):            # 指尖没降下去
                    o.run("rec", {})
            o.run("lift", {"to": "bottom"})
            o.run("rec", {})
            self.assertEqual((self.dev.x10, self.dev.y10), (1900, 800))   # 拍照时在停靠点
            px, py = mm_to_px(x, y)
            o.run("tap", {"x": px + 4, "y": py - 3})
            self.assertAlmostEqual(o.st["refined"][0], px, delta=0.6)
            if i == 1:
                o.run("tap", {"x": mm_to_px(*self.targets[0])[0], "y": mm_to_px(*self.targets[0])[1]})
                with self.assertRaises(wo.OpError):            # 同一个圆点
                    o.run("confirm", {})
                o.run("tap", {"x": px, "y": py})
            o.run("confirm", {})
        d = json.loads((Path(self.tmp.name) / "machine_calib.json").read_text(encoding="utf-8"))
        self.assertEqual(len(d["points"]), 9)
        self.assertLess(d["fit"]["loo_max_mm"], 0.5)
        self.assertTrue(all(p["lift_us"] == 1300 for p in d["points"]))
        with self.assertRaises(wo.OpError):
            o.run("drop", {})                                  # 还在停靠点
        self.dev.x10, self.dev.y10 = 1500, 850
        self.link.query_pos()
        o.run("drop", {})
        o.run("lift", {"to": "bottom"})
        o.run("lift", {"delta": 100})
        o.run("lift", {"delta": 50})
        o.run("pick", {})
        self.assertEqual(o.d["lift_pick_us"], 1450)
        qx, qy = mm_to_px(60, 50)
        o.run("test", {"x": qx, "y": qy})
        self.assertLess(abs(self.dev.x10 - 600), 10)
        self.assertEqual(self.dev.sent[-1], "SP2,1450")
        s = json.dumps(o.state())
        self.assertIn("loo_rms_mm", s)

    def test_jog_limits(self):
        with self.assertRaises(wo.OpError):
            self.ops.run("jog", {"axis": "X", "d10": 500})
        self.ops.run("jog", {"axis": "Y", "d10": -20})
        self.assertIn("JY-20", self.dev.sent)


if __name__ == "__main__":
    unittest.main()
