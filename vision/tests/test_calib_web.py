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
        self.assertTrue(all(p["lift_us"] == 1100 for p in d["points"]))
        with self.assertRaises(wo.OpError):
            o.run("drop", {})                                  # 还在停靠点
        self.dev.x10, self.dev.y10 = 1500, 850
        self.link.query_pos()
        o.run("drop", {})
        o.run("lift", {"to": "bottom"})
        o.run("lift", {"delta": 100})
        o.run("lift", {"delta": 50})
        o.run("pick", {})
        self.assertEqual(o.d["lift_pick_us"], 1250)
        qx, qy = mm_to_px(60, 50)
        o.run("test", {"x": qx, "y": qy})
        self.assertLess(abs(self.dev.x10 - 600), 10)
        self.assertEqual(self.dev.sent[-1], "SP2,1250")
        s = json.dumps(o.state())
        self.assertIn("loo_rms_mm", s)

    def test_jog_limits(self):
        with self.assertRaises(wo.OpError):
            self.ops.run("jog", {"axis": "X", "d10": 500})
        self.ops.run("jog", {"axis": "Y", "d10": -20})
        self.assertIn("JY-20", self.dev.sent)

    def test_go_home_lifts_first(self):
        self.ops.d["lift_safe_us"] = 1600
        self.ops.st["lift"] = 1300
        self.dev.x10, self.dev.y10 = 800, 300
        self.link.query_pos()
        n = len(self.dev.sent)
        self.ops.run("go_home", {})
        tail = [c for c in self.dev.sent[n:] if c.startswith(("SP2", "GX"))]
        self.assertEqual(tail, ["SP2,1600", "GX,0,0"])
        self.assertEqual((self.dev.x10, self.dev.y10), (0, 0))
        self.ops.run("limit", {"values": ["10", "150", "-40", "60"]})
        with self.assertRaises(wo.OpError):
            self.ops.run("go_home", {})                 # 零点不在限位内就不走

    def test_user_xy_limits(self):
        self.assertIn("SL,0,1930,-500,900", self.dev.sent)          # init 下发当前限位
        self.dev.x10, self.dev.y10 = 1500, 600
        self.link.query_pos()
        self.ops.run("limit", {"which": "xmax"})
        self.ops.run("limit", {"which": "ymax"})
        self.assertIn("SL,0,1500,-500,600", self.dev.sent)
        st = self.ops.state()
        self.assertEqual(st["limits"], [0, 150, -50, 60])
        self.assertTrue(st["user_limits"])
        with self.assertRaises(wo.OpError):
            self.ops.run("jog", {"axis": "X", "d10": 20})            # 越过新 X 最大
        with self.assertRaises(wo.OpError):
            self.ops.go_safe_then(1600, 0)                          # 自动移动也拦
        self.ops.run("limit", {"values": ["5", "180.5", "-40", "85"]})
        self.assertIn("SL,50,1805,-400,850", self.dev.sent)
        saved = json.loads((Path(self.tmp.name) / "machine_calib.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["user_limits"], [50, 1805, -400, 850])
        for bad in (["0", "10", "0", "100"], ["0", "400", "0", "100"], ["a", "1", "2", "3"], ["1", "2"]):
            with self.assertRaises(wo.OpError):
                self.ops.run("limit", {"values": bad})
        self.ops.d.update({"park_x10": 1900, "park_y10": 800, "lift_safe_us": 1700})
        self.ops.bc["corners"] = [[300, -300], [1600, 700]]
        with self.assertRaises(wo.OpError):
            self.ops.run("bc_dry", {})                              # 停靠点 X 190 超出 180.5，出发前就拒绝
        self.assertEqual(self.ops.bc["state"], "idle")
        self.ops.run("limit", {"reset": True})
        self.assertIsNone(self.ops.d["user_limits"])
        self.assertIn("SL,0,1930,-500,900", self.dev.sent[-3:])


class BlockWorld(FakeStm32):
    """跟踪升降/夹爪：在抓取高度张开 = 块放下；在抓取高度闭合且块在 10 mm 内 = 夹起。
    块在夹爪里的偏心（off）夹起时保留、不会自动居中（最坏情况），放下时再加上 slip。"""

    GRAB_R10 = 100

    def __init__(self, pick_us, slip=None, every=(0, 0)):
        super().__init__()
        self.lift = 1700
        self.pick_us = pick_us
        self.block = None          # 托盘上的块 (x10, y10)；None = 在夹爪里
        self.off = (0, 0)          # 块在夹爪里的偏心
        self.slip = slip or {}     # 第 n 次放下时块被碰歪多少 (dx10, dy10)
        self.every = every         # 每次放下都偏这么多（放块偏移会累积的情况）
        self.drops = 0
        self.miss = 0

    def write(self, data):
        line = data.decode().strip()
        if line.startswith("SP2,"):
            self.lift = int(line.split(",")[1])
        elif line.startswith("SP3,") and self.lift == self.pick_us:
            us = int(line.split(",")[1])
            if us == wo.GRIP_OPEN_US and self.block is None:
                self.drops += 1
                dx, dy = self.slip.get(self.drops, (0, 0))
                self.block = (self.x10 + self.off[0] + dx + self.every[0],
                              self.y10 + self.off[1] + dy + self.every[1])
            elif us == wo.GRIP_CLOSE_US and self.block is not None:
                ox, oy = self.block[0] - self.x10, self.block[1] - self.y10
                if math.hypot(ox, oy) <= self.GRAB_R10:
                    self.off, self.block = (ox, oy), None
                else:
                    self.miss += 1

        super().write(data)

    def hand_back(self):
        """人把块放回夹爪正中。"""
        self.block, self.off = None, (0, 0)


class BlockPhoto:
    W, H = 640, 480

    def __init__(self, block_px):
        self.c = block_px

    def save(self, path):
        Path(path).write_bytes(b"jpg")

    def _px(self, x, y):
        if self.c and abs(x - self.c[0]) <= 18 and abs(y - self.c[1]) <= 18:
            return (200, 30, 30)
        return (120, 120, 110)

    def rgb(self, x0, y0, w, h):
        return bytes(v for y in range(y0, y0 + h) for x in range(x0, x0 + w) for v in self._px(x + 0.5, y + 0.5))

    def rgb_small(self, sw, sh):
        k = self.W / sw
        return bytes(v for y in range(sh) for x in range(sw) for v in self._px((x + 0.5) * k, (y + 0.5) * k))


class EdgeBgPhoto(BlockPhoto):
    """背景照：停靠点的夹爪夹着块，右边缘露出一块蓝色。"""

    def _px(self, x, y):
        if x > 600 and 190 < y < 310:
            return (30, 30, 200)
        return super()._px(x, y)


class BlockDetectTest(unittest.TestCase):
    def test_ignores_gripper_block_at_image_edge_in_background(self):
        import block_detect as bd
        res = bd.find_block(EdgeBgPhoto(None), BlockPhoto((300.0, 200.0)))
        self.assertIsNotNone(res)
        self.assertAlmostEqual(res[0], 300.0, delta=1.0)
        self.assertAlmostEqual(res[1], 200.0, delta=1.0)


class BlockCalTest(unittest.TestCase):
    def run_bc(self, slip=None, every=(0, 0), on_pause=None):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        clock = Clock()
        dev = BlockWorld(1350, slip, every)
        link = Stm32Link(dev, clock.now, clock.sleep, start_thread=False)
        dev.link = link

        def grab():
            return BlockPhoto(None if dev.block is None else mm_to_px(dev.block[0] / 10.0, dev.block[1] / 10.0))
        o = wo.Ops(link, grab, tmp.name, sleep_ms=clock.sleep)
        o.init()
        o.d.update({"park_x10": 1900, "park_y10": 800, "lift_safe_us": 1700, "lift_pick_us": 1350,
                    "points": [{"id": 1, "machine_x10": 0, "machine_y10": 0, "pixel": [1, 1]}]})
        o.st["lift"] = 1700
        with self.assertRaises(wo.OpError):
            o.run("bc_start", {})                       # 没设区域角
        dev.x10, dev.y10 = 300, -300
        link.query_pos()
        o.run("bc_corner", {"idx": 0})
        dev.x10, dev.y10 = 1600, 700
        link.query_pos()
        o.run("bc_corner", {"idx": 1})
        with self.assertRaises(wo.OpError):
            o.run("bc_start", {})                       # 夹爪没夹块
        o.run("grip", {"open": False})
        o.run("bc_start", {})
        with self.assertRaises(wo.OpError):
            o.run("jog", {"axis": "X", "d10": 20})      # 进行中不许别的操作
        n = 0
        while True:
            busy = o.bc_tick()
            if o.bc["state"] == "paused":
                self.assertIsNotNone(on_pause, o.bc["msg"])
                on_pause(o, dev)
                o.run("bc_pause", {})
                continue
            if not busy:
                break
            n += 1
            self.assertLess(n, 500)
        return o, dev, tmp

    def test_block_calibration_fits_and_keeps_dot_backup(self):
        o, dev, tmp = self.run_bc()
        self.assertEqual(o.bc["state"], "done", o.bc["msg"])
        self.assertIsNone(dev.block)                    # 最后块又在夹爪里
        self.assertEqual((dev.x10, dev.y10), (1900, 800))
        d = json.loads((Path(tmp.name) / "machine_calib.json").read_text(encoding="utf-8"))
        self.assertEqual(d["fit"]["method"], "block40")
        self.assertEqual(len(d["points"]), 16)
        self.assertLess(d["fit"]["fit_rms_mm"], 0.5)
        self.assertLess(d["fit"]["loo_max_mm"], 1.5)            # 角点外推 + 像素量化
        self.assertEqual(d["dot_points_backup"][0]["id"], 1)
        # 移动前总是先升到安全高度
        sent = dev.sent
        for i, c in enumerate(sent):
            if c.startswith("GX,"):
                lifts = [x for x in sent[:i] if x.startswith("SP2,")]
                self.assertEqual(lifts[-1], "SP2,1700")

    def test_bumped_block_is_dropped_as_outlier(self):
        o, dev, tmp = self.run_bc(slip={6: (90, 0)})   # 第 6 次放下时块被碰歪 9 mm
        self.assertEqual(o.bc["state"], "done", o.bc["msg"])
        self.assertIn(6, o.d["fit"]["dropped"])
        self.assertLess(o.d["fit"]["loo_max_mm"], 1.5)

    def test_drift_does_not_accumulate(self):
        # 每次放下都往 +Y 偏 1.5 mm：只回原放置点夹的话 16 次累积 24 mm，后面就夹不起来
        o, dev, tmp = self.run_bc(every=(0, 15))
        self.assertEqual(o.bc["state"], "done", o.bc["msg"])
        self.assertEqual(dev.miss, 0)
        self.assertLess(abs(dev.off[1]), 40)
        self.assertTrue([r for r in o.bc["results"] if r.get("fix_mm")])

    def test_big_slip_pauses_after_photo_and_user_hands_back(self):
        seen = []

        def hand_back(o, dev):
            seen.append(o.bc["i"])
            self.assertIn("偏了", o.bc["msg"])
            dev.hand_back()
            o.run("grip", {"open": False})               # 暂停时允许按「闭合」
            with self.assertRaises(wo.OpError):
                o.run("jog", {"axis": "X", "d10": 20})
        o, dev, tmp = self.run_bc(slip={7: (0, 200)}, on_pause=hand_back)
        self.assertEqual(seen, [7])
        self.assertEqual(o.bc["state"], "done", o.bc["msg"])
        self.assertIn(7, o.d["fit"]["dropped"])
        self.assertLess(o.d["fit"]["loo_max_mm"], 1.5)

    def test_manual_pause_then_nudge_block_rephotographs(self):
        o_ref = {}

        def nudge(o, dev):
            self.assertIn("照片已拍", o.bc["msg"])
            r = o.bc["results"][-1]
            self.assertIsNotNone(r["px"])                # 人动块之前的数据点保留
            dev.block = (r["x10"] + 30, r["y10"] - 20)   # 人把块挪了一下，夹爪仍张开
            o_ref["n"] = len(o.bc["results"])

        def once(o, dev, done=[]):
            nudge(o, dev)
            done.append(1)

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        orig = wo.Ops.bc_regrip_target
        calls = {"n": 0}

        def wrapped(self_, r):
            calls["n"] += 1
            if calls["n"] == 3:
                self_.bc["pause_req"] = True             # 模拟第 3 点进行中按了「暂停」
            return orig(self_, r)
        wo.Ops.bc_regrip_target = wrapped
        self.addCleanup(setattr, wo.Ops, "bc_regrip_target", orig)
        o, dev, _ = self.run_bc(on_pause=once)
        self.assertEqual(o.bc["state"], "done", o.bc["msg"])
        self.assertEqual(dev.miss, 0)

    def test_manual_marks_refit_and_survive_restart(self):
        o, dev, tmp = self.run_bc(slip={6: (0, 200)}, on_pause=lambda o, dev: (dev.hand_back(),
                                                                          o.run("grip", {"open": False})))
        self.assertEqual(o.bc["state"], "done", o.bc["msg"])
        r3 = o.bc["results"][2]
        auto = list(r3["auto_px"])
        o.run("bc_mark", {"id": 3, "x": auto[0] + 3, "y": auto[1] - 2})
        st = o.state()["bc"]["results"][2]
        self.assertTrue(st["manual"])
        self.assertEqual(st["px"], [round(auto[0] + 3, 2), round(auto[1] - 2, 2)])
        with self.assertRaises(wo.OpError):
            o.run("bc_mark", {"id": 6, "x": 100, "y": 100})       # 滑太多的点不许标
        with self.assertRaises(wo.OpError):
            o.run("bc_mark", {"id": 3, "x": -5, "y": 100})
        o.run("bc_refit", {})
        self.assertEqual(o.d["fit"]["method"], "block40")
        o.run("bc_auto", {"id": 3})
        self.assertFalse(o.state()["bc"]["results"][2]["manual"])
        o.run("bc_mark", {"id": 4, "x": 200, "y": 100})
        # 重开 app：上次的照片和标点还在，可以继续改、重新拟合
        o2 = wo.Ops(o.link, lambda: None, tmp.name, sleep_ms=lambda ms: None)
        o2.init()
        self.assertEqual(o2.bc["state"], "loaded")
        self.assertEqual(o2.bc["results"][3]["px"], [200.0, 100.0])
        o2.run("bc_auto", {"id": 4})
        o2.d.update({"park_x10": 1900, "park_y10": 800})
        o2.run("bc_refit", {})
        self.assertLess(o2.d["fit"]["loo_max_mm"], 1.5)

    def test_dry_run_visits_corners_then_park_without_releasing(self):
        clock = Clock()
        dev = BlockWorld(1350)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        link = Stm32Link(dev, clock.now, clock.sleep, start_thread=False)
        dev.link = link
        o = wo.Ops(link, lambda: BlockPhoto(None), tmp.name, sleep_ms=clock.sleep)
        o.init()
        o.d.update({"park_x10": 1900, "park_y10": 800, "lift_safe_us": 1700, "lift_pick_us": 1350})
        o.bc["corners"] = [[300, -300], [1600, 700]]
        o.run("bc_dry", {})
        while o.bc_tick():
            pass
        gx = [c for c in dev.sent if c.startswith("GX,")]
        self.assertEqual(gx, ["GX,300,-300", "GX,1600,-300", "GX,1600,700", "GX,300,700", "GX,1900,800"])
        self.assertFalse([c for c in dev.sent if c.startswith("SP3,")])
        self.assertEqual(o.bc["state"], "idle")

    def test_stop_lifts_to_safe(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        clock = Clock()
        dev = BlockWorld(1350)
        link = Stm32Link(dev, clock.now, clock.sleep, start_thread=False)
        dev.link = link
        o = wo.Ops(link, lambda: BlockPhoto(None), tmp.name, sleep_ms=clock.sleep)
        o.init()
        o.d.update({"park_x10": 1900, "park_y10": 800, "lift_safe_us": 1700, "lift_pick_us": 1350})
        o.bc["corners"] = [[300, -300], [1600, 700]]
        o.run("grip", {"open": False})
        o.run("bc_start", {})
        for _ in range(2):
            o.bc_tick()
        o.st["lift"] = 1350
        o.run("bc_stop", {})
        self.assertEqual(o.bc["state"], "stopped")
        self.assertEqual(dev.sent[-1], "SP2,1700")


if __name__ == "__main__":
    unittest.main()
