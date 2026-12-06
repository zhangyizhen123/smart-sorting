"""Smoke-run the MaixCAM calib_points app against fake maix modules and a fake STM32.

Drives a full session (set park, safe height, record 9 points with photo taps,
record drop hole and pick height, test move, exit) and checks the saved JSON
and the exact commands sent to the STM32.  MaixPy itself cannot run on a PC,
so drawing calls are no-ops here; this test covers the control flow.
"""

import importlib
import json
import math
import sys
import tempfile
import time as _time
import types
import unittest
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[2] / "maixcam" / "apps" / "calib_points"

W, H = 640, 480
# fake world: gantry mm -> pixel homography
T = (2.1, 0.35, 120.0, -0.05, 1.2, 60.0, 0.0002, 0.0021, 1.0)


def mm_to_px(x, y):
    w = T[6] * x + T[7] * y + T[8]
    return ((T[0] * x + T[1] * y + T[2]) / w, (T[3] * x + T[4] * y + T[5]) / w)


class Clock:
    t = 0


class FakeImage:
    def __init__(self, w=W, h=H, dots=()):
        self.w, self.h, self.dots = w, h, list(dots)
        self.off = (0, 0)

    def width(self):
        return self.w

    def height(self):
        return self.h

    def resize(self, w, h):
        return FakeImage(w, h)

    def crop(self, x, y, w, h):
        c = FakeImage(w, h, self.dots)
        c.off = (x, y)
        return c

    def to_format(self, fmt):
        return self

    def to_bytes(self):
        ox, oy = self.off
        out = bytearray()
        for y in range(self.h):
            for x in range(self.w):
                dark = any(math.hypot(x + ox - dx, y + oy - dy) <= 5 for dx, dy in self.dots)
                out.append(30 if dark else 210)
        return bytes(out)

    def save(self, path):
        Path(path).write_bytes(b"jpg")

    def __getattr__(self, name):  # draw_* no-ops
        if name.startswith("draw_"):
            return lambda *a, **k: None
        raise AttributeError(name)


class World:
    """Fake STM32 + touchscreen script shared by the fake maix modules."""

    def __init__(self):
        self.x10 = self.y10 = 0
        self.sv = [0, 1500, 0]
        self.sent = []
        self.rx = b""
        self.touches = []   # list of (x, y) taps; each becomes press then release
        self.dots = []      # dots visible in the next camera frame
        self.exit = False
        self.lim = True

    def in_limits(self, x, y):
        if self.lim:
            return 0 <= x <= 1930 and -500 <= y <= 900
        return -3000 <= x <= 3000 and -3000 <= y <= 3000

    def handle(self, line):
        self.sent.append(line)
        r = "ERR"
        if line in ("EN", "MD", "LM0", "LM1", "ZH"):
            r = "OK"
            if line == "ZH":
                self.x10 = self.y10 = 0
            elif line.startswith("LM"):
                self.lim = line == "LM1"
        elif line == "?":
            r = "READY"
        elif line == "JGS":
            r = "OK"
        elif line.startswith("JG"):           # 固件: 已在限位 -> ERR
            d = 1 if line[3] == "+" else -1
            nx, ny = (self.x10 + d, self.y10) if line[2] == "X" else (self.x10, self.y10 + d)
            r = "OK" if self.in_limits(nx, ny) else "ERR"
        elif line == "PS":
            r = "POS,%d,%d,0" % (self.x10, self.y10)
        elif line == "SQ":
            r = "SV,%d,%d,%d" % tuple(self.sv)
        elif line.startswith("SP"):
            ch, us = line[2:].split(",")
            self.sv[int(ch) - 1] = int(us)
            r = "OK"
        elif line.startswith("GX,"):
            _, x, y = line.split(",")
            x, y = int(x), int(y)
            if self.in_limits(x, y):
                self.x10, self.y10 = x, y
                r = "DONE"
        elif line.startswith("JX") or line.startswith("JY"):
            d = int(line[2:])
            nx, ny = (self.x10 + d, self.y10) if line[1] == "X" else (self.x10, self.y10 + d)
            if self.in_limits(nx, ny):        # 固件: 整步越界整条拒绝
                self.x10, self.y10 = nx, ny
                r = "DONE"
        self.rx += (r + "\n").encode()


def install_fake_maix(world):
    maix = types.ModuleType("maix")

    app = types.SimpleNamespace(need_exit=lambda: world.exit)

    class Display:
        def width(self):
            return W

        def height(self):
            return H

        def show(self, img):
            pass

    class Touch:
        def __init__(self):
            self.queue = []

        def read(self):
            if not self.queue:
                if world.touches:
                    x, y = world.touches.pop(0)
                    self.queue = [(x, y, True), (x, y, False)]
                else:
                    world.exit = True
                    return (0, 0, False)
            return self.queue.pop(0)

    class Camera:
        def __init__(self, w, h):
            pass

        def read(self):
            return FakeImage(dots=world.dots)

    class Uart:
        def __init__(self, dev, baud):
            pass

        def write(self, data):
            for line in data.decode().split("\n"):
                if line:
                    world.handle(line)

        def read(self, n):
            d, world.rx = world.rx[:n], world.rx[n:]
            return d

    def sleep_ms(ms):
        Clock.t += ms
        _time.sleep(0.0002)  # let the link's reader thread run

    maix.app = app
    maix.display = types.SimpleNamespace(Display=Display)
    maix.touchscreen = types.SimpleNamespace(TouchScreen=Touch)
    maix.camera = types.SimpleNamespace(Camera=Camera)
    maix.uart = types.SimpleNamespace(UART=Uart)
    maix.pinmap = types.SimpleNamespace(set_pin_function=lambda *a: None)
    maix.time = types.SimpleNamespace(ticks_ms=lambda: Clock.t, sleep_ms=sleep_ms)
    colors = {n: n for n in ("COLOR_BLACK", "COLOR_WHITE", "COLOR_GRAY", "COLOR_GREEN",
                             "COLOR_RED", "COLOR_YELLOW", "COLOR_BLUE")}
    maix.image = types.SimpleNamespace(Image=lambda w, h: FakeImage(w, h),
                                       Format=types.SimpleNamespace(FMT_GRAYSCALE=1), **colors)
    sys.modules["maix"] = maix


def button(row, col):
    """Centre of a jog-page button (matches grid_row layout in main.py)."""
    g, n = 6, 4
    w = (W - g * (n + 1)) // n
    x = g + col * (w + g) + w // 2
    y = H // 2 + 8 + row * 56 + 25
    return (x, y)


def strip(col):
    g, n = 6, 3
    w = (W - g * (n + 1)) // n
    return (g + col * (w + g) + w // 2, H - 46 + 21)


class AppSmokeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.world = World()
        install_fake_maix(self.world)
        sys.path.insert(0, str(APP_DIR))
        for m in ("main", "calib_math", "stm32_link"):
            sys.modules.pop(m, None)
        self.app = importlib.import_module("main")
        self.app.OUT_DIR = self.tmp.name
        self.app.DATA_PATH = self.tmp.name + "/machine_calib.json"
        self.app.LOG = self.tmp.name + "/log.txt"
        # the reader thread in Stm32Link reads the fake UART concurrently; fine for the fake

    def tearDown(self):
        sys.path.remove(str(APP_DIR))
        sys.modules.pop("maix", None)
        self.tmp.cleanup()

    def test_record_guards(self):
        a = self.app
        self.assertTrue(a.near_xy((0, 0), 0, 0))            # 11-30：DROP 被误记在 PARK (0,0)
        self.assertTrue(a.near_xy((50, -60), 0, 0))
        self.assertFalse(a.near_xy((150, 0), 0, 0))
        self.assertFalse(a.near_xy((0, 0), None, None))
        st = {"lift_lo": 1300}
        self.assertEqual(a.rec_lift_max({"lift_pick_us": None}, st), 1360)
        self.assertEqual(a.rec_lift_max({"lift_pick_us": 1420}, st), 1450)

    def test_full_session(self):
        w = self.world
        touches = []
        # park: jog to x=190 mm, y=85 mm using 10 mm steps (default step 2 mm)
        touches += [button(1, 0)]            # 步长 2 mm -> 10 mm
        touches += [button(0, 1)] * 19 + [button(0, 3)] * 8
        touches += [button(2, 1)] * 2        # 设停靠点（连按两下确认）
        touches += [button(1, 2)]            # 短按 升 -> 一次升到顶 1700 us
        touches += [button(3, 0)] * 2        # 记录安全高度
        self.targets = [(x, y) for y in (-40, 20, 80) for x in (20, 95, 170)]
        w.dots = [mm_to_px(x, y) for x, y in self.targets]
        script = []
        for (tx, ty) in self.targets:
            script.append(("goto", tx, ty))
            if not script[:-1]:
                script += [("tap", button(2, 0))]                  # 第一个点先在高位按记录点 -> 被拒（要先降下去）
            script += [("tap", button(1, 1))]                      # 短按 降 -> 一次降到底 1100 us（指尖碰圆点）
            script += [("tap", button(2, 0))]                      # 记录点
            px, py = mm_to_px(tx, ty)
            script += [("tap", (int(px) + 4, int(py) - 3)), ("tap", strip(0))]  # 点选 + 确认
        script += [("goto", 150, 85), ("tap", button(2, 2)), ("tap", button(2, 2))]  # 记录投放孔
        script += [("tap", button(1, 1)), ("hold", button(1, 2), 60)]  # 降到底，再按住 升 微调
        script += [("tap", button(2, 3))] * 2                        # 记录抓取高度
        script += [("tap", button(3, 2))]                            # 测试
        qx, qy = mm_to_px(60, 50)
        script += [("tap", (int(round(qx)), int(round(qy))))]        # 点画面 -> 夹爪过去
        script += [("tap", strip(2))]                                # 返回
        self.script = script
        w.touches = touches
        self._run_script()
        data = json.loads(Path(self.app.DATA_PATH).read_text(encoding="utf-8"))
        self.assertEqual(data["park_x10"], 1900)
        self.assertEqual(data["park_y10"], 800)
        self.assertEqual(data["lift_safe_us"], 1700)
        self.assertEqual(len(data["points"]), 9)
        self.assertTrue(all(p["refined"] for p in data["points"]))
        self.assertTrue(all(p["lift_us"] == 1100 for p in data["points"]))
        self.assertIn("lower the fingertip onto the dot first",
                      Path(self.app.LOG).read_text(encoding="utf-8"))
        self.assertLess(data["fit"]["loo_max_mm"], 0.5)
        # every photo was taken with the gripper at park and lift at safe height
        gx_all = [s for s in w.sent if s.startswith("GX,")]
        gx = gx_all[:9]
        self.assertTrue(all(s == "GX,1900,800" for s in gx))
        self.assertEqual(w.sent[:3], ["EN", "MD", "LM1"])
        self.assertEqual((data["drop_x10"], data["drop_y10"]), (1500, 850))
        pick = data["lift_pick_us"]
        self.assertTrue(1100 < pick <= 1700 - 50 and (pick - 1100) % 10 == 0, pick)
        # one tap = one SP2 straight to the end of travel (no 10 us staircase)
        lifts = [c for c in w.sent if c.startswith("SP2,")]
        self.assertEqual(lifts[:2], ["SP2,1700", "SP2,1100"])
        # test move: safe height first, then GX to the tapped point (~60, 50 mm), then lower
        test_gx = [s for s in gx_all if s != "GX,1900,800"]
        self.assertEqual(len(test_gx), 1)
        _, tx, ty = test_gx[0].split(",")
        self.assertLess(abs(int(tx) - 600), 10)
        self.assertLess(abs(int(ty) - 500), 10)
        i = w.sent.index(test_gx[0])
        self.assertIn("SP2,1700", w.sent[i - 3:i])
        self.assertIn("SP2,%d" % pick, w.sent[i + 1:i + 4])

    def test_hold_steps_with_exact_jogs_never_jg(self):
        w = self.world
        w.touches = []
        self.script = [("hold", button(0, 1), 40),   # 按住 X+ 约 40 帧
                       ("tap", button(0, 3)),        # 轻点 Y+ -> 单步 2 mm
                       ("hold", button(1, 2), 40)]   # 按住 升 +
        self._run_script()
        sent = w.sent
        self.assertFalse([c for c in sent if c.startswith("JG")])   # 连续点动位置靠估算，不再使用
        xs = [c for c in sent if c.startswith("JX")]
        self.assertEqual(xs[:5], ["JX+20", "JX+20", "JX+20", "JX+50", "JX+50"])
        self.assertTrue(all(c == "JX+100" for c in xs[5:]))
        total = sum(int(c[2:]) for c in xs)
        # bookkeeping == accepted steps (the last one may be refused at the 193 mm soft limit)
        self.assertIn(w.x10, (total, total - int(xs[-1][2:])))
        self.assertIn("JY+20", sent)                 # 短按仍走一步
        lifts = [int(c.split(",")[1]) for c in sent if c.startswith("SP2,")]
        self.assertGreater(len(lifts), 3)            # 按住升降连续调
        self.assertEqual(lifts, sorted(lifts))
        self.assertLess(max(lifts), 1700)            # 按住是微调，松手不再一次升到顶
        self.assertEqual(sent[-2:], ["SP1,0", "AT"])  # 退出时停旋转；AT 防止断联刹车

    def test_hold_stops_when_link_is_lost(self):
        w = self.world
        orig = w.handle
        n = {"jx": 0}

        def silent_after_two(line):
            if line.startswith("JX"):
                n["jx"] += 1
                if n["jx"] == 3:
                    w.handle = lambda l: w.sent.append(l)   # STM32 不再应答
            orig(line)
        w.handle = silent_after_two
        self.script = [("hold", button(0, 1), 400)]
        self._run_script()
        self.assertEqual(len([c for c in w.sent if c.startswith("JX")]), 4)  # 4th times out, no 5th
        self.assertIn("LINK lost - stopped", Path(self.app.LOG).read_text(encoding="utf-8"))

    def test_record_buttons_need_double_tap_and_sane_heights(self):
        w = self.world
        self.script = [("tap", button(2, 2)),                       # DROP once -> not saved
                       ("tap", button(1, 1)),                       # 短按 降 -> 1100
                       ("tap", button(2, 3)), ("tap", button(2, 3)),  # PICK at 1100
                       ("tap", button(3, 0)), ("tap", button(3, 0))]  # SAFE at 1100 -> refused
        self._run_script()
        data = json.loads(Path(self.app.DATA_PATH).read_text(encoding="utf-8"))
        self.assertIsNone(data["drop_x10"])
        self.assertEqual(data["lift_pick_us"], 1100)
        self.assertIsNone(data["lift_safe_us"])
        self.assertIn("SAFE must be", Path(self.app.LOG).read_text(encoding="utf-8"))

    def test_lim_button_unlocks_and_restores_soft_limit(self):
        w = self.world
        lim_btn = (W - 196 + 47, 4 + 18)
        self.script = [("tap", button(0, 0)),     # X- at x=0 -> STM32 ERR
                       ("hold", button(0, 0), 40),  # hold X- at the limit -> one JGX-, ERR
                       ("tap", lim_btn),          # LIM OFF -> LM0
                       ("tap", button(0, 0)),     # X- now allowed
                       ("tap", button(0, 0))]
        self._run_script()
        log = Path(self.app.LOG).read_text(encoding="utf-8")
        self.assertIn("tap LIM to unlock", log)
        before = w.sent[:w.sent.index("LM0")]
        self.assertEqual(before.count("JX-20"), 2)   # one tap + one held step; neither retried every frame
        self.assertIn("LM0", w.sent)
        self.assertEqual(w.x10, -40)              # two 2 mm steps past the old 0 limit
        self.assertEqual(w.sent[-2:], ["LM1", "AT"])  # restored on exit；AT 防止断联刹车
        self.assertTrue(w.lim)
        self.assertIn("pos (-40, 0, 0)", log)     # position changes are logged

    def test_lift_cal_page_records_fits_and_widens_range(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
        lk = importlib.import_module("lift_kinematics")
        truth = (150.0, 18.0, 0.1)

        def lrow(r, c):
            g, n = 6, 4
            w = (W - g * (n + 1)) // n
            return (g + c * (w + g) + w // 2, H - 172 + r * 56 + 25)
        script = [("tap", (W - 296 + 47, 22))]              # LIFT CAL
        cur, hh = 1500, 30
        for target in (1360, 1440, 1520, 1600, 1680):
            while cur != target:
                script.append(("tap", lrow(0, 1 if target > cur else 0)))
                cur += 20 if target > cur else -20
            h = int(round(lk.model(truth, target)))
            while hh != h:
                step = 5 if abs(h - hh) >= 5 else 1
                d = step if h > hh else -step
                script.append(("tap", lrow(0, 3) if d == 5 else lrow(0, 2) if d == -5 else
                               lrow(1, 1) if d == 1 else lrow(1, 0)))
                hh += d
            script.append(("tap", lrow(1, 2)))              # REC
        script += [("tap", lrow(2, 0))]                     # FIT
        script += [("tap", lrow(2, 3))]                     # BACK
        self.script = script
        self._run_script()
        sys.path.remove(str(Path(__file__).resolve().parents[2] / "scripts"))
        data = json.loads(Path(self.app.DATA_PATH).read_text(encoding="utf-8"))
        self.assertEqual([p[0] for p in data["lift_points"]], [1360, 1440, 1520, 1600, 1680])
        lf = data["lift"]
        self.assertTrue(lf["ok"], lf)
        self.assertLess(lf["rms_mm"], 1.0)
        self.assertLess(abs(lf["us_safe_min"] - 1350), 40)       # truth: beta 3..42 deg = 1350..1740 us
        steps = [int(c.split(",")[1]) for c in self.world.sent if c.startswith("SP2,")]
        self.assertTrue(all(abs(a - b) <= 20 for a, b in zip(steps, steps[1:])))   # never jumps
        self.assertTrue(all(1100 <= u <= 1700 for u in steps))                     # old window before fit

    def _run_script(self):
        # Phase 1: queued touches; then the script, which needs gantry moves between taps.
        w = self.world
        orig_handle = w.handle
        steps = list(self.script)

        def feed_next():
            while steps:
                kind = steps[0][0]
                if kind == "goto":
                    _, tx, ty = steps.pop(0)
                    w.x10, w.y10 = tx * 10, ty * 10
                    continue
                if kind == "hold":
                    _, pt, n = steps.pop(0)
                    w.touches.append((pt, n))
                    return True
                _, pt = steps.pop(0)
                w.touches.append(pt)
                return True
            return False

        class Touch:
            def __init__(self):
                self.queue = []

            def read(self):
                if not self.queue:
                    if not w.touches and not feed_next():
                        w.exit = True
                        return (0, 0, False)
                    t = w.touches.pop(0)
                    if isinstance(t[0], tuple):           # ("hold") entry: n pressed reads
                        (x, y), n = t
                        self.queue = [(x, y, True)] * n + [(x, y, False)]
                    else:
                        x, y = t
                        self.queue = [(x, y, True), (x, y, False)]
                return self.queue.pop(0)

        sys.modules["maix"].touchscreen.TouchScreen = Touch
        self.app.touchscreen = sys.modules["maix"].touchscreen
        self.app.main()
        w.handle = orig_handle




class AsciiScreenTextTest(unittest.TestCase):
    """MaixCAM's default font has no CJK glyphs (they render as '?'),
    so every non-docstring string literal in the app must be ASCII."""

    def test_string_literals_are_ascii(self):
        import io
        import tokenize
        for name in ("main.py", "stm32_link.py", "calib_math.py"):
            src = (APP_DIR / name).read_text(encoding="utf-8")
            for tok in tokenize.generate_tokens(io.StringIO(src).readline):
                if tok.type == tokenize.STRING and not tok.string.startswith('"' * 3):
                    self.assertTrue(tok.string.isascii(), "%s:%d %s" % (name, tok.start[0], tok.string))


if __name__ == "__main__":
    unittest.main()
