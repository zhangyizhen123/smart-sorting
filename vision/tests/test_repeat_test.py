"""repeat_test：无论正常结束还是中途出错/被中断，退出前都要让 STM32 停下（2026-11-29 事故后加）。"""

import filecmp
import importlib
import json
import sys
import tempfile
import time as _time
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
APP_DIR = ROOT / "maixcam" / "apps" / "repeat_test"


class Clock:
    t = 0


class FakeStm32:
    """回 OK/DONE/POS/SV；hang_after_gx=n 表示第 n+1 条 GX 起不再回任何东西（模拟 STM32 失联）。"""

    def __init__(self, hang_after_gx=None, interrupt_at_gx=None):
        self.rx = b""
        self.lines = []
        self.gx = 0
        self.hang_after_gx = hang_after_gx
        self.interrupt_at_gx = interrupt_at_gx
        self.hung = False

    def handle(self, line):
        self.lines.append(line)
        if line.startswith("GX"):
            self.gx += 1
            if self.interrupt_at_gx is not None and self.gx == self.interrupt_at_gx:
                raise KeyboardInterrupt
            if self.hang_after_gx is not None and self.gx > self.hang_after_gx:
                self.hung = True
        if self.hung:
            return
        if line == "PS":
            r = "POS,0,0,0"
        elif line == "SQ":
            r = "SV,1500,1600,1500"
        elif line == "?":
            r = "READY"
        elif line.startswith(("GX", "JX", "JY")):
            r = "DONE"
        else:
            r = "OK"
        self.rx += (r + "\n").encode()


def install_fake_maix(stm):
    maix = types.ModuleType("maix")

    class Uart:
        def __init__(self, dev, baud):
            pass

        def write(self, data):
            for line in data.decode().split("\n"):
                if line:
                    stm.handle(line)

        def read(self, n):
            d, stm.rx = stm.rx[:n], stm.rx[n:]
            return d

    def sleep_ms(ms):
        Clock.t += ms
        _time.sleep(0.00005)

    img = types.SimpleNamespace(save=lambda path: Path(path).write_bytes(b"jpg"))
    maix.camera = types.SimpleNamespace(Camera=lambda w, h: types.SimpleNamespace(read=lambda: img))
    maix.uart = types.SimpleNamespace(UART=Uart)
    maix.pinmap = types.SimpleNamespace(set_pin_function=lambda *a: None)
    maix.time = types.SimpleNamespace(ticks_ms=lambda: Clock.t, sleep_ms=sleep_ms)
    sys.modules["maix"] = maix


class RepeatTestStopTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        cal = {"points": [{"machine_x10": x, "machine_y10": y} for y in (-300, 200, 700) for x in (200, 950, 1700)],
               "park_x10": 0, "park_y10": 0}
        self.calib = Path(self.tmp.name) / "machine_calib.json"
        self.calib.write_text(json.dumps(cal))
        sys.path.insert(0, str(APP_DIR))
        for m in ("repeat_core", "stm32_link"):
            sys.modules.pop(m, None)

    def tearDown(self):
        sys.path.remove(str(APP_DIR))
        sys.modules.pop("maix", None)
        self.tmp.cleanup()

    def run_core(self, stm, n=2, jg=False):
        install_fake_maix(stm)
        core = importlib.import_module("repeat_core")
        core.CALIB = str(self.calib)
        out = Path(self.tmp.name) / "out"
        return core, core.run(n, str(out), jg=jg), out

    def test_tool_and_app_copies_match(self):
        self.assertTrue(filecmp.cmp(ROOT / "maixcam/tools/repeat_test.py", APP_DIR / "repeat_core.py",
                                    shallow=False))

    def test_normal_run_restores_limits_without_estop(self):
        stm = FakeStm32()
        _, rc, out = self.run_core(stm)
        self.assertEqual(rc, 0)
        tail = stm.lines[-3:]
        self.assertEqual(tail, ["JGS", "SL,0,1930,-500,900", "LM1"])
        self.assertNotIn("ST", stm.lines)
        self.assertTrue((out / "log.txt").read_text().rstrip().endswith("done"))

    def test_jg_group_is_opt_in_and_never_parks_afterwards(self):
        stm = FakeStm32()
        self.run_core(stm)
        self.assertFalse(any(l.startswith("JGX") for l in stm.lines))
        self.assertEqual([l for l in stm.lines if l.startswith("GX")][-1], "GX,0,0")   # 不做 jg 时照常回停靠点

        for m in ("repeat_core", "stm32_link"):
            sys.modules.pop(m, None)
        stm = FakeStm32()
        _, rc, out = self.run_core(stm, jg=True)
        self.assertEqual(rc, 0)
        self.assertIn("JGX+", stm.lines)
        last_gx = [l for l in stm.lines if l.startswith("GX")][-1]
        self.assertNotEqual(last_gx, "GX,0,0")   # jg 后记账不可信，不回停靠点（11-29 就是回停靠点时撞墙）
        self.assertIn("Re-zero", (out / "log.txt").read_text())

    def test_stm32_timeout_still_sends_stop(self):
        # 最后一条 GX（回停靠点）时 STM32 不回应：11-29 第三次运行的真实情况
        stm = FakeStm32(hang_after_gx=3)
        with self.assertRaises(Exception) as cm:
            self.run_core(stm)
        self.assertIn("timeout", str(cm.exception))
        self.assertTrue(stm.lines[-5].startswith("GX"))
        self.assertEqual(stm.lines[-4:], ["JGS", "SL,0,1930,-500,900", "LM1", "ST"])
        log = (Path(self.tmp.name) / "out" / "log.txt").read_text()
        self.assertIn("aborted", log)

    def test_interrupt_sends_stop(self):
        stm = FakeStm32(interrupt_at_gx=4)
        with self.assertRaises(KeyboardInterrupt):
            self.run_core(stm)
        self.assertEqual(stm.lines[-4:], ["JGS", "SL,0,1930,-500,900", "LM1", "ST"])

    def test_signal_handler_turns_sighup_into_exception(self):
        install_fake_maix(FakeStm32())
        core = importlib.import_module("repeat_core")
        with self.assertRaises(core.Interrupted):
            core._on_signal(1, None)


if __name__ == "__main__":
    unittest.main()
