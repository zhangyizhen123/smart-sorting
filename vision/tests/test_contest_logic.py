import filecmp
import importlib
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
APP_DIR = ROOT / "maixcam" / "apps" / "pick_place"


class ContestLogicTest(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, str(APP_DIR))
        for m in ("contest_logic", "bin_logic"):
            sys.modules.pop(m, None)
        self.cs = importlib.import_module("contest_logic")
        self.bl = importlib.import_module("bin_logic")

    def tearDown(self):
        sys.path.remove(str(APP_DIR))

    def test_copies_in_sync(self):
        for src, name in ((ROOT / "maixcam/display/tjc_screen.py", "tjc_screen.py"),
                          (ROOT / "maixcam/display/display_map.py", "display_map.py"),
                          (ROOT / "vision/runtime/color.py", "color.py")):
            self.assertTrue(filecmp.cmp(src, APP_DIR / name, shallow=False), name)

    def test_clock(self):
        t = [0]
        c = self.cs.RunClock(lambda: t[0])
        c.start()
        t[0] = 12000
        self.assertTrue(c.idle_danger())
        c.action()
        self.assertFalse(c.idle_danger())
        t[0] = 180000
        self.assertTrue(c.expired())

    def test_button(self):
        b = self.cs.Button()
        self.assertIsNone(b.feed(True, 0))
        self.assertIsNone(b.feed(False, 20))          # 抖动
        self.assertIsNone(b.feed(True, 100))
        self.assertEqual(b.feed(False, 400), "short")
        b.feed(True, 1000)
        self.assertIsNone(b.feed(True, 2000))
        self.assertEqual(b.feed(True, 2600), "long")
        self.assertIsNone(b.feed(True, 3000))         # 只触发一次
        self.assertIsNone(b.feed(False, 3100))

    def test_preflight(self):
        ok = self.cs.preflight({}, [], True, True, True, True, True, True)
        self.assertEqual(ok, [])
        bad = self.cs.preflight({}, ["drop"], False, False, True, False, False, False)
        self.assertEqual(len(bad), 6)

    def test_assign_and_accept(self):
        labels = ["cylinder", "cube", "cuboid", "tri_prism", "pent_prism", "hex_prism", "cone", "tetrahedron", "sphere"]
        blobs = [{"cx": 50, "cy": 50}, {"cx": 300, "cy": 300}, {"cx": 500, "cy": 100}]
        dets = [{"x": 30, "y": 30, "w": 40, "h": 40, "class_id": 1, "score": 0.9},
                {"x": 280, "y": 280, "w": 40, "h": 40, "class_id": 7, "score": 0.2}]
        self.cs.assign_classes(blobs, dets, labels, lambda b: "red")
        self.assertEqual((blobs[0]["cls_shape"], blobs[0]["cls_color"]), ("cube", "red"))
        self.assertIsNone(blobs[1]["cls_shape"])      # 得分太低
        self.assertIsNone(blobs[2]["cls_color"])
        book = self.bl.BinBook()
        acc = self.cs.make_accept(book, {("cube", "red")})
        self.assertTrue(acc(blobs[0]))
        self.assertFalse(acc(blobs[1]))
        self.assertFalse(self.cs.make_accept(book, {("sphere", "red")})(blobs[0]))

    def _env(self, tray, t, fail_first=False):
        cs = self.cs

        class Env:
            allowed = {("cube", "red"), ("sphere", "white"), ("cone", "green")}
            shown = []
            picks = []
            pushes = 0
            miss_left = 1 if fail_first else 0

            def settle(self):
                return True

            def scan(self):
                return [dict(b) for b in tray]

            def choose(self, blobs, missed, accept):
                for b in blobs:
                    if accept(b) and not any(b["m10"] == m for m in missed):
                        return b, 0
                return None, len(blobs)

            def push(self, blobs):
                self.pushes += 1
                return False

            def pick(self, b, slot):
                t[0] += getattr(self, 'step_ms', 9000)
                if self.miss_left:
                    self.miss_left -= 1
                    return False
                tray.remove(next(x for x in tray if x["m10"] == b["m10"]))
                self.picks.append((b["cls_shape"], slot))
                return True

            def show(self, seq, shape, color, total):
                self.shown.append((seq, shape, color, total))
                return True

            def note(self, m):
                pass
        return Env()

    def blob(self, i, shape, color):
        return {"m10": (i, i), "cls_shape": shape, "cls_color": color}

    def test_round_sorts_by_class_and_ends_when_empty(self):
        t = [0]
        clock = self.cs.RunClock(lambda: t[0])
        clock.start()
        tray = [self.blob(1, "cube", "red"), self.blob(2, "sphere", "white"), self.blob(3, "cube", "red"),
                self.blob(4, "cone", "green"), self.blob(5, "tetrahedron", "green")]
        env = self._env(tray, t)
        st = self.cs.run_round(env, clock, self.bl.BinBook())
        self.assertEqual(st["end"], "tray_empty")
        self.assertEqual(st["picked"], 5)
        self.assertEqual([p[1] for p in env.picks], [0, 1, 0, 2, 2])   # 同类同盒，四面体进圆锥盒
        self.assertEqual(env.shown[-1], (5, "cone", "green", 5))

    def test_round_stops_at_time_and_skips_unknown(self):
        t = [0]
        clock = self.cs.RunClock(lambda: t[0])
        clock.start()
        tray = [self.blob(i, ("cube", "sphere", "cone")[i % 3], ("red", "white", "green")[i % 3]) for i in range(1, 13)]
        env = self._env(tray, t)
        env.step_ms = 30000
        st = self.cs.run_round(env, clock, self.bl.BinBook())
        self.assertEqual(st["end"], "time_up")
        self.assertEqual(st["picked"], 6)
        # 每盒最多 4 件：第 5 个同类块不抓，剩下的都挑不出来
        t2 = [0]
        c2 = self.cs.RunClock(lambda: t2[0])
        c2.start()
        tray2 = [self.blob(i, "cube", "red") for i in range(1, 7)] + [self.blob(9, "cube", None)]
        env2 = self._env(tray2, t2)
        st2 = self.cs.run_round(env2, c2, self.bl.BinBook())
        self.assertEqual(st2["picked"], 4)
        self.assertEqual(st2["end"], "nothing_pickable")

    def test_miss_not_committed(self):
        t = [0]
        clock = self.cs.RunClock(lambda: t[0])
        clock.start()
        tray = [self.blob(1, "cube", "red")]
        env = self._env(tray, t, fail_first=True)
        book = self.bl.BinBook()
        st = self.cs.run_round(env, clock, book)
        self.assertEqual(st["missed"], 1)
        self.assertEqual(book.counts, {})            # 夹空不记账
        self.assertEqual(st["end"], "nothing_pickable")


if __name__ == "__main__":
    unittest.main()
