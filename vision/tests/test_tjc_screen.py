import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "maixcam", "display"))

from display_map import (  # noqa: E402
    BG_GRID_PIC_ID,
    BLANK_PIC_ID,
    DISPLAY_ORDER,
    image_filename,
    item_name,
    normalize_key,
    pic_id,
    safe_item_name,
    safe_pic_id,
)
from tjc_screen import GRID_BCO_ACTIVE, GRID_BCO_NORMAL, TERM, TjcGridScreen, TjcScreen  # noqa: E402


class FakeDev:
    def __init__(self, reply=b"\x66\x00\xff\xff\xff"):
        self.sent = []
        self.reply = reply
        self.pending = b""

    def write(self, data):
        self.sent.append(data)
        if data.startswith(b"sendme"):
            self.pending += self.reply

    def read(self, n):
        out, self.pending = self.pending[:n], self.pending[n:]
        return out


class Clock:
    def __init__(self):
        self.t = 0

    def now(self):
        return self.t

    def sleep(self, ms):
        self.t += ms


class DisplayMapTest(unittest.TestCase):
    def test_ids_unique_and_names(self):
        self.assertEqual(len(DISPLAY_ORDER), 16)
        self.assertEqual(sorted(pic_id(s, c) for s, c in DISPLAY_ORDER), list(range(16)))
        self.assertEqual(item_name("cube", "red"), "红色正方体")
        self.assertEqual(image_filename("cone", "white"), "08_cone_white.png")
        with self.assertRaises(KeyError):
            pic_id("hex_prism", "red")

    def test_images_exist(self):
        d = os.path.join(os.path.dirname(__file__), "..", "..", "maixcam", "display", "images")
        for s, c in DISPLAY_ORDER:
            self.assertTrue(os.path.exists(os.path.join(d, image_filename(s, c))))

    def test_grid_images_and_preview_exist(self):
        from PIL import Image

        d = os.path.join(os.path.dirname(__file__), "..", "..", "maixcam", "display", "images_grid")
        for s, c in DISPLAY_ORDER:
            with Image.open(os.path.join(d, image_filename(s, c))) as im:
                self.assertEqual(im.size, (64, 64))
        for fname, size in (("16_blank.png", (64, 64)), ("17_bg_grid.png", (480, 272)), ("preview_grid.png", (480, 272))):
            with Image.open(os.path.join(d, fname)) as im:
                self.assertEqual(im.size, size, fname)

    def test_aliases_and_safe_helpers(self):
        self.assertEqual(normalize_key("tetrahedron", "blue"), ("cone", "qing"))
        self.assertEqual(safe_pic_id("cube", "blue"), 3)
        self.assertEqual(safe_item_name("cube", "blue"), "蓝色正方体")
        self.assertEqual(safe_pic_id("tetrahedron", "green"), 10)
        self.assertEqual(safe_item_name("tetrahedron", "green"), "绿色圆锥")
        self.assertEqual(safe_pic_id("hex_prism", "cyan"), BLANK_PIC_ID)
        self.assertEqual(safe_item_name("hex_prism", "cyan"), "青色正六棱柱")

    def test_pick_place_copies_match_display_originals(self):
        root = os.path.join(os.path.dirname(__file__), "..", "..", "maixcam")
        for fname in ("display_map.py", "tjc_screen.py"):
            with open(os.path.join(root, "display", fname), "rb") as f:
                src = f.read()
            with open(os.path.join(root, "apps", "pick_place", fname), "rb") as f:
                dst = f.read()
            self.assertEqual(src, dst, fname)


class ScreenTest(unittest.TestCase):
    def make(self, **kw):
        clk = Clock()
        dev = FakeDev(**kw)
        return TjcScreen(dev, clk.now, clk.sleep), dev

    def test_show_item_commands(self):
        scr, dev = self.make()
        self.assertTrue(scr.show_item(3, "cube", "red", 2))
        self.assertEqual(dev.sent, [
            b"n0.val=3" + TERM,
            "t0.txt=\"红色正方体\"".encode("gbk") + TERM,
            b"p0.pic=1" + TERM,
            b"n1.val=2" + TERM,
            b"sendme" + TERM,
        ])

    def test_timeout_when_screen_silent(self):
        scr, _ = self.make(reply=b"")
        self.assertFalse(scr.show_item(1, "sphere", "qing", 1, timeout_ms=100))

    def test_blind_mode_does_not_wait_for_ack(self):
        clk = Clock()
        dev = FakeDev(reply=b"")
        scr = TjcScreen(dev, clk.now, clk.sleep, blind=True)
        self.assertTrue(scr.show_item(1, "cube", "red", 1))
        self.assertNotIn(b"sendme" + TERM, dev.sent)
        self.assertEqual(clk.t, 150)

    def test_no_confirm(self):
        scr, dev = self.make(reply=b"")
        self.assertTrue(scr.show_item(1, "sphere", "qing", 1, confirm=False))
        self.assertNotIn(b"sendme" + TERM, dev.sent)


class GridScreenTest(unittest.TestCase):
    def make(self, blind=False, **kw):
        clk = Clock()
        dev = FakeDev(**kw)
        return TjcGridScreen(dev, clk.now, clk.sleep, blind=blind), dev, clk

    def test_reset_clears_top_and_all_six_bins(self):
        scr, dev, clk = self.make(blind=True)
        self.assertTrue(scr.reset(total=0))
        self.assertEqual(clk.t, 550)
        self.assertEqual(dev.sent[:3], [b"n0.val=0" + TERM, b't0.txt=""' + TERM, b"n1.val=0" + TERM])
        for k in range(1, 7):
            self.assertIn(("p%d.pic=%d" % (k, BLANK_PIC_ID)).encode("gbk") + TERM, dev.sent)
            self.assertIn(('t%d.txt=""' % k).encode("gbk") + TERM, dev.sent)
            self.assertIn(('c%d.txt=""' % k).encode("gbk") + TERM, dev.sent)
            self.assertIn(("t%d.bco=%d" % (k, GRID_BCO_NORMAL)).encode("gbk") + TERM, dev.sent)
            self.assertIn(("c%d.bco=%d" % (k, GRID_BCO_NORMAL)).encode("gbk") + TERM, dev.sent)

    def test_show_bin_updates_cell_switches_highlight_and_full_label(self):
        scr, dev, clk = self.make(blind=True)
        self.assertTrue(scr.show_bin(1, 1, "cube", "blue", count=2, total=2))
        self.assertEqual(clk.t, 250)
        self.assertIn(b"p1.pic=3" + TERM, dev.sent)
        self.assertIn('t1.txt="蓝色正方体"'.encode("gbk") + TERM, dev.sent)
        self.assertIn('c1.txt="2/4 件"'.encode("gbk") + TERM, dev.sent)
        self.assertIn(("t1.bco=%d" % GRID_BCO_ACTIVE).encode("gbk") + TERM, dev.sent)
        self.assertIn(("c1.bco=%d" % GRID_BCO_ACTIVE).encode("gbk") + TERM, dev.sent)

        dev.sent.clear()
        self.assertTrue(scr.show_bin(2, 2, "tetrahedron", "red", count=4, total=6))
        self.assertIn(b"n0.val=2" + TERM, dev.sent)
        self.assertIn(b"n1.val=6" + TERM, dev.sent)
        self.assertIn(b"p2.pic=9" + TERM, dev.sent)
        self.assertIn('c2.txt="4/4 满"'.encode("gbk") + TERM, dev.sent)
        self.assertIn(("t1.bco=%d" % GRID_BCO_NORMAL).encode("gbk") + TERM, dev.sent)
        self.assertIn(("c1.bco=%d" % GRID_BCO_NORMAL).encode("gbk") + TERM, dev.sent)
        self.assertIn(("t2.bco=%d" % GRID_BCO_ACTIVE).encode("gbk") + TERM, dev.sent)
        self.assertIn(("c2.bco=%d" % GRID_BCO_ACTIVE).encode("gbk") + TERM, dev.sent)
        self.assertEqual(BG_GRID_PIC_ID, 17)

    def test_show_bin_rejects_invalid_bin_and_show_top_works(self):
        scr, dev, clk = self.make(blind=True)
        with self.assertRaises(ValueError):
            scr.show_bin(1, 0, "cube", "red", 1, 1)
        with self.assertRaises(ValueError):
            scr.show_bin(1, 7, "cube", "red", 1, 1)
        self.assertTrue(scr.show_top(3, "sphere", "qing", total=3))
        self.assertEqual(clk.t, 120)
        self.assertEqual(dev.sent, [
            b"n0.val=3" + TERM,
            't0.txt="蓝色球"'.encode("gbk") + TERM,
            b"n1.val=3" + TERM,
        ])


if __name__ == "__main__":
    unittest.main()
