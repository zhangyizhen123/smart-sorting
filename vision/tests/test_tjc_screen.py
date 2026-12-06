import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "maixcam", "display"))

from display_map import DISPLAY_ORDER, image_filename, item_name, pic_id  # noqa: E402
from tjc_screen import TERM, TjcScreen  # noqa: E402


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


if __name__ == "__main__":
    unittest.main()
