"""Tests for the ASCII STM32 link used by the MaixCAM calibration app."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "maixcam" / "apps" / "calib_points"))

from stm32_link import LinkError, Stm32Link  # noqa: E402


class FakeClock:
    def __init__(self):
        self.t = 0

    def now(self):
        return self.t

    def sleep(self, ms):
        self.t += ms


class FakeStm32:
    """Answers like f103_remote: scripted replies keyed by command prefix."""

    def __init__(self, link_ref, replies):
        self.link_ref = link_ref
        self.replies = replies
        self.sent = []

    def read(self, n):
        return b""

    def write(self, data):
        line = data.decode().rstrip("\n")
        self.sent.append(line)
        for key, reply in self.replies:
            if line.startswith(key):
                if reply is not None:
                    self.link_ref[0].feed(reply.encode())
                return


def make(replies):
    clock = FakeClock()
    ref = [None]
    dev = FakeStm32(ref, replies)
    link = Stm32Link(dev, clock.now, clock.sleep, start_thread=False)
    ref[0] = link
    return link, dev, clock


class LinkTests(unittest.TestCase):
    def test_move_abs_waits_for_done_and_formats_command(self):
        link, dev, _ = make([("GX", "DONE\n")])
        link.move_abs(1250.4, -300)
        self.assertEqual(dev.sent, ["GX,1250,-300"])

    def test_jog_format_includes_sign(self):
        link, dev, _ = make([("JX", "DONE\n"), ("JY", "DONE\n")])
        link.jog("X", 37)
        link.jog("Y", -10)
        self.assertEqual(dev.sent, ["JX+37", "JY-10"])

    def test_err_raises(self):
        link, _, _ = make([("GX", "ERR\n")])
        with self.assertRaises(LinkError):
            link.move_abs(99999, 0)

    def test_timeout_raises(self):
        link, _, clock = make([("GX", None)])
        with self.assertRaises(LinkError):
            link.move_abs(10, 10, timeout_ms=200)
        self.assertGreaterEqual(clock.t, 200)

    def test_query_pos_parses_and_skips_heartbeat(self):
        link, _, _ = make([("PS", "READY\nPOS,1234,-56,2\n")])
        self.assertEqual(link.query_pos(), (1234, -56, 2))

    def test_query_sv(self):
        link, _, _ = make([("SQ", "SV,1500,1420,1900\n")])
        self.assertEqual(link.query_sv(), (1500, 1420, 1900))

    def test_split_lines_across_reads(self):
        link, _, _ = make([])
        link.feed(b"PO")
        link.feed(b"S,1,2,3\nOK")
        self.assertEqual(link.poll(), ["POS,1,2,3"])
        link.feed(b"\n")
        self.assertEqual(link.poll(), ["OK"])
        self.assertEqual(link.pos, (1, 2, 3))

    def test_stale_lines_before_command_are_discarded(self):
        link, _, _ = make([("SP2", "OK\n")])
        link.feed(b"DONE\n")  # stale reply from an earlier jog
        link.servo(2, 1400)    # must wait for its own OK, not reuse the stale DONE

    def test_alive_window(self):
        link, _, clock = make([])
        self.assertFalse(link.alive())
        link.feed(b"READY\n")
        link.poll()
        self.assertTrue(link.alive())
        clock.t += 5000
        self.assertFalse(link.alive())

    def test_idle_link_sends_en_before_next_motion(self):
        # 11-30：固件断联停机给驱动器发了刹车，恢复后不解除 -> 电机不动、记账照加。
        link, dev, clock = make([("EN", "OK\n"), ("GX", "DONE\n"), ("JX", "DONE\n"),
                                 ("PS", "POS,0,0,0\n"), ("ST", "OK\n")])
        link.move_abs(100, 0)                       # fresh link: the app sent EN itself
        clock.t += 1000
        link.jog("X", 20)                           # heartbeat-fresh: no EN
        self.assertEqual(dev.sent, ["GX,100,0", "JX+20"])
        clock.t += 3000
        link.query_pos()                            # not a motion command: no EN
        self.assertEqual(dev.sent[-1], "PS")
        clock.t += 3000
        link.jog("X", 20)
        self.assertEqual(dev.sent[-2:], ["EN", "JX+20"])
        link.command("ST")
        clock.t += 5000
        link.jog("X", 20)                           # never clear our own e-stop
        self.assertEqual(dev.sent[-2:], ["ST", "JX+20"])


if __name__ == "__main__":
    unittest.main()
