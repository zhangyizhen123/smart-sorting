"""Line-based ASCII link to the STM32 (same wire format as super_remote/servo_remote).

Commands are ASCII lines ending in "\n"; the STM32 answers one line per command
(OK / DONE / ERR / READY / POS,x,y,slot / SV,a,b,c).  This class adds a blocking
``command`` helper on top of the reader-thread design used by the existing apps,
so calibration steps can wait for DONE before taking a photo.

``dev`` only needs ``read(n) -> bytes`` and ``write(bytes)``; ``clock_ms`` and
``sleep_ms`` are injectable so the class runs under unit tests on a PC.
"""

import threading


class LinkError(Exception):
    pass


class Stm32Link:
    def __init__(self, dev, clock_ms, sleep_ms, start_thread=True):
        self.dev = dev
        self.clock_ms = clock_ms
        self.sleep_ms = sleep_ms
        self.lock = threading.RLock()
        self.buf = b""
        self.carry = b""
        self.pending = []          # parsed lines not yet consumed
        self.last_rx = -10 ** 9
        self.pos = None            # (x10, y10, slot) from the last POS line
        self.sv = None             # (us1, us2, us3) from the last SV line
        self.stop = False
        self.log = None
        if start_thread:
            self.thread = threading.Thread(target=self._rx, daemon=True)
            self.thread.start()

    # ---- low level -------------------------------------------------------
    def _rx(self):
        while not self.stop:
            try:
                d = self.dev.read(64)
            except Exception:
                d = b""
            if d:
                with self.lock:
                    self.buf += d
            else:
                self.sleep_ms(5)

    def feed(self, data):
        """Test hook / manual feed: append received bytes."""
        with self.lock:
            self.buf += data

    def _drain(self):
        with self.lock:
            raw, self.buf = self.buf, b""
        if not raw:
            return
        parts = (self.carry + raw).split(b"\n")
        self.carry = parts[-1]
        for p in parts[:-1]:
            s = p.strip().decode("ascii", "ignore")
            if not s:
                continue
            self.last_rx = self.clock_ms()
            self._track(s)
            self.pending.append(s)

    def _track(self, s):
        if s.startswith("POS,"):
            p = s.split(",")
            if len(p) == 4:
                try:
                    self.pos = (int(p[1]), int(p[2]), int(p[3]))
                except ValueError:
                    pass
        elif s.startswith("SV,"):
            p = s.split(",")
            if len(p) == 4:
                try:
                    self.sv = (int(p[1]), int(p[2]), int(p[3]))
                except ValueError:
                    pass

    def write(self, s):
        if self.log:
            self.log("tx", s)
        with self.lock:
            self.dev.write((s + "\n").encode())

    def poll(self):
        """Return and clear all lines received so far (non-blocking)."""
        self._drain()
        out, self.pending = self.pending, []
        return out

    def alive(self, window_ms=1800):
        return (self.clock_ms() - self.last_rx) < window_ms

    # ---- blocking helpers ------------------------------------------------
    def command(self, s, expect=("OK", "DONE"), timeout_ms=3000, prefix=None):
        """Send one command and wait for its reply.

        Returns the reply line.  ``prefix`` waits for a line starting with it
        (e.g. "POS," for PS).  Raises LinkError on ERR or timeout.  Unrelated
        lines (heartbeat READY, stale POS) are tracked but skipped.
        """
        self.poll()  # discard anything that arrived before this command
        self.write(s)
        t0 = self.clock_ms()
        while self.clock_ms() - t0 <= timeout_ms:
            self._drain()
            while self.pending:
                line = self.pending.pop(0)
                if line.startswith("ERR"):
                    raise LinkError("%s -> %s" % (s, line))
                if prefix is not None:
                    if line.startswith(prefix):
                        return line
                elif line in expect:
                    return line
            self.sleep_ms(5)
        raise LinkError("%s -> timeout (no reply in %d ms)" % (s, timeout_ms))

    def query_pos(self, timeout_ms=1000):
        self.command("PS", prefix="POS,", timeout_ms=timeout_ms)
        return self.pos

    def query_sv(self, timeout_ms=1000):
        self.command("SQ", prefix="SV,", timeout_ms=timeout_ms)
        return self.sv

    def move_abs(self, x10, y10, timeout_ms=8000):
        """Absolute gantry move in 0.1 mm (firmware GX); waits for DONE."""
        self.command("GX,%d,%d" % (int(round(x10)), int(round(y10))),
                     expect=("DONE",), timeout_ms=timeout_ms)

    def jog(self, axis, d10, timeout_ms=8000):
        """Relative jog in 0.1 mm (firmware JX/JY, MD mode only); waits for DONE."""
        if axis not in ("X", "Y"):
            raise ValueError(axis)
        self.command("J%s%+d" % (axis, int(d10)), expect=("DONE",), timeout_ms=timeout_ms)

    def servo(self, ch, us):
        self.command("SP%d,%d" % (int(ch), int(us)), expect=("OK",), timeout_ms=1000)
