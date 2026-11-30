#!/usr/bin/env python3
"""MaixCAM 死机排查：按阶段执行 repeat_test.py 用到的每一步，每步前后打印并 sync，
死机时最后一行就是出事的阶段。另开一个 ssh 跑 `dmesg -w` 把内核日志实时存到电脑。

  python3 crash_probe.py MAX_STAGE
  1 import maix       2 pinmap A28/A29     3 打开 /dev/ttyS0，发 ? 等 READY（不动机械）
  4 camera.Camera(640,480) 读 1.5 s 帧     5 升降每 60 ms 20 us 慢慢到 1700（只动升降）
  6 JX+50 / JX-50（X 走 5 mm 再回来）       7 升降一步跳到 1300 再一步跳回 1700（复现大电流）
"""

import os
import sys
import time as _t

LOG = "/root/crash_probe.log"


def mark(s):
    line = "%.3f %s" % (_t.time(), s)
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")
        f.flush()
        os.fsync(f.fileno())


def mem():
    try:
        with open("/proc/meminfo") as f:
            d = dict(l.split(":", 1) for l in f.read().splitlines() if ":" in l)
        return "MemAvailable%s" % d.get("MemAvailable", "?").strip()
    except Exception as e:
        return "mem? %s" % e


def main():
    top = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    mark("probe start max=%d %s" % (top, mem()))
    mark("stage1 import begin")
    from maix import camera, pinmap, time, uart
    sys.path.insert(0, "/maixapp/apps/calib_points")
    from stm32_link import Stm32Link
    mark("stage1 import end " + mem())
    if top < 2:
        return
    mark("stage2 pinmap begin")
    pinmap.set_pin_function("A28", "UART0_TX")
    pinmap.set_pin_function("A29", "UART0_RX")
    mark("stage2 pinmap end")
    if top < 3:
        return
    mark("stage3 uart begin")
    link = Stm32Link(uart.UART("/dev/ttyS0", 115200), lambda: int(time.ticks_ms()), time.sleep_ms)
    r = link.command("?", expect=("READY",), timeout_ms=1500)
    mark("stage3 uart end reply=%s" % r)
    if top < 4:
        return
    mark("stage4 camera begin " + mem())
    cam = camera.Camera(640, 480)
    t0 = time.ticks_ms()
    n = 0
    while time.ticks_ms() - t0 < 1500:
        cam.read()
        n += 1
    link.write("?")
    mark("stage4 camera end frames=%d %s" % (n, mem()))
    if top < 5:
        return
    mark("stage5 lift ramp begin")
    for c in ("EN", "MD"):
        link.command(c, timeout_ms=1000)
    sv = link.query_sv()
    cur = sv[1] if sv and sv[1] else 1700
    mark("stage5 lift from %d" % cur)
    while cur != 1700:
        cur = min(1700, cur + 20) if cur < 1700 else max(1700, cur - 20)
        link.servo(2, cur)
        time.sleep_ms(60)
    time.sleep_ms(500)
    link.write("?")
    mark("stage5 lift ramp end")
    if top < 6:
        return
    mark("stage6 jog begin")
    link.jog("X", 50)
    time.sleep_ms(300)
    link.jog("X", -50)
    mark("stage6 jog end pos=%s" % (link.query_pos(),))
    if top < 7:
        return
    mark("stage7 lift jump begin")
    link.servo(2, 1300)
    time.sleep_ms(800)
    link.write("?")
    link.servo(2, 1700)
    time.sleep_ms(800)
    mark("stage7 lift jump end")


if __name__ == "__main__":
    try:
        main()
        mark("probe done")
    except Exception as e:
        mark("probe exception %r" % (e,))
        raise
