#!/usr/bin/env python3
"""天车重复定位测试（在 MaixCAM 上运行，先退出 calib_points / pick_place 释放串口和相机）

  python3 repeat_test.py [--n 10] [--out /root/sorting/repeat]

  读取 /root/sorting/calib/machine_calib.json，取标定点的中心作为参考点 R、
  再取离 R 约 60 mm 的点 A（都在相机视野和标定范围内），升降先到高位 SAFE_US。
  依次做三组测试，每组前后各在 R 拍一张照片：
    gx_slow : GX 往返 R<->A n 次，每次 DONE 之后再等 800 ms（给驱动器斜坡留时间）
    gx_fast : 同上，但 DONE 之后立刻发下一条（现有 app 的做法）
    jg      : 每次 JGX+ 连续点动 0.8 s 后 JGS，再 GX 回 R（连续点动的位置是固件按时间估算的）
  另拍 bg.jpg（夹爪在停靠点，不在画面里）和 far.jpg（夹爪在 A，用来换算像素/mm）。
  照片拿到电脑上用 vision/scripts/analyze_repeat.py 算夹爪偏移。
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, "/maixapp/apps/calib_points")

from maix import camera, pinmap, time, uart  # noqa: E402

from stm32_link import LinkError, Stm32Link  # noqa: E402

CALIB = "/root/sorting/calib/machine_calib.json"
SAFE_US = 1700   # 升降高位（calib_points 每次拍照前都抬到 1700 再走 GX）；不读 JSON，那里的 SAFE 可能记错


def now_ms():
    return int(time.ticks_ms())


def main():
    n = 10
    out = "/root/sorting/repeat"
    args = sys.argv[1:]
    if "--n" in args:
        n = int(args[args.index("--n") + 1])
    if "--out" in args:
        out = args[args.index("--out") + 1]
    return run(n, out)


def run(n=10, out="/root/sorting/repeat", status=None):
    os.makedirs(out, exist_ok=True)
    with open(CALIB, encoding="utf-8") as f:
        cal = json.load(f)
    with open(out + "/machine_calib.json", "w", encoding="utf-8") as f:
        json.dump(cal, f)
    pts = [(p["machine_x10"], p["machine_y10"]) for p in cal["points"]]
    if len(pts) < 4 or cal.get("park_x10") is None:
        print("calib incomplete")
        return 1
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    R = (int(sum(xs) / len(xs)), int(sum(ys) / len(ys)))
    A = (max(min(R[0] + 600, max(xs)), min(xs)), max(min(R[1] + 300, max(ys)), min(ys)))
    if A == R:
        A = (max(xs), max(ys))
    lim = (min(xs + [cal["park_x10"], 0]) - 50, max(xs + [cal["park_x10"], 1930]) + 50,
           min(ys + [cal["park_y10"], -500]) - 50, max(ys + [cal["park_y10"], 900]) + 50)

    pinmap.set_pin_function("A28", "UART0_TX")
    pinmap.set_pin_function("A29", "UART0_RX")
    link = Stm32Link(uart.UART("/dev/ttyS0", 115200), now_ms, time.sleep_ms)
    log = open(out + "/log.txt", "w")

    def L(*a):
        s = " ".join(str(x) for x in a)
        print(s)
        if status:
            status(s)
        log.write(s + "\n")
        log.flush()

    link.log = lambda *a: log.write(" ".join(str(x) for x in a) + "\n")
    cam = camera.Camera(640, 480)

    def snap(name):
        img = None
        for _ in range(6):
            img = cam.read()
        img.save("%s/%s.jpg" % (out, name))
        L("snap", name, "pos", link.query_pos())

    def idle(ms):
        t0 = now_ms()
        while now_ms() - t0 < ms:
            link.write("?")
            time.sleep_ms(min(500, ms))

    def gx(p, extra):
        link.command("GX,%d,%d" % p, expect=("DONE",), timeout_ms=15000)
        if extra:
            idle(extra)

    for c in ("EN", "MD", "SL,%d,%d,%d,%d" % lim, "LM1"):
        link.command(c, timeout_ms=1000)
    # 升降慢慢抬到高位（每 60 ms 走 20 us），避免舵机瞬间大电流
    try:
        cur = (link.query_sv() or (0, SAFE_US, 0))[1] or SAFE_US
    except LinkError:
        cur = SAFE_US
    while cur != SAFE_US:
        cur = min(SAFE_US, cur + 20) if cur < SAFE_US else max(SAFE_US, cur - 20)
        link.servo(2, cur)
        time.sleep_ms(60)
    idle(800)
    L("R", R, "A", A, "lim", lim, "n", n)
    gx((cal["park_x10"], cal["park_y10"]), 800)
    snap("bg")
    gx(A, 800)
    snap("far")
    gx(R, 800)

    for name, extra in (("gx_slow", 800), ("gx_fast", 0)):
        idle(800)
        snap(name + "_before")
        t0 = now_ms()
        for _ in range(n):
            gx(A, extra)
            gx(R, extra)
        L(name, "cycles", n, "ms", now_ms() - t0)
        idle(1200)
        snap(name + "_after")

    idle(800)
    snap("jg_before")
    for _ in range(n):
        link.command("JGX+", expect=("OK",), timeout_ms=1000)
        time.sleep_ms(800)
        link.write("JGS")
        idle(600)
        gx(R, 800)
    snap("jg_after")

    gx((cal["park_x10"], cal["park_y10"]), 800)
    link.command("SL,0,1930,-500,900", timeout_ms=1000)
    L("done")
    link.stop = True
    log.close()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except LinkError as e:
        print("LINK ERROR", e)
        sys.exit(2)
