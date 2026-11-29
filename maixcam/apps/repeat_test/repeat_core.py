#!/usr/bin/env python3
"""天车重复定位测试（在 MaixCAM 上运行，先退出 calib_points / pick_place 释放串口和相机）

  python3 repeat_test.py [--n 10] [--out /root/sorting/repeat] [--jg]

  读取 /root/sorting/calib/machine_calib.json，取标定点的中心作为参考点 R、
  再取离 R 约 60 mm 的点 A（都在相机视野和标定范围内），升降先到高位 SAFE_US。
  依次做三组测试，每组前后各在 R 拍一张照片：
    gx_slow : GX 往返 R<->A n 次，每次 DONE 之后再等 800 ms（给驱动器斜坡留时间）
    gx_fast : 同上，但 DONE 之后立刻发下一条（现有 app 的做法）
    jg      : 只在加 --jg 时做。每次 JGX+ 连续点动 0.8 s 后 JGS，再 GX 回 R。原固件按时间估算连续点动位置，
              每次往 X− 漂约 4 mm，10 次约 40 mm——做完记账已经不可信，所以 jg 组做完不回停靠点，
              必须重新对零后才能再跑任何 GX（11-29 连跑三遍未对零，累计漂约 120 mm，回停靠点时撞墙）。
  另拍 bg.jpg（夹爪在停靠点，不在画面里）和 far.jpg（夹爪在 A，用来换算像素/mm）。
  照片拿到电脑上用 vision/scripts/analyze_repeat.py 算夹爪偏移。

  退出保护（2026-11-29 事故后加）：不管是正常结束、串口超时、Ctrl+C，还是 ssh 断开
  （SIGHUP）/被 kill（SIGTERM），都会进 safe_stop：先 JGS 停连续点动、恢复默认软限位；
  没正常跑完的再发 ST 急停锁存，让天车和转盘停在原地（下一个 app 启动时会先发 EN）。
  不碰舵机：本测试只设过 SP2（高位），乱写舵机反而会让夹爪动。
"""

import json
import os
import signal
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, "/maixapp/apps/calib_points")

from maix import camera, pinmap, time, uart  # noqa: E402

from stm32_link import LinkError, Stm32Link  # noqa: E402

CALIB = "/root/sorting/calib/machine_calib.json"
SAFE_US = 1700   # 升降高位（calib_points 每次拍照前都抬到 1700 再走 GX）；不读 JSON，那里的 SAFE 可能记错
DEFAULT_SL = "SL,0,1930,-500,900"


class Interrupted(Exception):
    pass


def _on_signal(signum, frame):
    raise Interrupted("signal %d" % signum)


def install_signal_handlers():
    """ssh 断开（SIGHUP）、kill（SIGTERM）、Ctrl+C 都变成异常，保证 finally 里的 safe_stop 会执行。"""
    for name in ("SIGTERM", "SIGHUP", "SIGINT"):
        sig = getattr(signal, name, None)
        if sig is None:
            continue
        try:
            signal.signal(sig, _on_signal)
        except (ValueError, OSError):   # 不在主线程（例如从 app 里调用）时不能装
            pass


def safe_stop(link, finished, log=None):
    """退出前一定执行。每条指令都单独 try，STM32 不回应也不会卡住。返回实际发出的指令。"""
    cmds = ["JGS", DEFAULT_SL, "LM1"]
    if not finished:
        cmds.append("ST")
    sent = []
    for c in cmds:
        try:
            reply = link.command(c, timeout_ms=400)
        except Exception as e:  # noqa: BLE001 - 清理阶段什么错都不能再往外抛
            reply = "no reply (%s)" % e
        sent.append(c)
        if log:
            log("safe_stop", c, "->", reply)
    return sent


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
    return run(n, out, jg="--jg" in args)


def run(n=10, out="/root/sorting/repeat", status=None, jg=False):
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
        log.write(s + "\n")
        log.flush()
        try:   # ssh 断开后 print 会抛 BrokenPipeError，不能让它打断清理
            print(s, flush=True)
            if status:
                status(s)
        except Exception:  # noqa: BLE001
            pass

    link.log = lambda *a: log.write(" ".join(str(x) for x in a) + "\n")
    finished = False
    try:
        _run_motion(link, cal, R, A, lim, n, out, L, jg)
        finished = True
        if jg:
            L("WARNING: JG group done - position bookkeeping is no longer trusted. Re-zero (mark + ZERO x2) before any GX.")
    finally:
        safe_stop(link, finished, L)
        L("done" if finished else "aborted: stopped (ST latched, send EN or MD to clear)")
        link.stop = True
        log.flush()
        os.fsync(log.fileno())
        log.close()
    return 0


def _run_motion(link, cal, R, A, lim, n, out, L, jg=False):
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

    if not jg:
        gx((cal["park_x10"], cal["park_y10"]), 800)
        return

    idle(800)
    snap("jg_before")
    for _ in range(n):
        link.command("JGX+", expect=("OK",), timeout_ms=1000)
        time.sleep_ms(800)
        link.write("JGS")
        idle(600)
        gx(R, 800)
    snap("jg_after")
    # 不回停靠点：记账已漂移，停在 R（工作区中部）最安全


if __name__ == "__main__":
    install_signal_handlers()
    try:
        sys.exit(main())
    except LinkError as e:
        print("LINK ERROR", e)
        if "NOZERO" in str(e):
            print("STM32 has not been zeroed since power-on: open calib_points, jog to the mark, press ZERO twice")
        sys.exit(2)
    except Interrupted as e:
        print("INTERRUPTED", e)
        sys.exit(3)
