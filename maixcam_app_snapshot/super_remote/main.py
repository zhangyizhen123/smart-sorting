#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
超级遥控器  ——  X / Y 天车  +  转盘每次 60°

  相机 --UART0(A28/A29)--> STM32 --USART2/3--> 三台 PD42S1（地址 01/02/03）

  点动手感:
      单击方向键  -> 走 1mm（JX/JY 单步，到位才回 DONE）
      按住方向键  -> 250ms 后转"连动"(JGX+ 等)，STM32 每 40ms 推进 0.5mm，
                     段与段首尾相接，看起来是连续走；松手发 JGS 停

  软限位:
      LIM 键切换。ON  = 只能在 0 ~ 280mm 内走（防撞）
                    OFF = 可走到 ±300mm，用于手动挪到左下角对 0 点
      对零流程: LIM 关 -> 挪到左下角 -> ZERO -> LIM 开

  屏幕: 顶部状态 / 三行读数 / 十字键 / 底部 6 键
"""

import threading
import traceback

from maix import app, display, image, touchscreen, time, uart, pinmap

UART_DEV = "/dev/ttyS0"
BAUD     = 115200

STEP_10   = 10        # 单击点动 1.0mm（单位 0.1mm）
HOLD_MS   = 120       # 按住多久判定为连动(要快, 否则起步会等)
TT_COOL   = 700       # 转盘按键冷却（一次 60° 约 0.5s）
CMD_TMO   = 3000      # 单步等回复超时
HEART_MS  = 500       # 空闲心跳
POS_MS    = 400
DRAW_MS   = 150

LOG = "/root/super_remote.log"

_ticks = getattr(time, "ticks_ms", None)
if _ticks is not None:
    def now_ms():
        return int(_ticks())
else:
    _ts = getattr(time, "time_s", None)

    def now_ms():
        return int(_ts() * 1000) if _ts is not None else 0


def log(*a):
    try:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(" ".join(str(x) for x in a) + "\n")
    except Exception:
        pass


class Link:
    def __init__(self, dev):
        self.dev = dev
        self.lock = threading.Lock()
        self.buf = b""
        self.carry = b""
        self.busy = False
        self.sent_ms = 0
        self.last_rx = 0
        self.stop = False
        self.thread = threading.Thread(target=self._rx, daemon=True)
        self.thread.start()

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
                time.sleep_ms(10)

    def poll(self):
        with self.lock:
            raw, self.buf = self.buf, b""
        out = []
        if not raw:
            return out
        parts = (self.carry + raw).split(b"\n")
        self.carry = parts[-1]
        for p in parts[:-1]:
            s = p.strip()
            if s:
                out.append(s.decode("ascii", "ignore"))
        return out

    def _write(self, s):
        try:
            with self.lock:
                self.dev.write((s + "\n").encode())
            return True
        except Exception as e:
            log("write", s, e)
            return False

    def step(self, s):
        if self.busy:
            return False
        if not self._write(s):
            return False
        if self.alive():
            self.busy = True
            self.sent_ms = now_ms()
        return True

    def raw(self, s):
        return self._write(s)

    def on_reply(self):
        self.last_rx = now_ms()
        self.busy = False

    def tick(self):
        if self.busy and (now_ms() - self.sent_ms) > CMD_TMO:
            self.busy = False
            return True
        return False

    def alive(self):
        return (now_ms() - self.last_rx) < 1500


def layout(W, H):
    sc = 2 if W >= 480 else 1
    gap = 8
    bottom_h = max(64, int(H * 0.16))
    top = 150
    avail = H - bottom_h - 20 - top
    kh = int((avail - gap) / 2)
    if kh > 96:
        kh = 96
    if kh < 50:
        kh = 50
    kw = int(kh * 1.45)
    cx = W // 2
    dtop = top + int((avail - (2 * kh + gap)) / 2)
    up    = (cx - kw // 2, dtop, kw, kh)
    down  = (cx - kw // 2, dtop + kh + gap, kw, kh)
    left  = (cx - kw // 2 - gap - kw, dtop + kh + gap, kw, kh)
    right = (cx + kw // 2 + gap, dtop + kh + gap, kw, kh)

    n = 6
    g = 5
    b2w = int((W - g * (n + 1)) / n)
    y2 = H - bottom_h - 12
    keys = [(g + i * (b2w + g), y2, b2w, bottom_h) for i in range(n)]
    return sc, (up, down, left, right), keys


def build(W, H, pos, slot, mode, alive, acc, lim):
    img = image.Image(W, H)
    img.draw_rect(0, 0, W, H, image.COLOR_BLACK, -1)
    sc, dpad, keys = layout(W, H)

    img.draw_string(12, 8, "SUPER REMOTE", image.COLOR_WHITE, sc)
    img.draw_string(W - 3 * 30, 8, mode,
                    image.COLOR_GREEN if mode == "MD" else image.COLOR_YELLOW, sc)
    img.draw_string(W - 3 * 40, 8 + 2 * 20, "LINK",
                    image.COLOR_GREEN if alive else image.COLOR_RED, sc)

    img.draw_string(14, 42, "X = %6.1f mm" % (pos[0] / 10.0), image.COLOR_WHITE, sc)
    img.draw_string(14, 74, "Y = %6.1f mm" % (pos[1] / 10.0), image.COLOR_WHITE, sc)
    img.draw_string(14, 106, "SLOT = %d / 6" % slot, image.COLOR_WHITE, sc)
    if acc:
        img.draw_string(14, 136, acc, image.COLOR_RED, 1)
    else:
        img.draw_string(14, 136, "LIM ON (0-280mm)" if lim else "LIM OFF (free)",
                        image.COLOR_GREEN if lim else image.COLOR_RED, 1)

    for r, txt, col in ((dpad[0], "Y+", image.COLOR_GREEN), (dpad[1], "Y-", image.COLOR_GREEN),
                        (dpad[2], "X-", image.COLOR_BLUE), (dpad[3], "X+", image.COLOR_BLUE)):
        img.draw_rect(r[0], r[1], r[2], r[3], col, 3)
        img.draw_string(r[0] + int(r[2] * 0.26), r[1] + int(r[3] * 0.30), txt,
                        image.COLOR_WHITE, sc)

    labels = (("T-60", image.COLOR_YELLOW), ("T+60", image.COLOR_YELLOW),
              ("ZERO", image.COLOR_WHITE), ("HOME", image.COLOR_GREEN),
              ("LIM ON" if lim else "LIM OFF",
               image.COLOR_GREEN if lim else image.COLOR_RED),
              ("EXIT", image.COLOR_RED))
    for i, (txt, col) in enumerate(labels):
        r = keys[i]
        img.draw_rect(r[0], r[1], r[2], r[3], col, 2)
        img.draw_string(r[0] + 5, r[1] + 10, txt, col, 1)

    return img, dpad, keys


def hit(x, y, r):
    return (r[0] <= x < r[0] + r[2]) and (r[1] <= y < r[1] + r[3])


STEP_CMD = {"X+": "JX+%d" % STEP_10, "X-": "JX-%d" % STEP_10,
            "Y+": "JY+%d" % STEP_10, "Y-": "JY-%d" % STEP_10}
CONT_CMD = {"X+": "JGX+", "X-": "JGX-", "Y+": "JGY+", "Y-": "JGY-"}


def main():
    log("=== super_remote start ===")

    pinmap.set_pin_function("A28", "UART0_TX")
    pinmap.set_pin_function("A29", "UART0_RX")

    disp = display.Display()
    W, H = disp.width(), disp.height()
    log("display", W, H)
    ts = touchscreen.TouchScreen()

    dev = uart.UART(UART_DEV, BAUD)
    link = Link(dev)
    time.sleep_ms(300)
    link.raw("MD")
    link.raw("PS")
    link.raw("LM?")

    px, py, slot = 0, 0, 0
    mode = "MD"
    lim = True
    acc = ""
    held = None
    hold_t0 = 0
    hold_state = 0
    last_tt = 0
    last_jg = 0
    jog_err = False
    last_beat = last_pos = last_draw = 0

    img, dpad, keys = build(W, H, (px, py), slot, mode, False, "", lim)
    disp.show(img)

    while not app.need_exit():
        now = now_ms()

        for line in link.poll():
            link.on_reply()
            if line.startswith("POS,"):
                p = line.split(",")
                if len(p) == 4:
                    try:
                        px, py, slot = int(p[1]), int(p[2]), int(p[3])
                    except Exception:
                        pass
            elif line == "LM1":
                lim = True
                acc = ""
            elif line == "LM0":
                lim = False
                acc = ""
            elif line in ("OK", "DONE", "READY"):
                acc = ""
            elif line.startswith("ERR"):
                acc = "ERR: 到限位 / 自动模式 / 驱动器异常"
                jog_err = True

        if link.tick():
            acc = "LINK TIMEOUT"

        x, y, pressed = ts.read()
        cur = None
        if pressed:
            for name, r in (("Y+", dpad[0]), ("Y-", dpad[1]),
                            ("X-", dpad[2]), ("X+", dpad[3])):
                if hit(x, y, r):
                    cur = name
            for i, r in enumerate(keys):
                if hit(x, y, r):
                    cur = "K%d" % i
            if 10 <= y <= 10 + 3 * 22 and x > W - 4 * 30:
                cur = "MODE"

        # ---- 一次性按键: ZERO / HOME / LIM / EXIT ----
        if pressed and cur in ("K2", "K3", "K4", "K5", "MODE"):
            if cur == "K2":
                link.raw("ZH")
                px = py = 0
                slot = 0
            elif cur == "K3":
                link.raw("GH")
                px = py = 0
            elif cur == "K4":
                lim = not lim
                link.raw("LM1" if lim else "LM0")
            elif cur == "K5":
                link.raw("JGS")
                link.raw("ST")
                break
            elif cur == "MODE":
                mode = "AT" if mode == "MD" else "MD"
                link.raw("AT" if mode == "AT" else "MD")
            time.sleep_ms(300)

        # ---- 转盘: 按一下走 60° ----
        if pressed and cur in ("K0", "K1"):
            if now - last_tt > TT_COOL:
                last_tt = now
                link.raw("RT-1" if cur == "K0" else "RT+1")
                time.sleep_ms(40)

        # ---- 方向键: 短按=1mm 单步; 按住=连长走(按下时不先走单步, 否则起步会顿一下) ----
        if cur != held:
            if hold_state == 2:
                link.raw("JGS")            # 松手/换向 -> 刹车
            elif (hold_state == 0) and (held in STEP_CMD):
                link.step(STEP_CMD[held])  # 短按松手, 补一个 1mm 单步
            held = cur
            hold_t0 = now
            hold_state = 0
        elif (hold_state == 0) and (cur in CONT_CMD) and (now - hold_t0 >= HOLD_MS):
            link.raw(CONT_CMD[cur])        # 按住 -> 直接连长走, 起步就是一条平滑曲线
            hold_state = 2
            last_jg = now

        if (not link.busy) and (now - last_beat > HEART_MS):
            last_beat = now
            link.raw("?")
        if (not link.busy) and (now - last_pos > POS_MS):
            last_pos = now
            link.raw("PS")

        if now - last_draw > DRAW_MS:
            last_draw = now
            img, dpad, keys = build(W, H, (px, py), slot, mode, link.alive(),
                                    acc, lim)
            disp.show(img)

        time.sleep_ms(20)

    try:
        link.raw("JGS")
        link.raw("ST")
    except Exception:
        pass
    link.stop = True
    time.sleep_ms(100)
    log("=== super_remote exit ===")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log("fatal:\n" + traceback.format_exc())
