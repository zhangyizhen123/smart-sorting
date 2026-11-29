#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
舵机遥控器 v2.4   ——  两个 180° 定位舵机 + 一个 360° 旋转舵机

  CH1 = PA6   上层 360° 旋转   → 按住左右键转，松手停（速度档 300/450/600）
  CH2 = PA7   中间 180° 升降   → 按一下抬高 / 按一下降低（每下走 LIFT_US_STEP）
  CH3 = PB0   下层 180° 夹爪   → OPEN / CLOSE 两个键

  STM32 只做"脉宽桥"，协议三条：
      SP<ch>,<us>   设某一路脉宽(us)，0 = 关掉这一路脉冲
      SQ            查询 -> SV,<us1>,<us2>,<us3>
      SO            三路全关

  舵机定义（标准航模舵机）:
      帧周期 20ms(50Hz)
      180°: 1000us≈0°, 1500us≈90°, 2000us≈180°（标称区间，1us≈0.18°）
      360°: 1500us≈停, 离 1500 越远越快, 越过 1500 换向
"""

import threading
import traceback

from maix import app, display, image, touchscreen, time, uart, pinmap

UART_DEV = "/dev/ttyS0"
BAUD     = 115200
LOG      = "/root/servo_remote.log"
CFG_PATH = "/root/servo_neutral.json"      # CH1 停止点，重启不丢
PRESET_PATH = "/root/servo_lift_presets.json"   # 升降预设高度(us)，重启不丢

# ====================== 可调参数（改这里，不用烧 32） ======================
NEUTRAL = {1: 1500}            # CH1（360°）的"停止点"：完全不转时的脉宽
SPEED_US = 450                 # CH1 默认速度档：停止点 ± 这个值
SPEED_CHOICES = (300, 450, 600)

# ---- CH2 升降（180° 舵机）：先用一个小窗口，你量完真实行程后改这三行 ----
LIFT_US_LOW   = 1450           # 降到最低时的脉宽
LIFT_US_HIGH  = 1550           # 抬到最高时的脉宽
LIFT_US_STEP  = 10             # 按一下改多少 us（10us ≈ 1.8°）
LIFT_US_START = 1500           # 上电/进 App 时停在这里（中位，安全）

# ---- CH3 夹爪（180° 舵机）----
GRIP_OPEN_US  = 1900           # OPEN 的脉宽
GRIP_CLOSE_US = 1300           # CLOSE 的脉宽

# ---- 升降预设高度（us）: 手动点到位后 SAVE，之后一键 GO；文件优先于这里的默认值 ----
# 升降舵机是 180° 定位舵机, 脉宽 = 位置, 不需要读回. 默认值先放在安全的中位.
LIFT_PRESET_NAMES = ("TRAVEL", "PICK", "DROP")
LIFT_PRESETS = {"TRAVEL": 1500, "PICK": 1500, "DROP": 1500}
LIFT_ABS_MIN = 1000            # 预设/微调允许的绝对下限、上限(硬保护, 改它前先量机构行程)
LIFT_ABS_MAX = 2000
LIFT_SLEW_US_PER_MS = 2        # 与 STM32 固件 SV_SLEW 一致, 用来估算到位时间

SWEEP_STEP_US = 20      # 标定页慢扫每步
SWEEP_PERIOD_MS = 120
SWEEP_TOTAL_US = 300

HEART_MS = 600
DRAW_MS = 120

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


def save_cfg():
    try:
        import json
        with open(CFG_PATH, "w") as f:
            json.dump({"n1": NEUTRAL[1]}, f)
        log("save", NEUTRAL[1])
    except Exception as e:
        log("save fail", e)


def load_cfg():
    try:
        import json
        with open(CFG_PATH) as f:
            d = json.load(f)
        n1 = int(d.get("n1", 1500))
        if 1300 <= n1 <= 1700:
            NEUTRAL[1] = n1
        log("load", NEUTRAL[1])
    except Exception:
        pass


def save_presets():
    try:
        import json
        with open(PRESET_PATH, "w") as f:
            json.dump(LIFT_PRESETS, f)
        log("save presets", LIFT_PRESETS)
    except Exception as e:
        log("save presets fail", e)


def load_presets():
    try:
        import json
        with open(PRESET_PATH) as f:
            d = json.load(f)
        for k in LIFT_PRESET_NAMES:
            v = int(d.get(k, LIFT_PRESETS[k]))
            if LIFT_ABS_MIN <= v <= LIFT_ABS_MAX:
                LIFT_PRESETS[k] = v
        log("load presets", LIFT_PRESETS)
    except Exception:
        pass


class Link:
    def __init__(self, dev):
        self.dev = dev
        self.lock = threading.Lock()
        self.buf = b""
        self.carry = b""
        self.last_rx = 0
        self.stop = False
        self.t = threading.Thread(target=self._rx, daemon=True)
        self.t.start()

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

    def send(self, s):
        try:
            with self.lock:
                self.dev.write((s + "\n").encode())
            return True
        except Exception as e:
            log("write-fail", s, e)
            return False

    def on_reply(self):
        self.last_rx = now_ms()

    def alive(self):
        return (now_ms() - self.last_rx) < 1800


# ---------------------------------------------------------------- 布局
def hit(x, y, r):
    return (r[0] <= x < r[0] + r[2]) and (r[1] <= y < r[1] + r[3])


def btn(x, y, w, h):
    return (x, y, w, h)


def row2(y, h=72, g=8):
    w = (640 - g * 3) // 2
    return [btn(g + i * (w + g), y, w, h) for i in range(2)]


def row3(y, h=42, g=8):
    w = (640 - g * 4) // 3
    return [btn(g + i * (w + g), y, w, h) for i in range(3)]


def row4(y, h=54, g=8):
    w = (640 - g * 5) // 4
    return [btn(g + i * (w + g), y, w, h) for i in range(4)]


R_CH1 = row2(48, h=78)
R_CH2 = row2(146, h=78)
R_CH3 = row2(244, h=70)
R_SPD = row3(330, h=46)
R_NAV = row4(388, h=46)
R_HINT = btn(6, 438, 628, 38)

C_CH = row3(40, h=52)
C_SWEEP = row3(124, h=60)
C_FINE = row4(192, h=54)
C_SET = row2(254, h=54)
C_BACK = btn(8, 316, 624, 50)

# 升降预设页
P_SEL = row3(40, h=52)           # TRAVEL / PICK / DROP
P_GO = row2(110, h=64)           # GO / SAVE(把当前升降脉宽存成选中预设)
P_FINE = row4(186, h=54)         # -20 -1 +1 +20 (微调升降)
P_BACK = btn(8, 252, 624, 50)


def ctext(img, cx, y, s, color, scale=2):
    w = 0
    for ch in s:
        w += (11 if ord(ch) > 127 else 6) * scale
    img.draw_string(int(cx - w / 2), y, s, color, scale)


def draw(W, H, st):
    img = image.Image(W, H)
    img.draw_rect(0, 0, W, H, image.COLOR_BLACK, -1)

    if st["page"] == 0:
        img.draw_string(8, 4, "SERVO", image.COLOR_WHITE, 2)
        img.draw_string(W - 76, 4, "LINK",
                        image.COLOR_GREEN if st["alive"] else image.COLOR_RED, 2)

        # CH1 360° 旋转
        img.draw_string(8, 30, "CH1 ROT 360   %d us   stop %d"
                        % (st["us"][0], NEUTRAL[1]), image.COLOR_GRAY, 1)
        for i, t in enumerate(("<   ROT", "ROT   >")):
            r = R_CH1[i]
            on = st["held"] == (1, i)
            img.draw_rect(r[0], r[1], r[2], r[3],
                          image.COLOR_YELLOW if on else image.COLOR_BLUE, 3)
            ctext(img, r[0] + r[2] // 2, r[1] + 25, t, image.COLOR_WHITE, 3)

        # CH2 180° 升降
        img.draw_string(8, 128, "CH2 LIFT 180  %d us   [%d ~ %d]  step %d"
                        % (st["lift"], LIFT_US_LOW, LIFT_US_HIGH, LIFT_US_STEP),
                        image.COLOR_GRAY, 1)
        for i, t in enumerate(("v  LOWER", "RAISE  ^")):
            r = R_CH2[i]
            img.draw_rect(r[0], r[1], r[2], r[3], image.COLOR_GREEN, 3)
            ctext(img, r[0] + r[2] // 2, r[1] + 25, t, image.COLOR_WHITE, 3)

        # CH3 夹爪
        img.draw_string(8, 226, "CH3 GRIP 180  %d us"
                        % st["us"][2], image.COLOR_GRAY, 1)
        for i, (t, c) in enumerate((("OPEN", image.COLOR_GREEN),
                                    ("CLOSE", image.COLOR_RED))):
            r = R_CH3[i]
            img.draw_rect(r[0], r[1], r[2], r[3], c, 3)
            ctext(img, r[0] + r[2] // 2, r[1] + 22, t, c, 3)

        # CH1 速度档
        for i, (r, v) in enumerate(zip(R_SPD, SPEED_CHOICES)):
            c = image.COLOR_YELLOW if st["speed"] == v else image.COLOR_PURPLE
            img.draw_rect(r[0], r[1], r[2], r[3], c, 2)
            ctext(img, r[0] + r[2] // 2, r[1] + 13, "%d" % v, c, 2)

        for r, t, c in zip(R_NAV, ("ALL STOP", "CALIB", "LIFT", "EXIT"),
                           (image.COLOR_RED, image.COLOR_YELLOW,
                            image.COLOR_GREEN, image.COLOR_RED)):
            img.draw_rect(r[0], r[1], r[2], r[3], c, 2)
            ctext(img, r[0] + r[2] // 2, r[1] + 13, t, c, 2)

        img.draw_rect(R_HINT[0], R_HINT[1], R_HINT[2], R_HINT[3],
                      image.COLOR_GRAY, 1)
        img.draw_string(R_HINT[0] + 6, R_HINT[1] + 5, st["hint"][:60],
                        image.COLOR_GRAY, 1)
        img.draw_string(R_HINT[0] + 6, R_HINT[1] + 20,
                        "ROT 按住转; LIFT/GRIP 一下一下点",
                        image.COLOR_GRAY, 1)
    elif st["page"] == 2:
        img.draw_string(8, 4, "LIFT PRESETS", image.COLOR_GREEN, 2)
        img.draw_string(W - 76, 4, "LINK",
                        image.COLOR_GREEN if st["alive"] else image.COLOR_RED, 2)
        for i, (r, n) in enumerate(zip(P_SEL, LIFT_PRESET_NAMES)):
            c = image.COLOR_YELLOW if st["psel"] == n else image.COLOR_GRAY
            img.draw_rect(r[0], r[1], r[2], r[3], c, 2)
            ctext(img, r[0] + r[2] // 2, r[1] + 6, n, c, 2)
            ctext(img, r[0] + r[2] // 2, r[1] + 30, "%d" % LIFT_PRESETS[n], c, 1)
        for r, t, c in zip(P_GO, ("GO", "SAVE"),
                           (image.COLOR_GREEN, image.COLOR_RED)):
            img.draw_rect(r[0], r[1], r[2], r[3], c, 3)
            ctext(img, r[0] + r[2] // 2, r[1] + 20, t, c, 3)
        for r, t in zip(P_FINE, ("-20", "-1", "+1", "+20")):
            img.draw_rect(r[0], r[1], r[2], r[3], image.COLOR_WHITE, 2)
            ctext(img, r[0] + r[2] // 2, r[1] + 14, t, image.COLOR_WHITE, 2)
        img.draw_string(8, 312, "LIFT now %d us  (limit %d~%d)"
                        % (st["lift"], LIFT_ABS_MIN, LIFT_ABS_MAX), image.COLOR_WHITE, 1)
        img.draw_rect(P_BACK[0], P_BACK[1], P_BACK[2], P_BACK[3], image.COLOR_GRAY, 2)
        ctext(img, P_BACK[0] + P_BACK[2] // 2, P_BACK[1] + 14, "BACK",
              image.COLOR_GRAY, 2)
        img.draw_string(8, 340, st["hint"][:62], image.COLOR_YELLOW, 1)
        img.draw_string(8, 360, "微调到位 -> 选预设 -> SAVE; 之后选预设 -> GO",
                        image.COLOR_GRAY, 1)
    else:
        img.draw_string(8, 4, "CALIBRATION", image.COLOR_YELLOW, 2)
        img.draw_string(W - 76, 4, "LINK",
                        image.COLOR_GREEN if st["alive"] else image.COLOR_RED, 2)
        img.draw_string(8, 28, "CH%d   %d us"
                        % (st["ch"], st["us"][st["ch"] - 1]), image.COLOR_GRAY, 1)

        for i, (r, t) in enumerate(zip(C_CH, ("CH1 ROT", "CH2 LIFT", "CH3 GRIP"))):
            c = image.COLOR_YELLOW if st["ch"] == i + 1 else image.COLOR_GRAY
            img.draw_rect(r[0], r[1], r[2], r[3], c, 2)
            ctext(img, r[0] + r[2] // 2, r[1] + 14, t, c, 2)

        img.draw_string(14, 96, "%d" % st["us"][st["ch"] - 1], image.COLOR_WHITE, 3)
        img.draw_string(140, 106, "us", image.COLOR_GRAY, 2)
        img.draw_string(196, 108, "SWEEP %s %d"
                        % ("+" if st["sweeping"] > 0 else ("-" if st["sweeping"] < 0 else "-"),
                           st["sweep"]),
                        image.COLOR_GREEN if st["sweeping"] else image.COLOR_GRAY, 2)

        for i, (r, t, c) in enumerate(zip(C_SWEEP, ("SWEEP -", "SWEEP +", "TEST"),
                                          (image.COLOR_BLUE, image.COLOR_BLUE,
                                           image.COLOR_GREEN))):
            img.draw_rect(r[0], r[1], r[2], r[3], c, 2)
            ctext(img, r[0] + r[2] // 2, r[1] + 18, t, c, 2)
        for r, t in zip(C_FINE, ("-20", "-1", "+1", "+20")):
            img.draw_rect(r[0], r[1], r[2], r[3], image.COLOR_WHITE, 2)
            ctext(img, r[0] + r[2] // 2, r[1] + 14, t, image.COLOR_WHITE, 2)

        r0 = C_SET[0]
        img.draw_rect(r0[0], r0[1], r0[2], r0[3], image.COLOR_BLUE, 2)
        ctext(img, r0[0] + r0[2] // 2, r0[1] + 16, "1500 MID", image.COLOR_BLUE, 2)
        r1 = C_SET[1]
        img.draw_rect(r1[0], r1[1], r1[2], r1[3], image.COLOR_GREEN, 2)
        ctext(img, r1[0] + r1[2] // 2, r1[1] + 16,
              "SET N=%d" % st["us"][0], image.COLOR_GREEN, 2)

        img.draw_rect(C_BACK[0], C_BACK[1], C_BACK[2], C_BACK[3], image.COLOR_GRAY, 2)
        ctext(img, C_BACK[0] + C_BACK[2] // 2, C_BACK[1] + 14, "BACK",
              image.COLOR_GRAY, 2)

        img.draw_string(8, 368, st["hint"][:62], image.COLOR_YELLOW, 1)
        img.draw_string(8, 390, "CH1(360): SWEEP 到不转 -> SET N (存盘)",
                        image.COLOR_GRAY, 1)
        img.draw_string(8, 410, "CH2/CH3(180): 只量两端 us, 告诉我改范围",
                        image.COLOR_GRAY, 1)
    return img


def main():
    log("=== servo_remote v2.4 start ===")

    pinmap.set_pin_function("A28", "UART0_TX")
    pinmap.set_pin_function("A29", "UART0_RX")

    disp = display.Display()
    W, H = disp.width(), disp.height()
    ts = touchscreen.TouchScreen()
    dev = uart.UART(UART_DEV, BAUD)
    link = Link(dev)
    time.sleep_ms(300)
    load_cfg()
    load_presets()

    st = {
        "page": 0, "us": [0, 0, 0], "speed": SPEED_US, "lift": LIFT_US_START,
        "held": None, "ch": 1, "sweeping": 0, "sweep": 0,
        "testing": 0, "test_n": 0,
        "hint": "上电不发脉冲; 点一下 LIFT 才开始", "alive": False,
        "psel": "TRAVEL",
    }

    def send(ch, us):
        link.send("SP%d,%d" % (ch, int(us)))

    link.send("MD")
    link.send("SQ")
    # 升降是 180° 舵机: 上电立刻给它一个保持位置, 否则爪子会因无脉冲而下掉
    send(2, LIFT_US_START)

    last_beat = last_draw = last_sweep = 0
    held = None

    def neutral_of(ch):
        return NEUTRAL.get(ch, 1500)

    def speed_pulse(ch, sign):
        return max(500, min(2500, neutral_of(ch) + sign * st["speed"]))

    while not app.need_exit():
        now = now_ms()

        for line in link.poll():
            link.on_reply()
            if line.startswith("SV,"):
                p = line.split(",")
                if len(p) == 4:
                    try:
                        st["us"] = [int(p[1]), int(p[2]), int(p[3])]
                    except Exception:
                        pass
        st["alive"] = link.alive()

        x, y, pressed = ts.read()

        if st["page"] == 0:
            cur = None
            if pressed:
                for i, r in enumerate(R_CH1):
                    if hit(x, y, r):
                        cur = (1, i)
                for i, r in enumerate(R_CH2):
                    if hit(x, y, r):
                        d = LIFT_US_STEP if i == 1 else -LIFT_US_STEP
                        v = max(LIFT_US_LOW, min(LIFT_US_HIGH, st["lift"] + d))
                        st["lift"] = v
                        send(2, v)
                        st["hint"] = "升降 %s -> %d us" % (
                            "抬高" if i == 1 else "降低", v)
                        time.sleep_ms(120)
                for i, r in enumerate(R_SPD):
                    if hit(x, y, r):
                        st["speed"] = SPEED_CHOICES[i]
                        st["hint"] = "旋转速度 ±%d us" % st["speed"]
                        time.sleep_ms(70)
                for i, r in enumerate(R_CH3):
                    if hit(x, y, r):
                        v = GRIP_OPEN_US if i == 0 else GRIP_CLOSE_US
                        send(3, v)
                        st["hint"] = "夹爪 %s -> %d us" % (
                            "OPEN" if i == 0 else "CLOSE", v)
                        time.sleep_ms(90)
                for i, r in enumerate(R_NAV):
                    if hit(x, y, r):
                        if i == 0:
                            link.send("SO")
                            st["hint"] = "三路已关脉冲(舵机都不出力!)"
                        elif i == 1:
                            st["page"] = 1
                            st["hint"] = "标定: 先选通道"
                            held = None
                        elif i == 2:
                            st["page"] = 2
                            st["hint"] = "升降预设: 微调 / SAVE / GO"
                            held = None
                        else:
                            # 退出只关旋转, 升降/夹爪保持位置
                            send(1, 0)
                            link.stop = True
                            time.sleep_ms(120)
                            log("=== servo_remote v2.4 exit ===")
                            return
                        time.sleep_ms(110)

            if cur is not None:
                ch, idx = cur
                if held != cur:
                    if held is not None:
                        send(held[0], neutral_of(held[0]))
                    p = speed_pulse(ch, +1 if idx == 1 else -1)
                    send(ch, p)
                    st["hint"] = "旋转 %s  %d us  (stop %d)" % (
                        "正" if idx == 1 else "反", p, neutral_of(ch))
                    held = cur
            elif held is not None:
                send(held[0], neutral_of(held[0]))
                st["hint"] = "旋转回停止点 %d" % neutral_of(held[0])
                held = None
            st["held"] = held

        elif st["page"] == 2:
            if pressed:
                for i, r in enumerate(P_SEL):
                    if hit(x, y, r):
                        st["psel"] = LIFT_PRESET_NAMES[i]
                        st["hint"] = "选中 %s = %d us" % (st["psel"], LIFT_PRESETS[st["psel"]])
                        time.sleep_ms(90)
                if hit(x, y, P_GO[0]):
                    tgt = LIFT_PRESETS[st["psel"]]
                    wait = abs(tgt - st["lift"]) // LIFT_SLEW_US_PER_MS
                    st["lift"] = tgt
                    send(2, tgt)
                    st["hint"] = "GO %s -> %d us (约 %d ms 到位)" % (st["psel"], tgt, wait)
                    time.sleep_ms(120)
                if hit(x, y, P_GO[1]):
                    LIFT_PRESETS[st["psel"]] = st["lift"]
                    save_presets()
                    st["hint"] = "已保存 %s = %d us" % (st["psel"], st["lift"])
                    time.sleep_ms(150)
                for i, r in enumerate(P_FINE):
                    if hit(x, y, r):
                        d = (-20, -1, 1, 20)[i]
                        v = max(LIFT_ABS_MIN, min(LIFT_ABS_MAX, st["lift"] + d))
                        st["lift"] = v
                        send(2, v)
                        st["hint"] = "LIFT -> %d us" % v
                        time.sleep_ms(80)
                if hit(x, y, P_BACK):
                    st["page"] = 0
                    st["hint"] = "回控制页"
                    time.sleep_ms(110)

        else:
            if pressed:
                for i, r in enumerate(C_CH):
                    if hit(x, y, r):
                        st["ch"] = i + 1
                        st["sweeping"] = 0
                        st["sweep"] = 0
                        st["hint"] = "选中 CH%d" % st["ch"]
                        time.sleep_ms(80)
                for i, r in enumerate(C_SWEEP):
                    if hit(x, y, r):
                        if i in (0, 1):
                            st["sweeping"] = -1 if i == 0 else 1
                            st["sweep"] = 0
                            st["hint"] = "慢扫中: 盯住舵机"
                        else:
                            st["sweeping"] = 0
                            st["sweep"] = 0
                            st["testing"] = now
                            st["test_n"] = 0
                            send(st["ch"], 1000)
                            st["hint"] = "信号测试 1000/2000 交替"
                        last_sweep = 0
                        time.sleep_ms(90)
                for i, r in enumerate(C_FINE):
                    if hit(x, y, r):
                        d = (-20, -1, 1, 20)[i]
                        cu = st["us"][st["ch"] - 1] or neutral_of(st["ch"])
                        cu = max(500, min(2500, cu + d))
                        st["sweeping"] = 0
                        st["sweep"] = 0
                        send(st["ch"], cu)
                        st["hint"] = "CH%d -> %d us" % (st["ch"], cu)
                        time.sleep_ms(80)
                if hit(x, y, C_SET[0]):
                    st["sweeping"] = 0
                    st["sweep"] = 0
                    st["testing"] = 0
                    send(st["ch"], 1500)
                    st["hint"] = "CH%d -> 1500 us" % st["ch"]
                    time.sleep_ms(110)
                if hit(x, y, C_SET[1]):
                    n = st["us"][0]
                    if 1300 <= n <= 1700:
                        NEUTRAL[1] = n
                        save_cfg()
                        st["hint"] = "CH1 停止点 = %d (已保存)" % n
                    else:
                        st["hint"] = "只有 CH1(360°) 能设停止点"
                    time.sleep_ms(110)
                if hit(x, y, C_BACK):
                    st["page"] = 0
                    st["sweeping"] = 0
                    st["hint"] = "回控制页"
                    time.sleep_ms(110)

            if st["testing"] and (now - st["testing"] >= 1500):
                st["testing"] = now
                st["test_n"] += 1
                if st["test_n"] > 8:
                    st["testing"] = 0
                    send(st["ch"], neutral_of(st["ch"]))
                    st["hint"] = "测试完"
                else:
                    send(st["ch"], 1000 if (st["test_n"] % 2 == 0) else 2000)

            if st["sweeping"] != 0 and (now - last_sweep >= SWEEP_PERIOD_MS):
                last_sweep = now
                ch = st["ch"]
                base = st["us"][ch - 1] or neutral_of(ch)
                st["sweep"] += SWEEP_STEP_US
                if st["sweep"] > SWEEP_TOTAL_US:
                    st["sweeping"] = 0
                    st["sweep"] = 0
                    st["hint"] = "扫完; 记下两端 us 告诉我"
                else:
                    send(ch, base + st["sweeping"] * SWEEP_STEP_US)

        if now - last_beat > HEART_MS:
            last_beat = now
            link.send("SQ")

        if now - last_draw > DRAW_MS:
            last_draw = now
            disp.show(draw(W, H, st))

        time.sleep_ms(20)

    try:
        dev.write(b"SP1,0\n")
    except Exception:
        pass
    link.stop = True
    time.sleep_ms(100)
    log("=== servo_remote v2.4 exit ===")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log("fatal:\n" + traceback.format_exc())
