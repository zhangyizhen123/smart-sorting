#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
点哪抓哪（拍照 -> 坐标 -> 抓取 -> 投放 整条链路的第一版）

  依赖 calib_points 写好的 /root/sorting/calib/machine_calib.json
  （像素->天车单应矩阵、停靠点、投放孔、安全高度、抓取高度）。

  用法（开机先对零点，与 calib_points 相同；新固件未对零时不动，旧固件要先点屏幕确认已对零）:
    1. 托盘清空 -> BG 拍背景
    2. 摆上物块 -> SCAN，画面上标出检测到的物块（与背景做差，任何颜色都行）
    3. 点画面上的物块（或任意位置）-> 夹爪过去、降到抓取高度、夹住、抬起、
       移到投放孔松开、回停靠点拍照确认物块已被取走
       PICK1 抓最大的那个；AUTO 连续抓到托盘为空（任意时刻点 EXIT 停下）
     AUTO/PICK1 的选块（12-06，比赛时不能用手分开物块）：
       - 每次抓/推之前在停靠点等画面连续 1 s 不变（最多 5 s），球、圆柱滚停了再拍
       - 挨在一起的块先用腐蚀分开；只抓两指开合方向（默认沿 X，machine_calib.json
         finger_axis 可改）上没有别的块的，离投放孔近的优先。画面：绿=可抓，黄=两指方向有块，红=连成一片
       - （PUSH_ENABLED，12-06 起默认关：抓不了的直接跳过）没有能抓的：合拢夹爪降到低处（指尖约 4 mm），在 8 个方向里挑一个把一块推开约 30 mm
         （优先推完就能直接抓的方向）；推头落点在前景图上必须是空地、路上不先碰别的块、
         不出标定点围成的范围和天车限位；同一处最多推 2 次，一轮最多 6 次
       - 目标超出天车限位 3 mm 内贴着限位抓，再远跳过；抓不了也推不了时存 stuck_*.jpg/json 备查
       - 推过一次形状不变的长条当一整块（侧放的长方体）；都不行就跳过；夹空的位置本轮不再夹
    4. SLOT 选投放前转盘转到几号格（- 表示不转）

  每次抓取记录在 /root/sorting/pick/picks.jsonl。
  软限位: 若停靠点/投放孔/标定点在固件默认范围外，用 SL 放宽到刚好覆盖（外加 5 mm），
  退出时恢复默认 SL,0,1930,-500,900。
"""

import json
import os
import traceback

from maix import app, camera, display, image, pinmap, time, touchscreen, uart

import bin_logic as bl
import contest_logic as cs
import pick_logic as pl
from stm32_link import LinkError, Stm32Link

UART_DEV = "/dev/ttyS0"
BAUD = 115200
CAM_W, CAM_H = 640, 480
SMALL_W, SMALL_H = 160, 120          # 检测用的小图（每 4x4 像素取 1）
CALIB_PATH = "/root/sorting/calib/machine_calib.json"
OUT_DIR = "/root/sorting/pick"
BG_PATH = OUT_DIR + "/bg.jpg"
PICKS_LOG = OUT_DIR + "/picks.jsonl"
LOG = "/root/pick_place.log"
CONTEST_CFG = "/root/sorting/contest.json"      # 比赛模式配置，见 docs/一键启动分拣.md

GRIP_OPEN_US = 1900
GRIP_CLOSE_US = 1300
SLEW_US_PER_MS = 2                   # 固件舵机斜坡: 每毫秒最多 2 us
HEART_MS = 1000                      # MD 模式 3 s 无指令自动停机
MOVE_TIMEOUT_MS = 15000
TURN_TIMEOUT_MS = 8000
MOVE_SETTLE_MS = 300                 # GX 回 DONE 后再等: 固件等待时间没算加减速，防止下一条叠在没走完的运动上
DIFF_THR = 45
MIN_AREA = 10                        # 小图像素；25% 档 10 mm 物块约 40~60
TAP_SNAP_PX = 40                     # 点到物块附近这么远内就抓物块中心
VERIFY_PX = 30                       # 回停靠点后原位置附近仍有物块 -> 判为没抓到
AUTO_MAX = 40                        # 抓取和推开合计
SETTLE_MS = 1000                     # 画面连续这么久不变才算停稳（球、圆柱被碰后会滚）
SETTLE_STEP_MS = 150
SETTLE_TIMEOUT_MS = 5000             # 超过还在动就不抓，提示
PUSH_ENABLED = False                 # 合拢夹爪推开挤在一起的块：12-06 用户实测太鸡肋，先关掉（代码保留），抓不了的直接跳过
ABORT_POLL = True                    # 动作中也读触屏，点 EXIT 立即中止（桌面测试里关掉）

_ticks = getattr(time, "ticks_ms", None)


def now_ms():
    return int(_ticks()) if _ticks is not None else int(time.time_s() * 1000)


def log(*a):
    try:
        with open(LOG, "a", encoding="utf-8") as f:
            # 每行带毫秒时间戳：11-30 排查「坐标变了电机没转」时日志看不出断联间隔
            f.write("%d " % now_ms() + " ".join(str(x) for x in a) + "\n")
    except Exception:
        pass


def hit(x, y, r):
    return r[0] <= x < r[0] + r[2] and r[1] <= y < r[1] + r[3]


def grid_row(y, h, n, W, g=6):
    w = (W - g * (n + 1)) // n
    return [(g + i * (w + g), y, w, h) for i in range(n)]


def small_bytes(img):
    return img.resize(SMALL_W, SMALL_H).to_bytes()


def fresh_frame(cam, n=4):
    img = None
    for _ in range(n):
        img = cam.read()
    return img


class Abort(Exception):
    pass


def main():
    log("=== pick_place start ===")
    pinmap.set_pin_function("A28", "UART0_TX")
    pinmap.set_pin_function("A29", "UART0_RX")
    disp = display.Display()
    W, H = disp.width(), disp.height()
    ts = touchscreen.TouchScreen()
    cam = camera.Camera(CAM_W, CAM_H)
    link = Stm32Link(uart.UART(UART_DEV, BAUD), now_ms, time.sleep_ms)
    link.log = log
    time.sleep_ms(300)
    os.makedirs(OUT_DIR, exist_ok=True)

    cfg = cs.load_cfg(CONTEST_CFG)
    contest = bool(cfg["enabled"])
    st = {"hint": "", "blobs": [], "bg": None, "slot": None, "lift": None,
          "busy": False, "last_beat": 0, "lim": None, "ready": False, "auto": False,
          "result": "", "pushed": [], "rigid": [], "last_push": None,
          "contest": contest, "running": False, "problems": [], "clock": None, "round": None,
          "model": None, "labels": [], "clf": None, "screen": None, "button": None}
    B_EXIT = (W - 96, 4, 90, 36)
    B_START = (W // 2 - 130, H // 2 - 50, 260, 100)
    st["B_START"] = B_START
    STRIP = grid_row(H - 50, 44, 5, W)
    NAMES = ("BG", "SCAN", "PICK1", "AUTO", "SLOT")

    def hint(s):
        st["hint"] = s
        log("hint", s)

    def beat():
        n = now_ms()
        if n - st["last_beat"] >= HEART_MS:
            st["last_beat"] = n
            link.write("?")

    def exit_pressed():
        if not ABORT_POLL:
            return False
        if st["running"] and btn_event() == "long":
            return True                      # 实体按钮长按 = 停止
        x, y, pressed = ts.read()
        return pressed and hit(x, y, B_EXIT)

    def wait_ms(ms):
        t0 = now_ms()
        while now_ms() - t0 < ms:
            beat()
            if exit_pressed():
                raise Abort()
            time.sleep_ms(20)

    def wait_reply(cmd, expect, timeout_ms):
        """发指令并等应答，等待期间照常发心跳（GX 走长距离会超过 3 s）。"""
        link.poll()
        link.write(cmd)
        st["last_beat"] = now_ms()
        t0 = now_ms()
        while now_ms() - t0 <= timeout_ms:
            for line in link.poll():
                if line.startswith("ERR"):
                    raise LinkError("%s -> %s" % (cmd, line))
                if line in expect:
                    return line
            beat()
            time.sleep_ms(10)
        raise LinkError("%s -> timeout" % cmd)

    def set_lift(us):
        us = int(us)
        cur = st["lift"] if st["lift"] is not None else us
        wait_reply("SP2,%d" % us, ("OK",), 1000)
        st["lift"] = us
        wait_ms(int(abs(us - cur) / SLEW_US_PER_MS) + 150)

    def run(steps):
        for s in steps:
            kind = s[0]
            log("step", s)
            if st["clock"] is not None and kind in ("lift", "move", "turn", "grip"):
                st["clock"].action()         # 15 秒无动作监视：每个机械动作都算
            if kind == "lift":
                set_lift(s[1])
            elif kind == "grip":
                wait_reply("SP3,%d" % s[1], ("OK",), 1000)
                wait_ms(300)
            elif kind == "move":
                if not pl.in_limits(st["lim"], s[1], s[2]):
                    raise LinkError("target (%.1f, %.1f) mm outside limits" % (s[1] / 10.0, s[2] / 10.0))
                wait_reply("GX,%d,%d" % (s[1], s[2]), ("DONE",), MOVE_TIMEOUT_MS)
                wait_ms(MOVE_SETTLE_MS)
            elif kind == "turn":
                cur = link.pos[2] if link.pos else 0
                wait_reply("TS%d" % s[1], ("DONE", "OK"), max(TURN_TIMEOUT_MS, bl.turn_timeout_ms(cur, s[1])))
                # 到位确认：PS 回读固件记账的格位，不一致就不开夹爪（不投放）
                got = link.query_pos()
                if got is None or got[2] != s[1]:
                    raise LinkError("turntable slot %s != %d" % (got[2] if got else None, s[1]))
            elif kind == "wait":
                wait_ms(s[1])

    def safe_stop():
        try:
            set_lift(calib["lift_safe_us"])
        except Exception as e:
            log("safe_stop fail", e)

    def scan():
        if st["bg"] is None:
            raise LinkError("tap BG first (empty tray)")
        img = fresh_frame(cam)
        mi = {}
        blobs = pl.detect_blobs(st["bg"], small_bytes(img), SMALL_W, SMALL_H,
                                scale=CAM_W // SMALL_W, thr=DIFF_THR, min_area=MIN_AREA, split=True, mask_out=mi)
        st["frame"] = img
        st["occ"] = pl.Occupancy(calib, mi)
        for b in blobs:
            b["color"] = pl.color_name(b["rgb"])
            b["m10"] = pl.pixel_to_machine10(calib, b["cx"], b["cy"])
        pl.annotate_clearance(calib, blobs, st["rigid"])
        st["blobs"] = blobs
        check_last_push(blobs)
        if contest:
            classify(blobs, img)
        return blobs

    def check_last_push(blobs):
        """推过一片分不开的长条后，第一次重拍：若它整体挪过去、形状没变，就是一整块
        （如侧放的长方体），记下来以后当一块抓。"""
        lp, st["last_push"] = st["last_push"], None
        if lp is None or not blobs or not lp["target"]["cluster"]:
            return
        t, push = lp["target"], lp["push"]
        exp = (t["mm"][0] + push["n"][0] * pl.PUSH_MM / 2, t["mm"][1] + push["n"][1] * pl.PUSH_MM / 2)
        if "shape" not in blobs[0]:
            pl.annotate_clearance(calib, blobs, st["rigid"])
        near = min(blobs, key=lambda b: (b["mm"][0] - exp[0]) ** 2 + (b["mm"][1] - exp[1]) ** 2)
        if (near["mm"][0] - exp[0]) ** 2 + (near["mm"][1] - exp[1]) ** 2 < 30.0 ** 2 and pl.same_object(t, near):
            st["rigid"].append(near["mm"])
            log("rigid", [round(v, 1) for v in near["mm"]])
            pl.annotate_clearance(calib, blobs, st["rigid"])

    def lim():
        return st["lim"] or pl.DEFAULT_LIMITS

    def dump_stuck(blobs, why):
        """抓不了也推不了时存下画面和每块的判断，方便查原因（/root/sorting/pick/stuck_*）。"""
        base = OUT_DIR + "/stuck_%d" % now_ms()
        try:
            if st.get("frame") is not None:
                st["frame"].save(base + ".jpg")
            keys = ("cx", "cy", "area", "d_mm", "width_mm", "clear_mm", "cluster", "blocked_by", "isolated",
                    "reachable", "group", "mm", "color")
            rows = [{k: (round(b[k], 1) if isinstance(b.get(k), float) else b.get(k)) for k in keys} for b in blobs]
            with open(base + ".json", "w", encoding="utf-8") as f:
                json.dump({"why": why, "blobs": rows, "tray_box": pl.tray_box(calib), "lim": lim(),
                           "pushed": st["pushed"]}, f, default=str)
            log("stuck dump", base)
        except Exception as e:
            log("stuck dump fail", e)

    def do_push(blobs):
        """没有能直接抓的块：挑一处用合拢的夹爪推开。推不了（或推开功能关着）返回 False。"""
        if not PUSH_ENABLED:
            return False
        push = pl.plan_push(calib, blobs, st.get("occ"), st["pushed"], lim())
        if push is None:
            return False
        t = blobs[push["target"]]
        hint("push %s (%.0f, %.0f) mm apart" % ("group" if t["cluster"] else "block", push["contact"][0], push["contact"][1]))
        st["busy"] = True
        try:
            run(pl.push_plan(calib, push, GRIP_CLOSE_US, GRIP_OPEN_US))
        finally:
            st["busy"] = False
        st["pushed"].append(push["contact"])
        st["last_push"] = {"target": t, "push": push}
        rec = {"t_ms": now_ms(), "push": {k: [round(v, 1) for v in push[k]] for k in ("start", "end", "contact")},
               "cluster": t["cluster"], "score": round(push["score"], 1)}
        try:
            with open(PICKS_LOG, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
        except Exception as e:
            log("picks log fail", e)
        return True

    def wait_settled():
        """在停靠点连续拍小图，相邻两帧几乎不变并持续 SETTLE_MS 才返回 True；超时返回 False。"""
        limit = cfg["settle_timeout_ms"] if contest else SETTLE_TIMEOUT_MS
        t0 = now_ms()
        prev = small_bytes(fresh_frame(cam, 2))
        still_since = now_ms()
        while True:
            wait_ms(SETTLE_STEP_MS)
            cur = small_bytes(fresh_frame(cam, 2))
            frac = pl.change_fraction(prev, cur)
            prev = cur
            if frac > pl.SETTLE_FRAC:
                still_since = now_ms()
            if now_ms() - still_since >= SETTLE_MS:
                log("settled", now_ms() - t0)
                return True
            if now_ms() - t0 > limit:
                log("not settled", frac)
                return False

    def pick_at(px, py, blob=None):
        tgt = pl.pixel_to_machine10(calib, px, py)
        tgt = pl.clamp_to_limits(lim(), tgt[0], tgt[1]) or tgt     # 超出限位 3 mm 内贴着限位抓；再远 run() 会拒绝
        pick_us, lift_info = pl.pick_lift_us(calib, blob)
        hint("pick (%.1f, %.1f) mm, lift %d us %s" % (tgt[0] / 10.0, tgt[1] / 10.0, pick_us,
                                                       ("size %d" % lift_info["size_mm"]) if "size_mm" in lift_info else "fixed"))
        st["busy"] = True
        t0 = now_ms()
        try:
            run(pl.pick_plan(calib, tgt, GRIP_OPEN_US, GRIP_CLOSE_US, slot=st["slot"], pick_us=pick_us))
        finally:
            st["busy"] = False
        ok = None
        if st["bg"] is not None:
            wait_settled()                   # 等被碰动的块停稳再回拍确认
            left = scan()
            ok = pl.nearest_blob(left, px, py, VERIFY_PX) is None
        rec = {"t_ms": t0, "pixel": [round(px, 1), round(py, 1)], "machine_x10": tgt[0],
               "machine_y10": tgt[1], "slot": st["slot"], "removed": ok,
               "color": blob["color"] if blob else None, "area": blob["area"] if blob else None,
               "pick_us": pick_us, "lift": lift_info,
               "cls": [blob.get("cls_shape"), blob.get("cls_color"), round(blob.get("cls_score", 0), 2)] if blob else None,
               "cycle_ms": now_ms() - t0}
        try:
            with open(PICKS_LOG, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
        except Exception as e:
            log("picks log fail", e)
        st["result"] = {True: "picked OK", False: "MISS - still there", None: "done (no BG check)"}[ok]
        hint("%s  %.1fs" % (st["result"], rec["cycle_ms"] / 1000.0))
        return ok

    def zero_state():
        """True 已对零 / False 未对零（新固件 ZQ）/ None 旧固件不支持 ZQ，无法判断。"""
        try:
            return link.command("ZQ", prefix="ZQ,", timeout_ms=800).strip() == "ZQ,1"
        except LinkError:
            return None

    def go_ready():
        run([("lift", calib["lift_safe_us"]), ("grip", GRIP_OPEN_US),
             ("move", calib["park_x10"], calib["park_y10"])])
        st["ready"] = True
        if os.path.exists(BG_PATH):
            try:
                st["bg"] = small_bytes(image.load(BG_PATH))
                hint("loaded old BG - tap BG again if light changed")
            except Exception as e:
                log("bg load fail", e)
        if st["bg"] is None:
            hint("empty the tray, then tap BG")

    # ---- 比赛模式（docs/一键启动分拣.md）
    def btn_event():
        """实体按钮：返回 None / "short" / "long"。没配引脚就永远 None。"""
        g = st["button"]
        if g is None:
            return None
        try:
            v = g.value()
        except Exception:
            return None
        pressed = (v == 0) if cfg["button_active_low"] else (v == 1)
        return btn_state.feed(pressed, now_ms())

    def open_button():
        if not cfg["button_pin"]:
            return
        try:
            from maix import gpio
            if cfg["button_func"]:
                pinmap.set_pin_function(cfg["button_pin"], cfg["button_func"])
            st["button"] = gpio.GPIO(cfg["button_func"] or cfg["button_pin"], gpio.Mode.IN,
                                     gpio.Pull.PULL_UP if cfg["button_active_low"] else gpio.Pull.PULL_DOWN)
            log("button ok", cfg["button_pin"])
        except Exception as e:
            log("button fail", e)

    def load_models():
        try:
            from maix import nn
            st["model"] = nn.YOLO11(model=cfg["model"], dual_buff=False)
            st["labels"] = list(st["model"].labels)
        except Exception as e:
            log("model fail", e)
        try:
            from color import ColorPrototypeClassifier
            st["clf"] = ColorPrototypeClassifier.from_json(cfg["colors"])
        except Exception as e:
            log("colors fail", e)
        try:
            from tjc_screen import TjcScreen, open_maix_uart
            st["screen"] = TjcScreen(open_maix_uart(), blind=True)
        except Exception as e:
            log("screen fail", e)

    def agnostic_nms(objs, iou=0.7):
        def iou_of(a, b):
            ix = max(0, min(a.x + a.w, b.x + b.w) - max(a.x, b.x))
            iy = max(0, min(a.y + a.h, b.y + b.h) - max(a.y, b.y))
            inter = ix * iy
            u = a.w * a.h + b.w * b.h - inter
            return inter / u if u > 0 else 0.0
        keep = []
        for o in sorted(objs, key=lambda o: -o.score):
            if all(iou_of(o, k) <= iou for k in keep):
                keep.append(o)
        return keep

    def sample_rgb(img, cx, cy, r, n=100):
        """块中心附近圆盘内取点（避开边缘和侧面阴影），颜色分类器拿这些点做修剪中位数。"""
        pts = []
        step = max(1.0, (3.14159 * r * r / n) ** 0.5)
        yy = -r
        while yy <= r:
            xx = -r
            while xx <= r:
                if xx * xx + yy * yy <= r * r:
                    x, y = int(cx + xx), int(cy + yy)
                    if 0 <= x < CAM_W and 0 <= y < CAM_H:
                        v = img.get_pixel(x, y, True)
                        pts.append((v[0], v[1], v[2]))
                xx += step
            yy += step
        return pts

    def classify(blobs, img):
        if st["model"] is None or st["clf"] is None:
            for b in blobs:
                b["cls_shape"] = b["cls_color"] = None
                b["cls_score"] = 0.0
            return
        objs = agnostic_nms(list(st["model"].detect(img, conf_th=0.25, iou_th=0.7)))
        dets = [{"x": o.x, "y": o.y, "w": o.w, "h": o.h, "class_id": o.class_id, "score": o.score} for o in objs]

        def color_of(b):
            r = max(4.0, 0.25 * (b["area"] ** 0.5))
            pts = sample_rgb(img, b["cx"], b["cy"], r)
            res = st["clf"].classify(pts) if pts else None
            return res.name if res is not None else None
        cs.assign_classes(blobs, dets, st["labels"], color_of, cfg["min_score"])
        log("classify", [(b.get("cls_shape"), b.get("cls_color"), round(b.get("cls_score", 0), 2)) for b in blobs])

    def capture_bg():
        img = fresh_frame(cam)
        img.save(BG_PATH)
        st["bg"] = small_bytes(img)
        st["blobs"] = []

    class RoundEnv:
        allowed = None
        if cfg["use_display_classes_only"]:
            from display_map import DISPLAY_ORDER
            allowed = set(DISPLAY_ORDER)

        def settle(self):
            return wait_settled()

        def scan(self):
            return scan()

        def choose(self, blobs, missed, accept):
            return pl.choose_pick(calib, blobs, missed, st["rigid"], lim(), accept)

        def push(self, blobs):
            return do_push(blobs)

        def pick(self, b, slot):
            st["slot"] = slot
            return pick_at(b["cx"], b["cy"], b)

        def show(self, seq, shape, color, total):
            scr = st["screen"]
            if scr is None:
                return False
            try:
                return scr.show_item(seq, shape, color, total)
            except KeyError:
                log("not displayable", shape, color)
                return True

        def note(self, msg):
            log("round", msg)

    def run_contest():
        clock = cs.RunClock(now_ms, cfg["round_ms"])
        book = bl.BinBook(offset=calib.get("bin_slot_offset", 0))
        st["pushed"], st["rigid"], st["last_push"] = [], [], None
        if st["screen"] is not None:
            st["screen"].reset()
        st["clock"], st["running"], st["round"] = clock, True, None
        clock.start()
        stat = {"end": "error"}
        try:
            stat = cs.run_round(RoundEnv(), clock, book, push_max=pl.PUSH_MAX)
        except Abort:
            stat = {"end": "aborted"}
            safe_stop()
        except LinkError as e:
            stat = {"end": "link_error: %s" % e}
            safe_stop()
            try:
                link.write("ST")
            except Exception:
                pass
        except Exception as e:
            stat = {"end": "error: %s" % e}
            log(traceback.format_exc())
            safe_stop()
        finally:
            st["running"], st["clock"] = False, None
        stat["elapsed_ms"] = clock.elapsed()
        stat["bins"] = book.snapshot()
        st["round"] = stat
        log("ROUND DONE", json.dumps(stat, default=str))
        try:
            with open(OUT_DIR + "/rounds.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(stat, default=str) + "\n")
        except Exception as e:
            log("round log fail", e)
        hint("ROUND END %s: %d picked in %.0fs - press START for next round" %
             (stat.get("end"), stat.get("picked", 0), stat["elapsed_ms"] / 1000.0))

    def contest_preflight(z):
        if z is None and cfg["assume_zeroed"]:
            z = True                         # 操作者保证已对零（旧固件没有 ZQ）
        probs = cs.preflight(calib, missing, z, link.alive(), cam.read() is not None,
                             st["bg"] is not None, st["model"] is not None, st["clf"] is not None)
        if st["screen"] is None:
            probs.append("screen not open")
        if not st["ready"]:
            probs.append("gantry not at park (not zeroed / not ready)")
        return probs

    # ---- 启动
    btn_state = cs.Button()
    calib, missing = None, ["calib file"]
    try:
        calib, missing = pl.load_calib(CALIB_PATH)
    except Exception as e:
        log("calib load fail", e)
    z = None
    try:
        for c in ("EN", "MD"):
            link.command(c, timeout_ms=1000)
        if not missing:
            st["lim"] = pl.limits_for(calib)
            if st["lim"]:
                link.command("SL,%d,%d,%d,%d" % st["lim"], timeout_ms=1000)
            link.command("LM1", timeout_ms=1000)
            sv = link.query_sv()
            if sv and sv[1]:
                st["lift"] = sv[1]
            z = zero_state()
            if z is None and contest and cfg["assume_zeroed"]:
                z = True
            if contest:
                open_button()
                load_models()
            if z is True:
                go_ready()
                if contest:
                    capture_bg()             # 开机待机时托盘是空的（规则：先开电待机，再放货物）
            elif z is False:
                hint("NOT ZEROED since STM32 power-on: exit, CALIB app -> jog to mark, ZERO x2")
            else:
                st["need_zero_ok"] = True
                hint("old STM32 firmware: zero in CALIB app first, then tap screen to start")
        else:
            hint("calib missing: " + ", ".join(missing))
    except (LinkError, Abort) as e:
        hint("init failed: %s" % e)
    if contest:
        st["problems"] = contest_preflight(z)
        hint("READY - press START" if not st["problems"] else "NOT READY: " + "; ".join(st["problems"][:2]))
        log("preflight", st["problems"])

    was = False
    appear = None
    last_draw = 0
    while not app.need_exit():
        frame = cam.read()
        x, y, pressed = ts.read()
        tap = pressed and not was
        was = pressed
        try:
            if tap and hit(x, y, B_EXIT):
                break
            if contest:
                ev = btn_event()
                go = (tap and hit(x, y, B_START)) or ev == "short"
                if cfg["auto_trigger"] and st["bg"] is not None and not st["problems"]:
                    cur = small_bytes(frame)
                    if pl.change_fraction(st["bg"], cur) > 0.01:
                        appear = appear or now_ms()
                        go = go or now_ms() - appear >= 2000
                    else:
                        appear = None
                if go and not st["problems"]:
                    appear = None
                    run_contest()
                elif go:
                    st["problems"] = contest_preflight(zero_state())
                    hint("NOT READY: " + "; ".join(st["problems"][:2]) if st["problems"] else "READY - press START")
            elif tap and st.get("need_zero_ok") and not st["ready"]:
                st["need_zero_ok"] = False       # 旧固件：操作者确认已对零后才第一次走坐标
                go_ready()
            elif tap and st["ready"] and not contest:
                name = None
                for r, n in zip(STRIP, NAMES):
                    if hit(x, y, r):
                        name = n
                if name == "BG":
                    img = fresh_frame(cam)
                    img.save(BG_PATH)
                    st["bg"] = small_bytes(img)
                    st["blobs"] = []
                    st["pushed"], st["rigid"], st["last_push"] = [], [], None
                    hint("background saved - put blocks, tap SCAN")
                elif name == "SCAN":
                    hint("%d objects" % len(scan()))
                elif name == "PICK1":
                    if not wait_settled():
                        hint("tray still moving - wait, then PICK1 again")
                    else:
                        blobs = scan()
                        b, skipped = pl.choose_pick(calib, blobs, (), st["rigid"], lim())
                        if b is not None:
                            pick_at(b["cx"], b["cy"], b)
                        elif not blobs:
                            hint("nothing to pick")
                        elif do_push(blobs):
                            hint("pushed blocks apart - tap PICK1 again")
                        else:
                            hint("%d blocks: no safe grip or push - skipped" % skipped)
                            dump_stuck(blobs, "pick1")
                elif name == "AUTO":
                    # 只抓两指下得去的块；没有就推开一处再拍；夹失败过的位置这一轮不再硬夹；
                    # 每次抓/推前等画面停稳。比赛时不能用手分开物块（12-06 用户）
                    n_ok = n_miss = n_push = 0
                    missed = []
                    st["pushed"], st["rigid"], st["last_push"] = [], [], None
                    why = ""
                    for _ in range(AUTO_MAX):
                        if not wait_settled():
                            why = "tray still moving"
                            break
                        blobs = scan()
                        if not blobs:
                            break
                        b, skipped = pl.choose_pick(calib, blobs, missed, st["rigid"], lim())
                        if b is None:
                            if n_push < pl.PUSH_MAX and do_push(blobs):
                                n_push += 1
                                continue
                            why = "%d left: no safe grip/push, skipped" % skipped
                            dump_stuck(blobs, "auto")
                            break
                        if pick_at(b["cx"], b["cy"], b) is False:
                            n_miss += 1
                            missed.append(b["m10"])
                            if n_miss >= 3:
                                break
                        else:
                            n_ok += 1
                    hint("AUTO done: %d picked, %d missed, %d pushes %s" % (n_ok, n_miss, n_push, why))
                elif name == "SLOT":
                    st["slot"] = 0 if st["slot"] is None else (None if st["slot"] >= 5 else st["slot"] + 1)
                elif y < STRIP[0][1]:
                    px, py = x * CAM_W / W, y * CAM_H / H
                    b = pl.nearest_blob(st["blobs"], px, py, TAP_SNAP_PX)
                    if b is not None:
                        pick_at(b["cx"], b["cy"], b)
                    else:
                        pick_at(px, py)
        except Abort:
            hint("STOPPED by EXIT - lifting to safe height")
            safe_stop()
        except LinkError as e:
            if "NOZERO" in str(e):
                hint("NOT ZEROED: open CALIB app, jog to mark, ZERO x2")
            else:
                hint("FAIL: %s" % e)
            safe_stop()
        except Exception as e:
            hint("ERROR: %s" % e)
            log(traceback.format_exc())
            safe_stop()

        beat()
        if now_ms() - last_draw > 100:
            last_draw = now_ms()
            disp.show(draw(W, H, st, frame, B_EXIT, STRIP, NAMES))
        time.sleep_ms(15)

    try:
        link.write("SP1,0")
        link.command("SL,%d,%d,%d,%d" % pl.DEFAULT_LIMITS, timeout_ms=1000)
        link.command("LM1", timeout_ms=1000)
        link.command("AT", timeout_ms=1000)   # 12-06：退出后没人发心跳，原固件 3 s 后给驱动器发 0xFC 刹车（驱动器显示异常/欠压）；切到 AT 模式不触发断联停机，下个 app 启动发 EN、MD 恢复
    except Exception:
        pass
    link.stop = True
    log("=== pick_place exit ===")


def draw(W, H, st, frame, B_EXIT, STRIP, NAMES):
    white, gray, green, red, yellow = (image.COLOR_WHITE, image.COLOR_GRAY, image.COLOR_GREEN,
                                       image.COLOR_RED, image.COLOR_YELLOW)
    canvas = frame.resize(W, H) if (W, H) != (CAM_W, CAM_H) else frame
    sx, sy = W / CAM_W, H / CAM_H
    for i, b in enumerate(st["blobs"]):
        bx, by, bw, bh = b["bbox"]
        # 绿 = 可以直接抓；黄 = 两指方向有别的块；红 = 几块连成一片没分开（AUTO 会先推开）
        col = green if b.get("isolated", True) else (red if b.get("cluster") else yellow)
        canvas.draw_rect(int(bx * sx), int(by * sy), int(bw * sx), int(bh * sy), col, 1)
        canvas.draw_cross(int(b["cx"] * sx), int(b["cy"] * sy), col, 8, 2)
        canvas.draw_string(int(bx * sx), max(0, int(by * sy) - 14), "%d %s" % (i + 1, b["color"]), col, 1)
    if st.get("contest"):
        r = st["round"] or {}
        canvas.draw_string(6, 6, "CONTEST  bg %s" % ("OK" if st["bg"] else "-"), white, 1)
        canvas.draw_string(6, 24, st["hint"][:60], yellow, 1)
        if st["running"] and st["clock"] is not None:
            canvas.draw_string(6, 42, "RUN %ds left, hold button 1.5s / EXIT = stop" % max(0, st["clock"].remaining() // 1000), green, 1)
        elif not st["running"]:
            bs = st["B_START"]
            col = green if not st["problems"] else gray
            canvas.draw_rect(bs[0], bs[1], bs[2], bs[3], col, 3)
            canvas.draw_string(bs[0] + 70, bs[1] + 38, "START", col, 2)
            for i, pr in enumerate(st["problems"][:4]):
                canvas.draw_string(6, 70 + 16 * i, pr[:56], red, 1)
        canvas.draw_rect(B_EXIT[0], B_EXIT[1], B_EXIT[2], B_EXIT[3], red, 2)
        canvas.draw_string(B_EXIT[0] + 14, B_EXIT[1] + 10, "EXIT", red, 2)
        return canvas
    slot = "-" if st["slot"] is None else str(st["slot"])
    canvas.draw_string(6, 6, "PICK&PLACE  slot %s  bg %s" % (slot, "OK" if st["bg"] else "-"), white, 1)
    canvas.draw_string(6, 24, st["hint"][:60], yellow, 1)
    if st["lim"]:
        canvas.draw_string(6, 42, "SL %d..%d / %d..%d mm" % tuple(v // 10 for v in st["lim"]), gray, 1)
    canvas.draw_rect(B_EXIT[0], B_EXIT[1], B_EXIT[2], B_EXIT[3], red, 2)
    canvas.draw_string(B_EXIT[0] + 14, B_EXIT[1] + 10, "EXIT", red, 2)
    for r, n in zip(STRIP, NAMES):
        label = n if n != "SLOT" else "SLOT " + slot
        col = white if st["ready"] else gray
        canvas.draw_rect(r[0], r[1], r[2], r[3], col, 2)
        canvas.draw_string(r[0] + 8, r[1] + 14, label, col, 1)
    return canvas


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log("fatal:\n" + traceback.format_exc())
