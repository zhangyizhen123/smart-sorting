# -*- coding: utf-8 -*-
"""网页标定的操作逻辑（不依赖 maix，电脑上可测）。

和 calib_points 写同一个 machine_calib.json、同样的字段和检查：
记录点前必须把指尖降到圆点上；PARK 与 DROP 不能重合；SAFE 至少比 PICK 高 50 µs；
同一个圆点不能记两次。所有串口操作都在 app 主线程里一条一条执行（见 main.py）。

photo 对象只需要 save(path) 和 gray(x0, y0, w, h) -> bytes（灰度，行优先）。
"""

import json
import os

import calib_math as cm
from stm32_link import LinkError

LIFT_MIN_US = 1300           # 和 calib_points 相同的保守窗口；LIFT CAL 拟合 ok 后改用拟合范围
LIFT_MAX_US = 1700
SLEW_US_PER_MS = 2           # 固件 SV_SLEW：每毫秒最多变 2 us
GRIP_OPEN_US = 1900
GRIP_CLOSE_US = 1300
REC_LIFT_SLACK_US = 30
NEAR_XY_10 = 100
MIN_LIFT_GAP_US = 50
SAME_DOT_PX = 20
TAP_RADIUS = 24
JOG_MAX_10 = 200             # 网页每次点动最多 20 mm
JOG_SETTLE_MS = 120
LIFT_NUDGE_MAX = 100


class OpError(Exception):
    pass


def empty_data(cam_w=640, cam_h=480):
    return {"version": 1, "camera": [cam_w, cam_h], "points": [], "park_x10": None,
            "park_y10": None, "drop_x10": None, "drop_y10": None,
            "lift_safe_us": None, "lift_pick_us": None, "fit": None,
            "lift_points": [], "lift": None,
            "note": "machine units are 0.1 mm, relative to the ZERO mark set at each power-on"}


def near_xy(p, x10, y10):
    return (x10 is not None and y10 is not None
            and abs(p[0] - x10) < NEAR_XY_10 and abs(p[1] - y10) < NEAR_XY_10)


def refit(d):
    pts = [p for p in d["points"] if p.get("pixel")]
    if len(pts) < cm.MIN_POINTS:
        d["fit"] = None
        return
    px = [tuple(p["pixel"]) for p in pts]
    mm = [(p["machine_x10"] / 10.0, p["machine_y10"] / 10.0) for p in pts]
    try:
        d["fit"] = cm.summarise(px, mm)
    except ValueError as e:
        d["fit"] = {"error": str(e)}


class Ops:
    def __init__(self, link, grab_photo, out_dir, log=None, sleep_ms=None, cam_w=640, cam_h=480):
        self.link = link
        self.grab_photo = grab_photo
        self.out_dir = out_dir
        self.data_path = out_dir + "/machine_calib.json"
        self.pending_photo_path = out_dir + "/pending.jpg"
        self.log = log or (lambda *a: None)
        self.sleep_ms = sleep_ms or (lambda ms: None)
        self.cam_w, self.cam_h = cam_w, cam_h
        self.d = self.load()
        lf = self.d.get("lift") or {}
        lo, hi = (lf["us_safe_min"], lf["us_safe_max"]) if lf.get("ok") else (LIFT_MIN_US, LIFT_MAX_US)
        self.st = {"lift": None, "grip": None, "lim": True, "lift_lo": lo, "lift_hi": hi,
                   "pending": None, "photo": None, "photo_seq": 0, "tap": None, "refined": None,
                   "hint": "", "test": None, "zeroed_here": False}

    # ------------------------------------------------------------ 数据
    def load(self):
        try:
            with open(self.data_path, encoding="utf-8") as f:
                d = json.load(f)
            base = empty_data(self.cam_w, self.cam_h)
            base.update(d)
            return base
        except Exception:
            return empty_data(self.cam_w, self.cam_h)

    def save(self):
        os.makedirs(self.out_dir, exist_ok=True)
        tmp = self.data_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.d, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())      # 设备脏页 30 s 才落盘
        os.replace(tmp, self.data_path)
        try:
            os.sync()
        except Exception:
            pass

    def hint(self, s):
        self.st["hint"] = s
        self.log("hint", s)

    # ------------------------------------------------------------ 串口小工具
    def init(self):
        for c in ("EN", "MD", "LM1"):
            try:
                self.link.command(c, timeout_ms=1000)
            except LinkError as e:
                self.hint("初始化 %s 失败：%s" % (c, e))
        try:
            sv = self.link.query_sv()
            if sv and sv[1]:
                self.st["lift"] = sv[1]
            if sv and sv[2]:
                self.st["grip"] = sv[2]
            self.link.query_pos()
        except LinkError as e:
            self.hint("STM32 没有应答，检查串口：%s" % e)

    def set_lift(self, us):
        us = max(self.st["lift_lo"], min(self.st["lift_hi"], int(us)))
        cur = self.st["lift"] if self.st["lift"] is not None else self.st["lift_hi"]
        self.link.servo(2, us)
        self.sleep_ms(int(abs(us - cur) / SLEW_US_PER_MS) + 150)   # 等舵机按斜坡走到位
        self.st["lift"] = us

    def go_safe_then(self, x10, y10):
        if self.d["lift_safe_us"] is None:
            raise OpError("先记录安全高度（SAFE）")
        self.set_lift(self.d["lift_safe_us"])
        self.link.move_abs(x10, y10)
        self.link.query_pos()

    def pos(self):
        p = self.link.pos
        if p is None:
            p = self.link.query_pos()
        return p

    # ------------------------------------------------------------ 操作
    def op_jog(self, axis, d10):
        if axis not in ("X", "Y"):
            raise OpError("axis 只能是 X 或 Y")
        d10 = int(d10)
        if d10 == 0 or abs(d10) > JOG_MAX_10:
            raise OpError("每次点动 0.1~%d mm" % (JOG_MAX_10 // 10))
        try:
            self.link.jog(axis, d10)
        except LinkError as e:
            if "ERR" in str(e) and self.st["lim"]:
                raise OpError("超出软限位 X 0~193、Y -50~90 mm（要越过请先关软限位，慢慢点）")
            raise
        self.sleep_ms(JOG_SETTLE_MS)
        self.link.query_pos()

    def op_lift(self, to=None, delta=None):
        if to == "top":
            self.set_lift(self.st["lift_hi"])
        elif to == "bottom":
            self.set_lift(self.st["lift_lo"])
        elif delta is not None:
            delta = int(delta)
            if not 0 < abs(delta) <= LIFT_NUDGE_MAX:
                raise OpError("微调每次 1~%d us" % LIFT_NUDGE_MAX)
            if self.st["lift"] is None:
                raise OpError("升降位置未知，先按一次「升到顶」")
            self.set_lift(self.st["lift"] + delta)
        else:
            raise OpError("lift 需要 to=top/bottom 或 delta")
        self.hint("升降 %d us（范围 %d~%d）" % (self.st["lift"], self.st["lift_lo"], self.st["lift_hi"]))

    def op_grip(self, open):
        us = GRIP_OPEN_US if open else GRIP_CLOSE_US
        self.link.servo(3, us)
        self.st["grip"] = us

    def op_lim(self, on):
        self.link.command("LM1" if on else "LM0", timeout_ms=1000)
        self.st["lim"] = bool(on)
        self.hint("软限位已开：X 0~193、Y -50~90 mm" if on else "软限位已关（±300 mm）：没有限位开关，慢慢点！")

    def op_zero(self):
        self.link.command("ZH", timeout_ms=1000)
        self.link.query_pos()
        self.st["zeroed_here"] = True
        self.hint("零点已设在当前位置（标定都以这个零点为准）")

    def op_park(self):
        p = self.pos()
        if near_xy(p, self.d["drop_x10"], self.d["drop_y10"]):
            raise OpError("停靠点离投放孔不到 10 mm")
        self.d["park_x10"], self.d["park_y10"] = p[0], p[1]
        self.save()
        self.hint("停靠点 = (%.1f, %.1f) mm" % (p[0] / 10.0, p[1] / 10.0))

    def op_drop(self):
        p = self.pos()
        if near_xy(p, self.d["park_x10"], self.d["park_y10"]):
            raise OpError("投放孔离停靠点不到 10 mm：先点动到投放孔正上方")
        self.d["drop_x10"], self.d["drop_y10"] = p[0], p[1]
        self.save()
        self.hint("投放孔 = (%.1f, %.1f) mm" % (p[0] / 10.0, p[1] / 10.0))

    def op_safe(self):
        us = self.st["lift"]
        if us is None:
            raise OpError("升降位置未知")
        pick = self.d["lift_pick_us"]
        if pick is not None and us < pick + MIN_LIFT_GAP_US:
            raise OpError("安全高度必须比抓取高度（%d us）至少高 %d us" % (pick, MIN_LIFT_GAP_US))
        self.d["lift_safe_us"] = us
        self.save()
        self.hint("安全高度 = %d us" % us)

    def op_pick(self):
        us = self.st["lift"]
        if us is None:
            raise OpError("升降位置未知")
        safe = self.d["lift_safe_us"]
        if safe is not None and us > safe - MIN_LIFT_GAP_US:
            raise OpError("抓取高度必须比安全高度（%d us）至少低 %d us" % (safe, MIN_LIFT_GAP_US))
        self.d["lift_pick_us"] = us
        self.save()
        self.hint("抓取高度 = %d us" % us)

    def rec_lift_max(self):
        if self.d.get("lift_pick_us") is not None:
            return self.d["lift_pick_us"] + REC_LIFT_SLACK_US
        return self.st["lift_lo"] + 2 * REC_LIFT_SLACK_US

    def op_rec(self):
        if self.d["park_x10"] is None:
            raise OpError("先设停靠点（PARK），拍照时夹爪停在那里")
        if self.d["lift_safe_us"] is None:
            raise OpError("先记录安全高度（SAFE）")
        low = self.rec_lift_max()
        if self.st["lift"] is None or self.st["lift"] > low:
            raise OpError("先把指尖降到圆点上再记录（升降 %s > %d us）" % (self.st["lift"], low))
        p = self.link.query_pos()
        self.st["pending"] = {"machine_x10": p[0], "machine_y10": p[1], "lift_us": self.st["lift"]}
        self.go_safe_then(self.d["park_x10"], self.d["park_y10"])
        photo = self.grab_photo()
        os.makedirs(self.out_dir, exist_ok=True)
        photo.save(self.pending_photo_path)
        self.st.update({"photo": photo, "photo_seq": self.st["photo_seq"] + 1, "tap": None, "refined": None})
        self.hint("在照片上点圆点中心，再按「确认」")

    def op_tap(self, x, y):
        if self.st["pending"] is None:
            raise OpError("没有待确认的点")
        x, y = float(x), float(y)
        if not (0 <= x < self.cam_w and 0 <= y < self.cam_h):
            raise OpError("点在照片外")
        self.st["tap"] = (round(x, 1), round(y, 1))
        self.st["refined"] = None
        r = TAP_RADIUS
        x0, y0 = max(0, int(x) - r), max(0, int(y) - r)
        w = min(self.cam_w, int(x) + r + 1) - x0
        h = min(self.cam_h, int(y) + r + 1) - y0
        try:
            gray = self.st["photo"].gray(x0, y0, w, h)
            res = cm.refine_dot(gray, w, h, x - x0, y - y0, radius=r)
        except Exception as e:
            self.log("refine fail", e)
            res = None
        if res is not None:
            self.st["refined"] = (round(res[0] + x0, 2), round(res[1] + y0, 2))
            self.hint("找到圆点中心（蓝十字），对就按「确认」")
        else:
            self.hint("没找到圆点，按点击位置记（红十字）；不准就再点一次")

    def op_confirm(self):
        if self.st["pending"] is None or self.st["tap"] is None:
            raise OpError("先在照片上点圆点")
        px = self.st["refined"] or self.st["tap"]
        for q in self.d["points"]:
            if (q["pixel"][0] - px[0]) ** 2 + (q["pixel"][1] - px[1]) ** 2 < SAME_DOT_PX ** 2:
                raise OpError("和 %d 号点是同一个圆点，换一个圆点" % q["id"])
        n = len(self.d["points"]) + 1
        photo_path = "%s/pt_%02d.jpg" % (self.out_dir, n)
        self.st["photo"].save(photo_path)
        pt = dict(self.st["pending"])
        pt.update({"id": n, "pixel_tap": list(self.st["tap"]), "pixel": list(px),
                   "refined": self.st["refined"] is not None, "photo": photo_path, "via": "web"})
        self.d["points"].append(pt)
        refit(self.d)
        self.save()
        self.st.update({"pending": None, "photo": None, "tap": None, "refined": None})
        fit = self.d.get("fit") or {}
        if fit.get("loo_rms_mm") is not None:
            self.hint("%d 号点已保存；留一误差 %.1f mm（最大 %.1f）" % (n, fit["loo_rms_mm"], fit["loo_max_mm"]))
        else:
            self.hint("%d 号点已保存（满 %d 个点才算误差）" % (n, cm.MIN_POINTS))

    def op_cancel(self):
        self.st.update({"pending": None, "photo": None, "tap": None, "refined": None})
        self.hint("已放弃这个点")

    def op_undo(self):
        if not self.d["points"]:
            raise OpError("没有可撤销的点")
        p = self.d["points"].pop()
        refit(self.d)
        self.save()
        self.hint("已删除 %d 号点" % p["id"])

    def op_test(self, x, y):
        fit = self.d.get("fit") or {}
        if "matrix" not in fit:
            raise OpError("至少 %d 个点才能测试" % cm.MIN_POINTS)
        if self.d["lift_pick_us"] is None:
            raise OpError("先记录抓取高度（PICK）")
        mx, my = cm.project(fit["matrix"], (float(x), float(y)))
        tgt = (int(round(mx * 10)), int(round(my * 10)))
        self.go_safe_then(tgt[0], tgt[1])
        self.set_lift(self.d["lift_pick_us"])
        self.st["test"] = {"px": [float(x), float(y)], "x10": tgt[0], "y10": tgt[1]}
        self.hint("已到 (%.1f, %.1f) mm 并降到抓取高度，看指尖是否对准" % (tgt[0] / 10.0, tgt[1] / 10.0))

    def op_park_now(self):
        if self.d["park_x10"] is None:
            raise OpError("还没有停靠点")
        self.go_safe_then(self.d["park_x10"], self.d["park_y10"])
        self.st["test"] = None
        self.hint("已回停靠点")

    OPS = {"jog": op_jog, "lift": op_lift, "grip": op_grip, "lim": op_lim, "zero": op_zero,
           "park": op_park, "drop": op_drop, "safe": op_safe, "pick": op_pick,
           "rec": op_rec, "tap": op_tap, "confirm": op_confirm, "cancel": op_cancel,
           "undo": op_undo, "test": op_test, "go_park": op_park_now}

    def run(self, name, args):
        fn = self.OPS.get(name)
        if fn is None:
            raise OpError("未知操作 %s" % name)
        self.log("op", name, args)
        return fn(self, **(args or {}))

    # ------------------------------------------------------------ 给网页的状态
    def state(self):
        d, st = self.d, self.st
        fit = d.get("fit") or {}
        loo = fit.get("loo_mm") or []
        pts = []
        for i, p in enumerate(d["points"]):
            pts.append({"id": p["id"], "x": p["machine_x10"] / 10.0, "y": p["machine_y10"] / 10.0,
                        "px": p["pixel"], "lift_us": p.get("lift_us"),
                        "loo_mm": round(loo[i], 2) if i < len(loo) else None})
        pos = self.link.pos
        return {
            "pos": None if pos is None else {"x": pos[0] / 10.0, "y": pos[1] / 10.0, "slot": pos[2]},
            "alive": self.link.alive(),
            "lift": st["lift"], "lift_lo": st["lift_lo"], "lift_hi": st["lift_hi"],
            "rec_lift_max": self.rec_lift_max(),
            "grip": st["grip"], "lim": st["lim"], "hint": st["hint"],
            "pending": st["pending"] is not None, "photo_seq": st["photo_seq"],
            "tap": st["tap"], "refined": st["refined"], "test": st["test"],
            "park": None if d["park_x10"] is None else [d["park_x10"] / 10.0, d["park_y10"] / 10.0],
            "drop": None if d["drop_x10"] is None else [d["drop_x10"] / 10.0, d["drop_y10"] / 10.0],
            "safe_us": d["lift_safe_us"], "pick_us": d["lift_pick_us"],
            "points": pts,
            "fit": None if "matrix" not in fit else {
                "fit_rms_mm": round(fit["fit_rms_mm"], 2), "fit_max_mm": round(fit["fit_max_mm"], 2),
                "loo_rms_mm": None if fit.get("loo_rms_mm") is None else round(fit["loo_rms_mm"], 2),
                "loo_max_mm": None if fit.get("loo_max_mm") is None else round(fit["loo_max_mm"], 2)},
            "camera": [self.cam_w, self.cam_h],
        }
