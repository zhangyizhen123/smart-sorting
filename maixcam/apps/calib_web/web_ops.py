# -*- coding: utf-8 -*-
"""网页标定的操作逻辑（不依赖 maix，电脑上可测）。

和 calib_points 写同一个 machine_calib.json、同样的字段和检查：
记录点前必须把指尖降到圆点上；PARK 与 DROP 不能重合；SAFE 至少比 PICK 高 50 µs；
同一个圆点不能记两次。所有串口操作都在 app 主线程里一条一条执行（见 main.py）。

photo 对象只需要 save(path) 和 gray(x0, y0, w, h) -> bytes（灰度，行优先）。
"""

import json
import os
import traceback

import block_detect as bd
import calib_math as cm
from stm32_link import LinkError

LIFT_MIN_US = 1100           # 12-05 用户实测 1300 还没降到底，下限改 1100；LIFT CAL 拟合 ok 后改用拟合范围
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
DEFAULT_LIMITS_10 = (0, 1930, -500, 900)   # 固件默认软限位 X 0~193、Y -50~90 mm
FREE_LIMIT_10 = 3000                         # 固件关掉软限位后的范围 ±300 mm
MIN_LIMIT_SPAN_10 = 200
BC_GRID = 4                  # 放块标定 4x4 = 16 点
BC_MIN_SPAN_10 = 300         # 两个角至少相距 30 mm
BC_SETTLE_MS = 500           # 放下/夹起后等块和夹爪稳定
BC_MIN_GOOD = 8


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
        self.bc = {"state": "idle", "i": 0, "n": 0, "corners": [None, None], "results": [], "msg": ""}
        self.bc_gen = None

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
        for c in ("EN", "MD", "SL,%d,%d,%d,%d" % self.limits(), "LM1"):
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

    # ------------------------------------------------------------ XY 限位（12-05 用户要求可在网页上自己设）
    def limits(self):
        lim = self.d.get("user_limits")
        return tuple(int(v) for v in lim) if lim else DEFAULT_LIMITS_10

    def limits_text(self):
        a, b, c, e = self.limits()
        return "X %.1f~%.1f、Y %.1f~%.1f mm" % (a / 10.0, b / 10.0, c / 10.0, e / 10.0)

    def check_xy(self, x10, y10):
        """软限位开着时，在应用层先拦一道（固件 SL 是第二道）。"""
        if not self.st["lim"]:
            return
        xlo, xhi, ylo, yhi = self.limits()
        if not (xlo <= x10 <= xhi and ylo <= y10 <= yhi):
            raise OpError("(%.1f, %.1f) mm 超出限位 %s" % (x10 / 10.0, y10 / 10.0, self.limits_text()))

    def check_route(self, pts):
        """放块/试走全程开软限位：出发前把每个点都按限位查一遍，免得走到一半才停。"""
        xlo, xhi, ylo, yhi = self.limits()
        for x10, y10 in pts:
            if not (xlo <= x10 <= xhi and ylo <= y10 <= yhi):
                raise OpError("(%.1f, %.1f) mm 超出限位 %s，先改角点/停靠点或限位"
                              % (x10 / 10.0, y10 / 10.0, self.limits_text()))

    def op_limit(self, which=None, values=None, reset=False):
        lim = list(self.limits())
        if reset:
            lim = list(DEFAULT_LIMITS_10)
        elif which is not None:
            idx = {"xmin": 0, "xmax": 1, "ymin": 2, "ymax": 3}.get(which)
            if idx is None:
                raise OpError("which 只能是 xmin/xmax/ymin/ymax")
            p = self.pos()
            lim[idx] = p[0] if idx < 2 else p[1]
        elif values is not None:
            try:
                lim = [int(round(float(v) * 10)) for v in values]
            except (TypeError, ValueError):
                raise OpError("限位要填 4 个数字（mm）")
            if len(lim) != 4:
                raise OpError("限位要填 4 个数字（mm）")
        else:
            raise OpError("limit 需要 which、values 或 reset")
        if any(abs(v) > FREE_LIMIT_10 for v in lim):
            raise OpError("限位不能超出 ±300 mm")
        if lim[1] - lim[0] < MIN_LIMIT_SPAN_10 or lim[3] - lim[2] < MIN_LIMIT_SPAN_10:
            raise OpError("最小值要比最大值至少小 20 mm")
        self.link.command("SL,%d,%d,%d,%d" % tuple(lim), timeout_ms=1000)
        self.d["user_limits"] = None if tuple(lim) == DEFAULT_LIMITS_10 else lim
        self.save()
        self.hint("限位已设为 %s%s" % (self.limits_text(), "" if self.st["lim"] else "（软限位现在是关的，打开后生效）"))

    def go_safe_then(self, x10, y10):
        self.check_xy(x10, y10)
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
        p = self.pos()
        if self.st["lim"]:
            nx, ny = (p[0] + d10, p[1]) if axis == "X" else (p[0], p[1] + d10)
            try:
                self.check_xy(nx, ny)
            except OpError as e:
                raise OpError("%s（要越过请先关软限位，慢慢点）" % e)
        try:
            self.link.jog(axis, d10)
        except LinkError as e:
            if "ERR" in str(e) and self.st["lim"]:
                raise OpError("超出软限位 %s（要越过请先关软限位，慢慢点）" % self.limits_text())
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
        self.hint(("软限位已开：%s" % self.limits_text()) if on else "软限位已关（±300 mm）：没有限位开关，慢慢点！")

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


    # ------------------------------------------------------------ 放块标定（2026-12-05）
    # 夹爪夹一个 40 mm 正方体，天车按 4x4 网格逐点：放下 -> 回停靠点拍照 -> 与背景做差找块中心 -> 回去夹起。
    # 不靠人眼对准，标的直接是「40 mm 物块在画面里的中心 -> 夹爪该去的位置」，高度视差也一并标进去。
    def op_bc_corner(self, idx):
        idx = int(idx)
        if idx not in (0, 1):
            raise OpError("idx 只能是 0 或 1")
        p = self.pos()
        self.bc["corners"][idx] = [p[0], p[1]]
        self.hint("放块区域角 %d = (%.1f, %.1f) mm" % (idx + 1, p[0] / 10.0, p[1] / 10.0))

    def bc_grid(self):
        c0, c1 = self.bc["corners"]
        if c0 is None or c1 is None:
            raise OpError("先把夹爪点动到放块区域的两个对角，分别按「角 1」「角 2」")
        if abs(c0[0] - c1[0]) < BC_MIN_SPAN_10 or abs(c0[1] - c1[1]) < BC_MIN_SPAN_10:
            raise OpError("两个角在 X、Y 方向都要至少相距 30 mm")
        n = BC_GRID
        pts = []
        for j in range(n):
            y = c0[1] + (c1[1] - c0[1]) * j / (n - 1.0)
            row = [c0[0] + (c1[0] - c0[0]) * i / (n - 1.0) for i in range(n)]
            if j % 2:
                row.reverse()            # 蛇形走，少走回头路
            pts += [(int(round(x)), int(round(y))) for x in row]
        return pts

    def op_bc_start(self):
        if self.bc["state"] in ("running", "paused"):
            raise OpError("放块标定已经在进行")
        d = self.d
        for k, name in (("park_x10", "停靠点"), ("lift_safe_us", "安全高度"), ("lift_pick_us", "抓取高度（夹 40 mm 块的高度）")):
            if d[k] is None:
                raise OpError("先记录%s" % name)
        if d["lift_safe_us"] < d["lift_pick_us"] + MIN_LIFT_GAP_US:
            raise OpError("安全高度必须比抓取高度至少高 %d us" % MIN_LIFT_GAP_US)
        grid = self.bc_grid()
        if self.st["grip"] != GRIP_CLOSE_US:
            raise OpError("先把 40 mm 正方体放进夹爪正中，按「闭合」夹住")
        self.check_route(list(grid) + [(d["park_x10"], d["park_y10"])])
        if not self.st["lim"]:
            self.op_lim(True)            # 放块标定全程开软限位
        self.bc.update({"state": "running", "i": 0, "n": len(grid), "results": [], "msg": "开始"})
        self.bc_gen = self._bc_run(grid)
        self.hint("放块标定开始：共 %d 点" % len(grid))

    def op_bc_dry(self):
        """试走：安全高度下依次走放块区域 4 个角再回停靠点，不放块，让人先看会不会碰框架。"""
        if self.bc["state"] in ("running", "paused"):
            raise OpError("放块标定已经在进行")
        d = self.d
        if d["park_x10"] is None or d["lift_safe_us"] is None:
            raise OpError("先记录停靠点和安全高度")
        self.bc_grid()                    # 检查两个角
        c0, c1 = self.bc["corners"]
        route = [(c0[0], c0[1]), (c1[0], c0[1]), (c1[0], c1[1]), (c0[0], c1[1])]
        self.check_route(route + [(d["park_x10"], d["park_y10"])])
        if not self.st["lim"]:
            self.op_lim(True)
        self.bc.update({"state": "running", "i": 0, "n": len(route) + 1, "msg": "试走"})
        self.bc_gen = self._bc_dry(route)
        self.hint("试走开始：安全高度下走 4 个角再回停靠点，不放块。发现要碰框架就按停止，紧急时直接断 24 V")

    def _bc_dry(self, route):
        park = (self.d["park_x10"], self.d["park_y10"])
        for i, (x10, y10) in enumerate(route + [park]):
            self.bc["i"] = i + 1
            self.go_safe_then(x10, y10)
            yield "试走 %d/%d%s" % (i + 1, len(route) + 1, "（停靠点）" if i == len(route) else "")
        self.bc["state"] = "idle"
        self.hint("试走完成：没碰框架就可以按「开始」")

    def op_bc_pause(self):
        if self.bc["state"] == "running":
            self.bc["state"] = "paused"
            self.hint("放块标定已暂停（当前这一步做完才停）")
        elif self.bc["state"] == "paused":
            self.bc["state"] = "running"
            self.hint("放块标定继续")

    def op_bc_stop(self):
        if self.bc_gen is not None:
            self.bc_gen.close()          # 触发 _bc_run 的 finally：升到安全高度
            self.bc_gen = None
        if self.bc["state"] in ("running", "paused"):
            self.bc["state"] = "stopped"
            self.hint("放块标定已停止：块可能还在托盘上，夹爪是张开的")

    def bc_tick(self):
        """主循环每圈调一次：往前走一步（一步最多几秒）。"""
        if self.bc_gen is None or self.bc["state"] != "running":
            return False
        try:
            self.bc["msg"] = next(self.bc_gen)
        except StopIteration:
            self.bc_gen = None
        except Exception as e:
            self.bc_gen = None
            self.bc["state"] = "error"
            self.bc["msg"] = str(e)
            self.hint("放块标定中止：%s" % e)
            self.log("bc abort", traceback.format_exc())
            if isinstance(e, LinkError) and "timeout" in str(e):
                try:
                    self.link.write("ST")     # 通信超时：急停锁存，退出重进 app 才能再动
                except Exception:
                    pass
        return True

    def _bc_run(self, grid):
        d = self.d
        safe, pick = d["lift_safe_us"], d["lift_pick_us"]
        park = (d["park_x10"], d["park_y10"])
        done = False
        try:
            self.go_safe_then(*park)
            yield "拍背景照"
            bg = self.grab_photo()
            os.makedirs(self.out_dir, exist_ok=True)
            bg.save(self.out_dir + "/bc_bg.jpg")
            for i, (x10, y10) in enumerate(grid):
                self.bc["i"] = i + 1
                self.go_safe_then(x10, y10)
                yield "%d/%d 放下" % (i + 1, len(grid))
                self.set_lift(pick)
                self.op_grip(True)
                self.sleep_ms(BC_SETTLE_MS)
                self.set_lift(safe)
                self.go_safe_then(*park)
                yield "%d/%d 拍照" % (i + 1, len(grid))
                photo = self.grab_photo()
                path = "%s/bc_%02d.jpg" % (self.out_dir, i + 1)
                photo.save(path)
                photo.save(self.out_dir + "/bc_last.jpg")
                res = bd.find_block(bg, photo, self.cam_w, self.cam_h)
                self.bc["results"].append({"id": i + 1, "x10": x10, "y10": y10, "photo": path,
                                           "px": None if res is None else [round(res[0], 2), round(res[1], 2)],
                                           "area": None if res is None else res[2]})
                self.log("bc point", i + 1, x10, y10, res)
                yield "%d/%d 夹回" % (i + 1, len(grid))
                self.go_safe_then(x10, y10)
                self.set_lift(pick)
                self.op_grip(False)
                self.sleep_ms(BC_SETTLE_MS)
                self.set_lift(safe)
            self.go_safe_then(*park)
            yield "拟合"
            self._bc_fit()
            done = True
        finally:
            if not done:
                try:
                    self.set_lift(safe)
                except Exception:
                    pass

    def _bc_fit(self):
        good = [r for r in self.bc["results"] if r["px"] is not None]
        dropped = [r["id"] for r in self.bc["results"] if r["px"] is None]
        while True:
            if len(good) < BC_MIN_GOOD:
                self.bc["state"] = "error"
                raise OpError("只有 %d 个点找到了物块（至少 %d）：检查块和托盘颜色是否太接近" % (len(good), BC_MIN_GOOD))
            fit = cm.summarise([tuple(r["px"]) for r in good],
                               [(r["x10"] / 10.0, r["y10"] / 10.0) for r in good])
            loo = fit["loo_mm"]
            med = sorted(loo)[len(loo) // 2]
            k = max(range(len(loo)), key=lambda i: loo[i])
            if loo[k] > max(3.0, 3 * med) and len(good) > BC_MIN_GOOD and len(dropped) < 4:
                dropped.append(good.pop(k)["id"])        # 剔除离群点（块被碰歪、找错）
                continue
            break
        d = self.d
        old = [p for p in d["points"] if p.get("via") != "block40"]
        if old:
            d["dot_points_backup"] = old            # 对点标定的点留作后备
        d["points"] = [{"id": r["id"], "machine_x10": r["x10"], "machine_y10": r["y10"],
                        "pixel": r["px"], "refined": True, "via": "block40", "photo": r["photo"]} for r in good]
        refit(d)
        d["fit"]["method"] = "block40"
        d["fit"]["dropped"] = dropped
        self.save()
        self.bc["state"] = "done"
        self.hint("放块标定完成：留一误差 %.1f mm（最大 %.1f），剔除 %s" % (
            d["fit"]["loo_rms_mm"], d["fit"]["loo_max_mm"], dropped or "无"))

    OPS = {"jog": op_jog, "lift": op_lift, "grip": op_grip, "lim": op_lim, "limit": op_limit, "zero": op_zero,
           "park": op_park, "drop": op_drop, "safe": op_safe, "pick": op_pick,
           "rec": op_rec, "tap": op_tap, "confirm": op_confirm, "cancel": op_cancel,
           "undo": op_undo, "test": op_test, "go_park": op_park_now,
           "bc_corner": op_bc_corner, "bc_start": op_bc_start, "bc_dry": op_bc_dry, "bc_pause": op_bc_pause, "bc_stop": op_bc_stop}

    def run(self, name, args):
        fn = self.OPS.get(name)
        if fn is None:
            raise OpError("未知操作 %s" % name)
        if self.bc["state"] in ("running", "paused") and name not in ("bc_pause", "bc_stop"):
            raise OpError("放块标定进行中：先停止再做别的")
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
            "limits": [v / 10.0 for v in self.limits()], "user_limits": bool(d.get("user_limits")),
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
            "bc": {"state": self.bc["state"], "i": self.bc["i"], "n": self.bc["n"], "msg": self.bc["msg"],
                   "corners": [None if c is None else [c[0] / 10.0, c[1] / 10.0] for c in self.bc["corners"]],
                   "results": [{"id": r["id"], "x": r["x10"] / 10.0, "y": r["y10"] / 10.0, "px": r["px"]}
                               for r in self.bc["results"]]},
            "method": fit.get("method"),
        }
