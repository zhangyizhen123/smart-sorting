"""比赛一键启动的纯逻辑（无 maix 依赖，PC 上可单测）。

- RunClock：每轮 3 分钟总时限 + 15 秒无动作监视。
- Button：实体按钮去抖，短按 = 启动，长按 = 停止。
- load_cfg / preflight：开跑前自检。
- assign_classes：把模型检测框对到背景差分块上，得到 (形状, 颜色)。
- run_round：一轮的主循环，所有硬件动作通过 env 回调完成，所以能用假 env 测。
"""

import json

ROUND_MS = 180000
IDLE_LIMIT_MS = 15000
IDLE_WARN_MS = 11000
LONG_PRESS_MS = 1500
DEBOUNCE_MS = 40

DEFAULT_CFG = {
    "enabled": False,            # True：app 启动后进待机，只显示 START / EXIT
    "button_pin": None,          # MaixCAM 引脚名（如 "A19"），None = 只用触屏 START
    "button_func": None,         # pinmap 功能名（如 "GPIO0_A19"），按板上实际填
    "button_active_low": True,   # 接 GND 的按钮 + 内部上拉
    "auto_trigger": False,       # True：背景拍好后，托盘出现物块并稳定 2 s 就自动开始
    "model": "/root/models/shape_seg/shape_seg.mud",
    "colors": "/root/sorting/calib/colors.json",
    "round_ms": ROUND_MS,
    "settle_timeout_ms": 2500,
    "min_score": 0.35,
    "assume_zeroed": False,      # 旧固件（无 ZQ）时操作者保证已对零才设 True
    "use_display_classes_only": True,   # 屏幕只有 16 张图，其余类别不抓（第一次验收范围）
}


def load_cfg(path):
    cfg = dict(DEFAULT_CFG)
    try:
        with open(path, encoding="utf-8") as f:
            cfg.update(json.load(f))
    except (OSError, ValueError):
        pass
    return cfg


class RunClock:
    def __init__(self, now, round_ms=ROUND_MS, idle_ms=IDLE_LIMIT_MS):
        self.now, self.round_ms, self.idle_ms = now, round_ms, idle_ms
        self.t0 = self.last_action = None

    def start(self):
        self.t0 = self.last_action = self.now()

    def action(self):
        """每发一条会让机械动的指令就调用一次。"""
        self.last_action = self.now()

    def elapsed(self):
        return 0 if self.t0 is None else self.now() - self.t0

    def remaining(self):
        return self.round_ms - self.elapsed()

    def idle(self):
        return 0 if self.last_action is None else self.now() - self.last_action

    def expired(self):
        return self.t0 is not None and self.remaining() <= 0

    def idle_danger(self):
        return self.t0 is not None and self.idle() >= IDLE_WARN_MS


class Button:
    """feed(pressed, now_ms) -> None | "short" | "long"。
    松手时按下不足 LONG_PRESS_MS 给 "short"；按住达到 LONG_PRESS_MS 立刻给一次 "long"。
    小于 DEBOUNCE_MS 的抖动忽略。"""

    def __init__(self):
        self.down_at = None
        self.fired = False

    def feed(self, pressed, now):
        if pressed:
            if self.down_at is None:
                self.down_at, self.fired = now, False
            elif not self.fired and now - self.down_at >= LONG_PRESS_MS:
                self.fired = True
                return "long"
            return None
        if self.down_at is None:
            return None
        dt, fired = now - self.down_at, self.fired
        self.down_at = None
        if not fired and dt >= DEBOUNCE_MS:
            return "short"
        return None

    def held_long(self):
        return self.fired and self.down_at is not None


def preflight(calib, missing, zero_ok, link_ok, camera_ok, bg_ok, model_ok, colors_ok):
    """返回问题列表；空表 = 可以开跑。"""
    p = []
    if calib is None:
        p.append("calib file missing")
    for m in missing or []:
        p.append("calib incomplete: %s" % m)
    if not link_ok:
        p.append("STM32 no reply")
    if zero_ok is False:
        p.append("NOT ZEROED (ZQ,0)")
    elif zero_ok is None:
        p.append("old firmware: cannot confirm zero")
    if not camera_ok:
        p.append("camera no frame")
    if not bg_ok:
        p.append("background missing")
    if not model_ok:
        p.append("shape model not loaded")
    if not colors_ok:
        p.append("colors.json missing")
    return p


def _inside(b, x, y):
    return b["x"] <= x < b["x"] + b["w"] and b["y"] <= y < b["y"] + b["h"]


def assign_classes(blobs, dets, labels, color_fn, min_score=0.35):
    """给每个块写 cls_shape / cls_color / cls_score（认不出写 None）。
    dets：[{x,y,w,h,class_id,score}]，已做跨类别 NMS。块中心落在多个框里取得分最高的。
    color_fn(blob) -> 颜色名或 None（拒识）。"""
    for b in blobs:
        best = None
        for d in dets:
            if d["score"] >= min_score and _inside(d, b["cx"], b["cy"]) and (best is None or d["score"] > best["score"]):
                best = d
        b["cls_shape"] = labels[best["class_id"]] if best else None
        b["cls_score"] = best["score"] if best else 0.0
        b["cls_color"] = color_fn(b) if best else None
    return blobs


def make_accept(book, allowed=None):
    """给 pick_logic.choose_pick 用的过滤：形状、颜色都认出来、在允许范围内、有盒子可放。"""
    def accept(b):
        s, c = b.get("cls_shape"), b.get("cls_color")
        if s is None or c is None:
            return False
        if allowed is not None and (_canon(s), c) not in allowed:
            return False
        return book.lookup(s, c)[0] is not None
    return accept


def _canon(shape):
    return "cone" if shape == "tetrahedron" else shape


def run_round(env, clock, book, max_steps=60, push_max=6):
    """一轮主循环。env 回调：
      settle() -> bool          在停靠点等画面静止（比赛里超时短）
      scan() -> blobs           拍照、背景差分、分类（块上带 cls_*）
      choose(blobs, missed, accept) -> (blob|None, skipped)
      push(blobs) -> bool       推开一处，推不了 False
      pick(blob, slot) -> True 已取走 / False 没夹到
      show(seq, shape, color, total) -> bool   串口屏显示完才返回 True
      note(msg)
    返回统计 dict；结束原因在 "end"。"""
    stat = {"picked": 0, "missed": 0, "pushes": 0, "skipped_last": 0, "end": "", "shown_fail": 0}
    missed = []
    accept = make_accept(book, env.allowed)
    for _ in range(max_steps):
        if clock.expired():
            stat["end"] = "time_up"
            break
        if not env.settle():
            stat["end"] = "not_settled"
            # 还在动就不抓；再看一次，仍不静止才放弃
            if not env.settle():
                break
            stat["end"] = ""
        blobs = env.scan()
        if not blobs:
            stat["end"] = "tray_empty"
            break
        b, skipped = env.choose(blobs, missed, accept)
        if b is None:
            stat["skipped_last"] = skipped
            if stat["pushes"] < push_max and env.push(blobs):
                stat["pushes"] += 1
                clock.action()
                continue
            stat["end"] = "nothing_pickable"
            break
        n, why = book.lookup(b["cls_shape"], b["cls_color"])
        clock.action()
        ok = env.pick(b, book.slot(n))
        if ok is False:
            stat["missed"] += 1
            missed.append(b["m10"])
            if stat["missed"] >= 3:
                stat["end"] = "too_many_miss"
                break
            continue
        book.commit(b["cls_shape"], b["cls_color"])
        stat["picked"] += 1
        shown = False
        for _t in range(3):
            if env.show(stat["picked"], _canon(b["cls_shape"]), b["cls_color"], stat["picked"]):
                shown = True
                break
        if not shown:
            stat["shown_fail"] += 1
        clock.action()
    else:
        stat["end"] = "max_steps"
    return stat
