"""Pure logic for the pick_place app (no maix imports, unit-tested on a PC).

- load_calib: read machine_calib.json written by calib_points and list what is missing
- limits_for: soft-limit window (SL) that covers park / drop / calibration points
- detect_blobs: background-difference object detection on small RGB frames
- pick_plan: the step list for one pick -> drop cycle
- pick_lift_us: grip height by block size, using the lift calibration (LIFT CAL page)
"""

import json
import math

import calib_math as cm
import lift_math as lm

# 固件默认软限位（0.1 mm），见 AGENTS.md 硬件要点
DEFAULT_LIMITS = (0, 1930, -500, 900)
FREE_LIMIT = 3000           # 固件 LIM_FREE_10: SL 参数不能超出 +-300 mm
LIMIT_MARGIN = 50           # 在记录过的位置外再留 5 mm
MIN_LIFT_GAP_US = 50        # 与 calib_points 的检查一致：安全高度至少比抓取高度高 50 us


def load_calib(path):
    """Return (calib dict, list of missing item names)."""
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    missing = []
    fit = d.get("fit") or {}
    if not fit.get("matrix"):
        missing.append("fit (need >= %d points)" % cm.MIN_POINTS)
    for k in ("park_x10", "drop_x10", "lift_safe_us", "lift_pick_us"):
        if d.get(k) is None:
            missing.append(k.replace("_x10", ""))
    # 11-29 早上那份标定 SAFE=PICK=1300、PARK=DROP=(0,0)：抓取时升降根本不动、投放就在停靠点。
    # 标定 app 现在会拦，但旧文件要在这里拦住，提示重新记录。
    if d.get("lift_safe_us") is not None and d.get("lift_pick_us") is not None \
            and d["lift_safe_us"] < d["lift_pick_us"] + MIN_LIFT_GAP_US:
        missing.append("SAFE must be >= PICK + %d us (re-record SAFE/PICK)" % MIN_LIFT_GAP_US)
    if d.get("park_x10") is not None and d.get("drop_x10") is not None \
            and (d["park_x10"], d.get("park_y10")) == (d["drop_x10"], d.get("drop_y10")):
        missing.append("DROP equals PARK (re-record DROP over the hole)")
    return d, missing


def fit_matrix(calib):
    """这里找块用的是背景差分轮廓的重心，和放块标定里的「自动找块」同一种量法，
    所以有 fit_auto 就用它；人工标的是块顶面中心，两者在画面里差 20~40 像素（12-06 实测）。"""
    fa = calib.get("fit_auto") or {}
    if fa.get("matrix") and (calib.get("fit") or {}).get("method") == "block40":
        return fa["matrix"]
    return calib["fit"]["matrix"]


def pixel_to_machine10(calib, px, py):
    x, y = cm.project(fit_matrix(calib), (px, py))
    return int(round(x * 10)), int(round(y * 10))


def limits_for(calib, extra=()):
    """SL window (xlo, xhi, ylo, yhi) in 0.1 mm covering every recorded position.

    Returns None when the firmware default already covers them (then LM1 is enough).
    """
    if calib.get("user_limits"):          # 12-05：网页标定里用户自己设的 XY 限位优先
        out = tuple(int(v) for v in calib["user_limits"])
        return None if out == DEFAULT_LIMITS else out
    pts = list(extra)
    for kx, ky in (("park_x10", "park_y10"), ("drop_x10", "drop_y10")):
        if calib.get(kx) is not None:
            pts.append((calib[kx], calib[ky]))
    for p in calib.get("points") or []:
        pts.append((p["machine_x10"], p["machine_y10"]))
    xlo, xhi, ylo, yhi = DEFAULT_LIMITS
    for x, y in pts:
        xlo = min(xlo, x - LIMIT_MARGIN)
        xhi = max(xhi, x + LIMIT_MARGIN)
        ylo = min(ylo, y - LIMIT_MARGIN)
        yhi = max(yhi, y + LIMIT_MARGIN)
    out = (max(xlo, -FREE_LIMIT), min(xhi, FREE_LIMIT), max(ylo, -FREE_LIMIT), min(yhi, FREE_LIMIT))
    return None if out == DEFAULT_LIMITS else tuple(int(v) for v in out)


def in_limits(lim, x10, y10):
    xlo, xhi, ylo, yhi = lim or DEFAULT_LIMITS
    return xlo <= x10 <= xhi and ylo <= y10 <= yhi


# ---------------------------------------------------------------- detection
def detect_blobs(bg, cur, w, h, scale=1, thr=45, min_area=12, max_area=None, ignore=None):
    """Find objects that differ from the empty-tray background.

    ``bg`` / ``cur`` are RGB888 bytes of the same small frame (w x h).  A pixel is
    foreground when any channel differs by more than ``thr``.  4-connected regions
    with ``min_area`` <= area <= ``max_area`` (in small-frame pixels) are returned,
    largest first, as dicts with centroid / bbox in full-resolution pixels
    (small coords * ``scale``), area, and the mean RGB of ``cur`` over the region.
    ``ignore`` is an optional (x, y, w, h) rectangle in small-frame pixels to skip.
    """
    n = w * h
    if len(bg) < n * 3 or len(cur) < n * 3:
        raise ValueError("frame bytes too short for %dx%d RGB" % (w, h))
    if max_area is None:
        max_area = n // 4
    mask = bytearray(n)
    for i in range(n):
        j = 3 * i
        if (abs(cur[j] - bg[j]) > thr or abs(cur[j + 1] - bg[j + 1]) > thr
                or abs(cur[j + 2] - bg[j + 2]) > thr):
            mask[i] = 1
    if ignore is not None:
        ix, iy, iw, ih = ignore
        for yy in range(max(0, iy), min(h, iy + ih)):
            for xx in range(max(0, ix), min(w, ix + iw)):
                mask[yy * w + xx] = 0
    blobs = []
    for start in range(n):
        if mask[start] != 1:
            continue
        mask[start] = 2
        stack = [start]
        sx = sy = cnt = 0
        sr = sg = sb = 0
        x0, y0, x1, y1 = w, h, -1, -1
        while stack:
            i = stack.pop()
            x, y = i % w, i // w
            sx += x
            sy += y
            cnt += 1
            j = 3 * i
            sr += cur[j]
            sg += cur[j + 1]
            sb += cur[j + 2]
            if x < x0:
                x0 = x
            if x > x1:
                x1 = x
            if y < y0:
                y0 = y
            if y > y1:
                y1 = y
            for k in ((i - 1) if x > 0 else -1, (i + 1) if x < w - 1 else -1,
                      (i - w) if y > 0 else -1, (i + w) if y < h - 1 else -1):
                if k >= 0 and mask[k] == 1:
                    mask[k] = 2
                    stack.append(k)
        if min_area <= cnt <= max_area:
            blobs.append({
                "cx": (sx / cnt + 0.5) * scale, "cy": (sy / cnt + 0.5) * scale,
                "area": cnt * scale * scale,
                "bbox": (x0 * scale, y0 * scale, (x1 - x0 + 1) * scale, (y1 - y0 + 1) * scale),
                "rgb": (sr // cnt, sg // cnt, sb // cnt),
            })
    blobs.sort(key=lambda b: -b["area"])
    return blobs


def color_name(rgb):
    """Coarse colour label for display/logging (the trained model gives the real class)."""
    r, g, b = [v / 255.0 for v in rgb]
    mx, mn = max(r, g, b), min(r, g, b)
    if mx < 0.2:
        return "black"
    if mx - mn < 0.12:
        return "white" if mx > 0.75 else "gray"
    d = mx - mn
    if mx == r:
        hue = (60 * ((g - b) / d)) % 360
    elif mx == g:
        hue = 60 * ((b - r) / d) + 120
    else:
        hue = 60 * ((r - g) / d) + 240
    for limit, name in ((15, "red"), (40, "orange"), (70, "yellow"), (160, "green"),
                        (200, "cyan"), (255, "blue"), (290, "purple"), (340, "pink"), (360, "red")):
        if hue < limit:
            return name
    return "red"


def nearest_blob(blobs, x, y, radius):
    best, bd = None, radius * radius
    for b in blobs:
        d = (b["cx"] - x) ** 2 + (b["cy"] - y) ** 2
        if d <= bd:
            best, bd = b, d
    return best


# ---------------------------------------------------------------- lift by block size
SIZE_CLASSES_MM = (10, 20, 30, 40)   # 25 / 50 / 75 / 100 % 四档（AGENTS.md 物块尺寸表）
GRIP_FRACTION = 0.4                  # 指尖下到物块高度的 40%（球、圆锥都在下半部夹）
GRIP_MIN_MM = 3.0                    # 指尖离托盘至少 3 mm，不刮托盘
GRIP_MAX_MM = 16.0


def footprint_mm(calib, blob):
    """检测框面积换算成托盘平面上的等效直径（mm）。斜视会把侧面也算进来，偏大。"""
    m = fit_matrix(calib)
    cx, cy = blob["cx"], blob["cy"]
    p0 = cm.project(m, (cx, cy))
    px = cm.project(m, (cx + 10.0, cy))
    py = cm.project(m, (cx, cy + 10.0))
    ax, ay = (px[0] - p0[0]) / 10.0, (px[1] - p0[1]) / 10.0
    bx, by = (py[0] - p0[0]) / 10.0, (py[1] - p0[1]) / 10.0
    area_mm2 = blob["area"] * abs(ax * by - ay * bx)
    return 2.0 * math.sqrt(area_mm2 / math.pi)


def size_class_mm(d_mm):
    """最接近的尺寸档（按比例比较，10 和 20 之间以 14 mm 为界）。"""
    return min(SIZE_CLASSES_MM, key=lambda s: abs(math.log(max(d_mm, 1.0) / s)))


def grip_height_mm(size_mm):
    return max(GRIP_MIN_MM, min(GRIP_MAX_MM, GRIP_FRACTION * size_mm))


def pick_lift_us(calib, blob=None):
    """抓取时升降下到的脉宽，返回 (us, info)。

    升降已标定（machine_calib.json 的 lift.ok）且有检测框时：按物块尺寸档求指尖目标高度，
    在标定出的安全脉宽范围内反查脉宽。否则用标定 app 记录的固定 PICK 高度。
    """
    lift = calib.get("lift") or {}
    fixed = calib["lift_pick_us"]
    if blob is None or not lift.get("ok") or not (calib.get("fit") or {}).get("matrix"):
        return fixed, {"mode": "fixed"}
    d = footprint_mm(calib, blob)
    size = size_class_mm(d)
    target = grip_height_mm(size)
    best = lm.us_for_height(lift, target, int(lift["us_safe_min"]), int(lift["us_safe_max"]))
    if best is None:
        return fixed, {"mode": "fixed", "why": "no pulse reaches %.1f mm" % target}
    return int(best[0]), {"mode": "size", "footprint_mm": round(d, 1), "size_mm": size,
                          "target_mm": round(target, 1), "tip_mm": round(best[1], 1)}


# ---------------------------------------------------------------- motion plan
def pick_plan(calib, target10, grip_open, grip_close, slot=None, pick_us=None):
    """Steps for one cycle: (kind, args...).

    kinds: lift us | grip us | move x10 y10 | turn slot | wait ms
    Always travels at the safe lift height; lowers only above the target.
    """
    safe = calib["lift_safe_us"]
    pick = calib["lift_pick_us"] if pick_us is None else pick_us
    steps = [("lift", safe), ("grip", grip_open), ("move", target10[0], target10[1]),
             ("lift", pick), ("wait", 250), ("grip", grip_close), ("wait", 400),
             ("lift", safe)]
    if slot is not None:
        steps.append(("turn", int(slot)))
    steps += [("move", calib["drop_x10"], calib["drop_y10"]), ("grip", grip_open),
              ("wait", 400), ("move", calib["park_x10"], calib["park_y10"])]
    return steps


# ---------------------------------------------------------------- 画面静止 / 选块（2026-12-06）
SETTLE_THR = 45            # 两帧任一通道差超过它算「变了」（与背景差分同一阈值）
SETTLE_FRAC = 0.002        # 变化像素占比低于它算静止（小图 160x120 约 38 个像素）
GRIP_CLEAR_MM = 10.0       # 物块边缘到最近的别的物块至少要空出这么多，夹爪手指才下得去
CLUSTER_MM = 75.0          # 等效直径超过它多半是几块挨在一起被当成一块（单个 40 mm 块含侧面、影子约 55~67）
CLUSTER_ASPECT = 1.8       # 外接框长宽比超过它也当成挨在一起
MISS_SKIP_MM = 15.0        # 这一轮 AUTO 里夹失败过的位置附近不再硬夹


def change_fraction(a, b, thr=SETTLE_THR):
    """两张同尺寸 RGB888 小图里变化像素的占比。"""
    n = len(a) // 3
    if n == 0 or len(b) != len(a):
        return 1.0
    changed = 0
    for i in range(0, 3 * n, 3):
        if abs(a[i] - b[i]) > thr or abs(a[i + 1] - b[i + 1]) > thr or abs(a[i + 2] - b[i + 2]) > thr:
            changed += 1
    return changed / float(n)


def annotate_clearance(calib, blobs, clear_mm=GRIP_CLEAR_MM, cluster_mm=CLUSTER_MM):
    """给每个检测框标上 d_mm（等效直径）、clear_mm（到最近别的块的空隙）、cluster、isolated。"""
    pos = []
    for b in blobs:
        b["d_mm"] = footprint_mm(calib, b)
        m = b.get("m10") or pixel_to_machine10(calib, b["cx"], b["cy"])
        pos.append((m[0] / 10.0, m[1] / 10.0))
    for i, b in enumerate(blobs):
        gap = float("inf")
        for j, o in enumerate(blobs):
            if i != j:
                d = math.hypot(pos[i][0] - pos[j][0], pos[i][1] - pos[j][1])
                gap = min(gap, d - b["d_mm"] / 2.0 - o["d_mm"] / 2.0)
        bw, bh = b["bbox"][2], b["bbox"][3]
        aspect = max(bw, bh) / float(max(1, min(bw, bh)))
        b["clear_mm"] = gap
        b["cluster"] = b["d_mm"] > cluster_mm or aspect > CLUSTER_ASPECT
        b["isolated"] = (not b["cluster"]) and gap >= clear_mm
    return blobs


def choose_pick(calib, blobs, missed=()):
    """挑下一个要抓的块：只挑孤立的（周围夹爪下得去、不是几块粘在一起），大的优先；
    夹失败过的位置附近跳过。返回 (blob 或 None, 被跳过的块数)。"""
    annotate_clearance(calib, blobs)
    ok, skipped = [], 0
    for b in blobs:
        m = b.get("m10") or pixel_to_machine10(calib, b["cx"], b["cy"])
        near_miss = any(math.hypot(m[0] - x, m[1] - y) / 10.0 < MISS_SKIP_MM for x, y in missed)
        if b["isolated"] and not near_miss:
            ok.append(b)
        else:
            skipped += 1
    ok.sort(key=lambda b: -b["area"])
    return (ok[0] if ok else None), skipped

