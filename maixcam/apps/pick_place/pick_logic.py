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


def fit_matrix(calib, size_mm=None):
    """按物块尺寸选择透视矩阵：20 mm 小块有独立标定时优先用 fit_auto_20/fit_20，否则回落到 40 mm 主矩阵。
    这里找块用的是背景差分/分割轮廓重心，和放块标定「自动找块」同一种量法，所以同口径优先用 fit_auto。"""
    if size_mm is not None and str(size_mm) == "20":
        f20 = calib.get("fit_20") or {}
        fa20 = calib.get("fit_auto_20") or {}
        if fa20.get("matrix") and f20.get("method") == "block20":
            return fa20["matrix"]
        if f20.get("matrix"):
            return f20["matrix"]
    fa = calib.get("fit_auto") or {}
    if fa.get("matrix") and (calib.get("fit") or {}).get("method") == "block40":
        return fa["matrix"]
    return calib["fit"]["matrix"]


def pixel_to_machine10(calib, px, py, size_mm=None):
    x, y = cm.project(fit_matrix(calib, size_mm=size_mm), (px, py))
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
def detect_blobs(bg, cur, w, h, scale=1, thr=45, min_area=12, max_area=None, ignore=None, split=False,
                 mask_out=None):
    """Find objects that differ from the empty-tray background.

    ``bg`` / ``cur`` are RGB888 bytes of the same small frame (w x h).  A pixel is
    foreground when any channel differs by more than ``thr``.  4-connected regions
    with ``min_area`` <= area <= ``max_area`` (in small-frame pixels) are returned,
    largest first, as dicts with centroid / bbox in full-resolution pixels
    (small coords * ``scale``), area, second moments ``cov`` (full-res px^2) and the
    mean RGB of ``cur`` over the region.
    ``ignore`` is an optional (x, y, w, h) rectangle in small-frame pixels to skip.
    ``split``: 挨在一起的块（连成一片的区域）用腐蚀找「核」再按最近核分开，
    分出来的每块带 ``group``（同一片区域的编号）。分不开的保持一块。
    ``mask_out``：传一个 dict 进来，会放进前景图 ``mask``（非 0 = 和背景不同）供推开时查空地。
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
    if mask_out is not None:
        mask_out.update(mask=mask, w=w, h=h, scale=scale)
    blobs = []
    group = 0
    for start in range(n):
        if mask[start] != 1:
            continue
        mask[start] = 2
        stack = [start]
        pix = []
        while stack:
            i = stack.pop()
            pix.append(i)
            x, y = i % w, i // w
            for k in ((i - 1) if x > 0 else -1, (i + 1) if x < w - 1 else -1,
                      (i - w) if y > 0 else -1, (i + w) if y < h - 1 else -1):
                if k >= 0 and mask[k] == 1:
                    mask[k] = 2
                    stack.append(k)
        if not (min_area <= len(pix) <= max_area):
            continue
        parts = split_region(pix, w, h, min_area) if split else [pix]
        for part in parts:
            b = _blob_from(part, w, scale, cur)
            if len(parts) > 1:
                b["group"] = group
            blobs.append(b)
        group += 1
    blobs.sort(key=lambda b: -b["area"])
    return blobs


def _blob_from(pix, w, scale, cur):
    cnt = len(pix)
    sx = sy = sxx = syy = sxy = 0
    sr = sg = sb = 0
    x0 = y0 = 1 << 30
    x1 = y1 = -1
    for i in pix:
        x, y = i % w, i // w
        sx += x
        sy += y
        sxx += x * x
        syy += y * y
        sxy += x * y
        j = 3 * i
        sr += cur[j]
        sg += cur[j + 1]
        sb += cur[j + 2]
        x0, x1, y0, y1 = min(x0, x), max(x1, x), min(y0, y), max(y1, y)
    mx, my = sx / cnt, sy / cnt
    s2 = scale * scale
    # 每个像素是 1x1 的小方格，方差加 1/12
    cov = ((sxx / cnt - mx * mx + 1 / 12.0) * s2, (syy / cnt - my * my + 1 / 12.0) * s2,
           (sxy / cnt - mx * my) * s2)
    return {
        "cx": (mx + 0.5) * scale, "cy": (my + 0.5) * scale,
        "area": cnt * s2,
        "bbox": (x0 * scale, y0 * scale, (x1 - x0 + 1) * scale, (y1 - y0 + 1) * scale),
        "rgb": (sr // cnt, sg // cnt, sb // cnt),
        "cov": cov,
    }


SPLIT_MAX_ERODE = 6        # 最多腐蚀几圈（小图像素）；两个相切的圆 1 圈就断开
SPLIT_MIN_CORE = 2         # 核至少几个像素
SPLIT_MIN_FRAC = 0.12      # 分出来的每块至少占整片的这么多（防止把影子、毛边当成一块）


def _components(cells, w, h):
    seen = set()
    out = []
    for s0 in cells:
        if s0 in seen:
            continue
        seen.add(s0)
        stack, comp = [s0], []
        while stack:
            i = stack.pop()
            comp.append(i)
            x = i % w
            for k in ((i - 1) if x > 0 else -1, (i + 1) if x < w - 1 else -1, i - w, i + w):
                if k in cells and k not in seen:
                    seen.add(k)
                    stack.append(k)
        out.append(comp)
    return out


def split_region(pix, w, h, min_area=1):
    """把一片前景（像素下标列表）分成几块：一圈圈腐蚀，直到断成 >= 2 个核，
    再从各个核同时往外长回原来的区域（离哪个核近就归哪块）。分不开返回 [pix]。

    相切的球、圆柱、错开摆的方块中间有「细腰」，几圈就断开；两个方块整面贴在一起没有细腰，
    分不开，交给推开策略。
    """
    region = set(pix)
    cur = region
    for _ in range(SPLIT_MAX_ERODE):
        nxt = set()
        for i in cur:
            x = i % w
            if x > 0 and x < w - 1 and (i - 1) in cur and (i + 1) in cur and (i - w) in cur and (i + w) in cur:
                nxt.add(i)
        cur = nxt
        if not cur:
            break
        cores = [c for c in _components(cur, w, h) if len(c) >= SPLIT_MIN_CORE]
        if len(cores) < 2:
            continue
        label = {}
        frontier = []
        for ci, c in enumerate(cores):
            for i in c:
                label[i] = ci
                frontier.append(i)
        while frontier:
            nf = []
            for i in frontier:
                x = i % w
                for k in ((i - 1) if x > 0 else -1, (i + 1) if x < w - 1 else -1, i - w, i + w):
                    if k in region and k not in label:
                        label[k] = label[i]
                        nf.append(k)
            frontier = nf
        parts = [[] for _ in cores]
        for i in pix:
            parts[label.get(i, 0)].append(i)
        need = max(min_area, SPLIT_MIN_FRAC * len(pix))
        if all(len(p) >= need for p in parts):
            return parts
        return [pix]
    return [pix]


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


# ---------------------------------------------------------------- YOLO11-seg model adapter
MODEL_CONF_TH = 0.25
MODEL_IOU_TH = 0.7
SHAPE_SHORT = {
    "cylinder": "cyl", "cube": "cube", "cuboid": "cuboid",
    "tri_prism": "tri", "pent_prism": "pent", "hex_prism": "hex",
    "cone": "cone", "tetrahedron": "cone", "sphere": "sph",
}


def box_iou(a, b):
    ix = max(0.0, min(a["x"] + a["w"], b["x"] + b["w"]) - max(a["x"], b["x"]))
    iy = max(0.0, min(a["y"] + a["h"], b["y"] + b["h"]) - max(a["y"], b["y"]))
    inter = ix * iy
    union = a["w"] * a["h"] + b["w"] * b["h"] - inter
    return inter / union if union > 0 else 0.0


def agnostic_nms(dets, iou_th=MODEL_IOU_TH):
    """Cross-class NMS (MaixPy built-in NMS only deduplicates within the same class)."""
    keep = []
    for d in sorted(dets, key=lambda x: -x["score"]):
        if all(box_iou(d, k) <= iou_th for k in keep):
            keep.append(d)
    return keep


def trimmed_mask_rgb(pix, w, h, rgb_bytes):
    """Interior trimmed-median RGB (drops 1-px border, darkest 15%, brightest 10%)."""
    pset = set(pix)
    inner = [i for i in pix if (i % w) > 0 and (i % w) < w - 1
             and (i - 1) in pset and (i + 1) in pset and (i - w) in pset and (i + w) in pset]
    use = inner if len(inner) >= 6 else pix
    cols = []
    for i in use:
        j = 3 * i
        r, g, b = rgb_bytes[j], rgb_bytes[j + 1], rgb_bytes[j + 2]
        cols.append((r + g + b, r, g, b))
    cols.sort()
    n = len(cols)
    if n >= 10:
        lo = int(n * 0.15)
        hi = max(lo + 1, int(n * 0.90))
        cols = cols[lo:hi]
    m = len(cols)
    rs = sorted(c[1] for c in cols)
    gs = sorted(c[2] for c in cols)
    bs = sorted(c[3] for c in cols)
    return (rs[m // 2], gs[m // 2], bs[m // 2])


def blobs_from_detections(dets, labels, small_rgb, sw, sh, scale=4, conf_th=MODEL_CONF_TH,
                          iou_th=MODEL_IOU_TH, mask_out=None, shape_alias=None):
    """Convert YOLO11-seg detections into pick_place blob dicts + occupancy mask."""
    n = sw * sh
    if len(small_rgb) < n * 3:
        raise ValueError("frame bytes too short for %dx%d RGB" % (sw, sh))
    cand = [d for d in dets if d.get("score", 0.0) >= conf_th and d.get("w", 0) > 0 and d.get("h", 0) > 0]
    kept = agnostic_nms(cand, iou_th)
    fg = bytearray(n) if mask_out is not None else None
    blobs = []
    for d in kept:
        x, y, bw, bh = float(d["x"]), float(d["y"]), float(d["w"]), float(d["h"])
        sx0 = max(0, int(x // scale))
        sx1 = min(sw - 1, int((x + bw - 1e-6) // scale))
        sy0 = max(0, int(y // scale))
        sy1 = min(sh - 1, int((y + bh - 1e-6) // scale))
        mask = d.get("mask")
        mw, mh = int(d.get("mask_w") or 0), int(d.get("mask_h") or 0)
        pix = []
        if mask and mw > 0 and mh > 0:
            for sy in range(sy0, sy1 + 1):
                my = min(mh - 1, max(0, int(((sy + 0.5) * scale - y) * mh / bh)))
                row_off = my * mw
                for sx in range(sx0, sx1 + 1):
                    mx = min(mw - 1, max(0, int(((sx + 0.5) * scale - x) * mw / bw)))
                    if mask[row_off + mx] > 127:
                        pix.append(sy * sw + sx)
        if not pix:
            for sy in range(sy0, sy1 + 1):
                for sx in range(sx0, sx1 + 1):
                    pix.append(sy * sw + sx)
        if not pix:
            continue
        if fg is not None:
            for i in pix:
                fg[i] = 1
        b = _blob_from(pix, sw, scale, small_rgb)
        b["rgb"] = trimmed_mask_rgb(pix, sw, sh, small_rgb)
        b["bbox"] = (int(round(x)), int(round(y)), int(round(bw)), int(round(bh)))
        cid = int(d["class_id"])
        raw = labels[cid] if 0 <= cid < len(labels) else str(cid)
        b["raw_shape"] = raw
        b["shape_name"] = (shape_alias or {}).get(raw, raw)
        b["score"] = float(d["score"])
        b["from_model"] = True
        blobs.append(b)
    if mask_out is not None:
        mask_out.update(mask=fg, w=sw, h=sh, scale=scale)
    blobs.sort(key=lambda b: -b["area"])
    return blobs


# ---------------------------------------------------------------- lift & grip by block size (40 / 20 mm)
SIZE_CLASSES_MM = (20, 40)           # 校赛仅 20 mm（小）与 40 mm（大）两档
DEFAULT_SIZE_SPLIT_MM = 35.0         # 斜视下等效直径分界（mm）；可在 calib_web 调整
GRIP_FRACTION = 0.4                  # 指尖下到物块高度的 40%（球、圆锥都在下半部夹）
GRIP_MIN_MM = 3.0                    # 指尖离托盘至少 3 mm，不刮托盘
GRIP_MAX_MM = 16.0


def size_split_mm(calib):
    return float((calib or {}).get("size_split_mm") or DEFAULT_SIZE_SPLIT_MM)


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


def size_class_mm(d_mm, split_mm=DEFAULT_SIZE_SPLIT_MM):
    """二档尺寸分类：只区分 40 mm（大块）与 20 mm（小块）。"""
    return 40 if float(d_mm) >= float(split_mm) else 20


def blob_size_mm(calib, blob):
    if blob is None or not ((calib or {}).get("fit") or {}).get("matrix"):
        return None, None
    d = float(blob["d_mm"]) if "d_mm" in blob else footprint_mm(calib, blob)
    return size_class_mm(d, size_split_mm(calib)), d


def grip_height_mm(size_mm):
    return max(GRIP_MIN_MM, min(GRIP_MAX_MM, GRIP_FRACTION * size_mm))


def pick_grip_us(calib, blob=None, default_open=1900, default_close=1300):
    """按 40/20 mm 档位返回 (张开脉宽, 闭合脉宽, info)。未单独设 20 mm 时沿用 40 mm（或全局）设置。"""
    calib = calib or {}
    sz, d = blob_size_mm(calib, blob)
    use_sz = 40 if sz is None else sz
    by = calib.get("grip_by_size") or {}
    open40 = int((by.get("40") or {}).get("open") or calib.get("grip_open_us") or default_open)
    close40 = int((by.get("40") or {}).get("close") or calib.get("grip_close_us") or default_close)
    entry = by.get(str(use_sz)) or {}
    g_open = int(entry.get("open") or open40)
    g_close = int(entry.get("close") or close40)
    return g_open, g_close, {"size_mm": sz, "used_size": use_sz,
                           "footprint_mm": None if d is None else round(d, 1)}


def pick_lift_us(calib, blob=None):
    """抓取时升降下到的脉宽，返回 (us, info)。

    优先用 calib_web 里按 40/20 mm 保存的抓取高度；其次按 LIFT CAL 拟合高度反查；否则用固定 PICK 高度。
    """
    lift = calib.get("lift") or {}
    fixed = calib["lift_pick_us"]
    sz, d = blob_size_mm(calib, blob)
    if sz is not None:
        custom_pick = ((calib.get("grip_by_size") or {}).get(str(sz)) or {}).get("pick")
        if custom_pick is not None:
            return int(custom_pick), {"mode": "size_preset", "size_mm": sz, "footprint_mm": round(d, 1)}
    if blob is None or not lift.get("ok") or not (calib.get("fit") or {}).get("matrix"):
        info = {"mode": "fixed"}
        if sz is not None:
            info.update({"size_mm": sz, "footprint_mm": round(d, 1)})
        return fixed, info
    target = grip_height_mm(sz)
    best = lm.us_for_height(lift, target, int(lift["us_safe_min"]), int(lift["us_safe_max"]))
    if best is None:
        return fixed, {"mode": "fixed", "size_mm": sz, "why": "no pulse reaches %.1f mm" % target}
    return int(best[0]), {"mode": "size", "footprint_mm": round(d, 1), "size_mm": sz,
                          "target_mm": round(target, 1), "tip_mm": round(best[1], 1)}


# ---------------------------------------------------------------- motion plan
def pick_plan(calib, target10, grip_open, grip_close, slot=None, pick_us=None):
    """Steps for one cycle: (kind, args...).

    kinds: lift us | grip us | move x10 y10 | turn slot | wait ms
    Always travels at the safe lift height; lowers only above the target.
    """
    safe = calib["lift_safe_us"]
    pick = calib["lift_pick_us"] if pick_us is None else pick_us
    steps = [("lift", safe), ("grip", grip_open), ("wait", 250),
             ("move", target10[0], target10[1]),
             ("lift", pick), ("wait", 100), ("grip", grip_close), ("wait", 200),
             ("lift", safe)]
    if slot is not None:
        steps.append(("turn", int(slot)))
    else:
        steps.append(("wait", 300))
    steps += [("move", calib["drop_x10"], calib["drop_y10"]), ("grip", grip_open),
              ("wait", 250), ("move", calib["park_x10"], calib["park_y10"])]
    return steps


# ---------------------------------------------------------------- 画面静止 / 选块（2026-12-06）
SETTLE_THR = 45            # 两帧任一通道差超过它算「变了」（与背景差分同一阈值）
SETTLE_FRAC = 0.002        # 变化像素占比低于它算静止（小图 160x120 约 38 个像素）
# 夹爪几何（docs/夹爪平行连杆改造说明.md：两指连线平行于天车 X 轴；开口、指厚待卡尺实测）
FINGER_AXIS = "x"          # machine_calib.json 里 finger_axis 可改成 "y"
FINGER_OPEN_MM = 55.0      # GRIP_OPEN(1900 us) 时两指内侧间距
FINGER_T_MM = 6.0          # 指厚（开合方向）
FINGER_W_MM = 16.0         # 指宽（垂直开合方向）
FINGER_MARGIN_MM = 3.0
CLUSTER_MM = 75.0          # 等效直径超过它多半是几块挨在一起被当成一块（单个 40 mm 块含侧面、影子约 55~67）
CLUSTER_RATIO = 1.7        # 长轴/短轴超过它也当成几块并排（长方体侧放也会这样，推一次不散就当一块）
MISS_SKIP_MM = 15.0        # 这一轮 AUTO 里夹失败过的位置附近不再硬夹
# 推开（12-06：比赛时不能用手分开，挨在一起的块用合拢的夹爪在低处推开一小段）
PUSHER_R_MM = 10.0         # 合拢夹爪当推头，按半径 10 mm 的圆算
PUSH_MM = 30.0             # 把物块推开的距离（推头碰到物块后再走这么远）
PUSH_STEP_MM = 6.0         # 分几小段走，慢一点，球、圆柱不容易被弹飞
PUSH_TIP_MM = 4.0          # 推的时候指尖离托盘高度
PUSH_GAP_MM = 3.0          # 推头落下的位置离最近物块至少空这么多
TRAY_MARGIN_MM = 5.0       # 推完物块中心不出标定点围成的范围外这么多；推头落点也一样
PUSH_MAX = 6               # 一轮 AUTO 最多推几次
PUSH_REPEAT_MM = 15.0      # 同一处最多推 2 次
RIGID_TOL = 0.2            # 推过之后面积、长宽比变化都在 20% 内 -> 是一整块（如侧放的长方体）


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


def _jac(calib, cx, cy, size_mm=None):
    """像素 -> 托盘平面 mm 的局部线性化：返回 (中心 mm, 2x2 矩阵 mm/px)。"""
    m = fit_matrix(calib, size_mm=size_mm)
    p0 = cm.project(m, (cx, cy))
    px = cm.project(m, (cx + 10.0, cy))
    py = cm.project(m, (cx, cy + 10.0))
    return p0, ((px[0] - p0[0]) / 10.0, (py[0] - p0[0]) / 10.0,
                (px[1] - p0[1]) / 10.0, (py[1] - p0[1]) / 10.0)


def shape_mm(calib, b):
    """托盘平面上的形状：中心、长轴方向（单位向量）、长/短轴标准差（mm）。"""
    p0, (a, bb, c, d) = _jac(calib, b["cx"], b["cy"], size_mm=b.get("size_mm"))
    sxx, syy, sxy = b.get("cov") or (b["area"] / 12.0, b["area"] / 12.0, 0.0)
    # C' = J C J^T
    m00 = a * a * sxx + 2 * a * bb * sxy + bb * bb * syy
    m11 = c * c * sxx + 2 * c * d * sxy + d * d * syy
    m01 = a * c * sxx + (a * d + bb * c) * sxy + bb * d * syy
    tr, det = m00 + m11, m00 * m11 - m01 * m01
    disc = math.sqrt(max(0.0, tr * tr / 4 - det))
    l1, l2 = tr / 2 + disc, max(1e-6, tr / 2 - disc)
    ang = 0.5 * math.atan2(2 * m01, m00 - m11)
    return {"c": (p0[0], p0[1]), "u": (math.cos(ang), math.sin(ang)),
            "s1": math.sqrt(max(l1, 1e-6)), "s2": math.sqrt(l2), "cov": (m00, m11, m01)}


def finger_axis(calib):
    return (0.0, 1.0) if str(calib.get("finger_axis", FINGER_AXIS)).lower() == "y" else (1.0, 0.0)


def _circle_hits_fingers(c, r_in, axis, q, rq):
    """夹爪两指下落并合拢扫过的两个矩形，是否碰到圆心 q、半径 rq 的物块。"""
    dx, dy = q[0] - c[0], q[1] - c[1]
    u = abs(dx * axis[0] + dy * axis[1])
    v = abs(-dx * axis[1] + dy * axis[0])
    lo = r_in
    hi = FINGER_OPEN_MM / 2 + FINGER_T_MM + FINGER_MARGIN_MM
    hw = FINGER_W_MM / 2 + FINGER_MARGIN_MM
    du = max(lo - u, 0.0, u - hi)
    dv = max(v - hw, 0.0)
    return math.hypot(du, dv) < rq


def annotate_clearance(calib, blobs, rigid=()):
    """给每个检测框标上 d_mm（等效直径）、shape、cluster（几块连成一片没分开）、
    blocked（夹爪两指方向上有别的块）、isolated（可以直接抓）。

    ``rigid``：推过一次仍是同一形状的位置（mm），那里的长条当成一整块。
    """
    axis = finger_axis(calib)
    split = size_split_mm(calib)
    for b in blobs:
        b["d_mm"] = footprint_mm(calib, b)
        b["size_mm"] = size_class_mm(b["d_mm"], split)
        b["shape"] = shape_mm(calib, b)
        b["mm"] = b["shape"]["c"]
    for b in blobs:
        sh = b["shape"]
        ratio = sh["s1"] / sh["s2"]
        is_rigid = any(math.hypot(sh["c"][0] - x, sh["c"][1] - y) < 30.0 for x, y in rigid)
        b["cluster"] = False if b.get("from_model") else (
            b["d_mm"] > CLUSTER_MM or (ratio > CLUSTER_RATIO and not is_rigid)
        )
        # 沿两指方向的宽度（均匀长方形宽 = sqrt(12) * 标准差）
        cxx, cyy, cxy = sh["cov"]
        var_a = axis[0] * axis[0] * cxx + 2 * axis[0] * axis[1] * cxy + axis[1] * axis[1] * cyy
        b["width_mm"] = math.sqrt(12.0 * max(var_a, 0.0))
        r_in = min(b["d_mm"] / 2.0, FINGER_OPEN_MM / 2.0 - 5.0)
        b["blocked_by"] = [j for j, o in enumerate(blobs)
                           if o is not b and _circle_hits_fingers(sh["c"], r_in, axis, o["mm"], o["d_mm"] / 2.0)]
        gap = float("inf")
        for o in blobs:
            if o is not b:
                gap = min(gap, math.hypot(sh["c"][0] - o["mm"][0], sh["c"][1] - o["mm"][1])
                          - b["d_mm"] / 2.0 - o["d_mm"] / 2.0)
        b["clear_mm"] = gap
        b["isolated"] = not b["cluster"] and not b["blocked_by"]
    return blobs


LIMIT_CLAMP_MM = 8.0       # 目标超出天车限位不到这么多：贴着限位抓（两指能吃下）；再多就跳过
MIN_PICK_MM = 9.0          # 小于它当背景噪点/影子（最小 25% 档为 10 mm）
EDGE_NOISE_PX = 4          # 贴着画面最外圈的细小反光/边缘杂点
EDGE_NOISE_MM = 16.0
SINGLE_LEN_MAX_MM = 80.0   # 单个 40 mm 高物块斜视拉长约 55~70 mm；超过多为两块以上连片
CLUSTER_END_INSET_MM = 20.0  # 真连成一片时从外侧一端往里缩半个方块去抓，避免骑在中间缝上


def is_noise_blob(b, cam_w=640, cam_h=480):
    d = b.get("d_mm", 0.0)
    if d < MIN_PICK_MM:
        return True
    bbox = b.get("bbox")
    if bbox is not None and cam_w and cam_h:
        bx, by, bw, bh = bbox
        if (bx <= EDGE_NOISE_PX or bx + bw >= cam_w - EDGE_NOISE_PX
                or by <= EDGE_NOISE_PX or by + bh >= cam_h - EDGE_NOISE_PX) and d < EDGE_NOISE_MM:
            return True
    return False


def clamp_to_limits(lim, x10, y10):
    """在限位内返回 (x10, y10)；超出不到 LIMIT_CLAMP_MM 就贴到限位上；再远返回 None。"""
    xlo, xhi, ylo, yhi = lim or DEFAULT_LIMITS
    cx, cy = min(max(x10, xlo), xhi), min(max(y10, ylo), yhi)
    if math.hypot(cx - x10, cy - y10) > LIMIT_CLAMP_MM * 10:
        return None
    return cx, cy


def choose_pick(calib, blobs, missed=(), rigid=(), lim=None, accept=None):
    """挑下一个要抓的块：非连片、可达且满足分盒条件；严格按离投放孔由近到远优先
    （2026-12-17 修：不再因两指方向有邻块就跳过近处块去抓远处孤立块；距离相同时孤立块优先）。
    没记录投放孔时孤立块与大块优先。夹失败过的位置附近跳过。返回 (blob 或 None, 被跳过的块数)。"""
    annotate_clearance(calib, blobs, rigid)
    cam_w, cam_h = (calib.get("camera") or (640, 480))[:2]
    ok, skipped = [], 0
    for b in blobs:
        if is_noise_blob(b, cam_w, cam_h):
            b["reachable"] = False
            skipped += 1
            continue
        m = b.get("m10") or pixel_to_machine10(calib, b["cx"], b["cy"], size_mm=b.get("size_mm"))
        near_miss = any(math.hypot(m[0] - x, m[1] - y) / 10.0 < MISS_SKIP_MM for x, y in missed)
        reach = clamp_to_limits(lim, m[0], m[1]) if lim is not None else m
        b["reachable"] = reach is not None
        if (not b["cluster"]) and not near_miss and reach is not None and (accept is None or accept(b)):
            ok.append(b)
        else:
            skipped += 1
    if calib.get("drop_x10") is not None and calib.get("drop_y10") is not None:
        dx, dy = calib["drop_x10"] / 10.0, calib["drop_y10"] / 10.0
        ok.sort(key=lambda b: (
            math.hypot(b["mm"][0] - dx, b["mm"][1] - dy),
            0 if b["isolated"] else 1,
            len(b.get("blocked_by") or ()),
            -b["area"],
        ))
    else:
        ok.sort(key=lambda b: (0 if b["isolated"] else 1, -b["area"]))
    return (ok[0] if ok else None), skipped


def choose_fallback_pick(calib, blobs, missed=(), rigid=(), lim=None, accept=None):
    """没有完全孤立可抓的块时分级兜底：
    0) 斜视被拉长但仍属于单块的物体（比如圆柱、长方体）；
    1) 挨在一起但已拆开、阻挡最少/周围最空的块；
    2) 真连成一片的大块：从外侧一端往里缩 20 mm 去抓，抓空可换另一端。
    过滤背景小噪点与贴边杂影。返回 (blob, px, py, reason) 或 (None, None, None, None)。"""
    annotate_clearance(calib, blobs, rigid)
    cam_w, cam_h = (calib.get("camera") or (640, 480))[:2]
    drop_mm = None
    if calib.get("drop_x10") is not None and calib.get("drop_y10") is not None:
        drop_mm = (calib["drop_x10"] / 10.0, calib["drop_y10"] / 10.0)
    invs = {}

    def inv_for(b):
        sz = 20 if str(b.get("size_mm")) == "20" else 40
        if sz not in invs:
            invs[sz] = cm._inv(tuple(fit_matrix(calib, size_mm=sz)))
        return invs[sz]

    def accept_xy(xy):
        m10 = (int(round(xy[0] * 10)), int(round(xy[1] * 10)))
        reach = clamp_to_limits(lim, m10[0], m10[1]) if lim is not None else m10
        if reach is None:
            return None
        if any(math.hypot(reach[0] - mx, reach[1] - my) / 10.0 < MISS_SKIP_MM for mx, my in missed):
            return None
        return reach

    def dist_drop(xy):
        return math.hypot(xy[0] - drop_mm[0], xy[1] - drop_mm[1]) if drop_mm is not None else 0.0

    cands = []
    for b in blobs:
        if is_noise_blob(b, cam_w, cam_h) or (accept is not None and not accept(b)):
            continue
        sh = b["shape"]
        c = sh["c"]
        long_mm = math.sqrt(12.0) * sh["s1"]
        if b["cluster"] and not b["blocked_by"] and b["d_mm"] <= CLUSTER_MM and long_mm <= SINGLE_LEN_MAX_MM:
            if accept_xy(c) is not None:
                cands.append(((0, dist_drop(c), -b["area"]), (b, b["cx"], b["cy"], "elongated")))
            continue
        if not b["cluster"]:
            if accept_xy(c) is not None:
                cands.append(((1, len(b["blocked_by"]), -b["clear_mm"], dist_drop(c)),
                              (b, b["cx"], b["cy"], "crowded")))
            continue
        half_len = math.sqrt(3.0) * sh["s1"]
        u = sh["u"]
        is_multi = b["d_mm"] > CLUSTER_MM or long_mm > SINGLE_LEN_MAX_MM
        added_end = False
        if is_multi and half_len > CLUSTER_END_INSET_MM + 5.0:
            off = half_len - CLUSTER_END_INSET_MM
            for sgn in (1.0, -1.0):
                end_xy = (c[0] + sgn * u[0] * off, c[1] + sgn * u[1] * off)
                if accept_xy(end_xy) is not None:
                    epx, epy = cm.project(inv_for(b), end_xy)
                    cands.append(((2, len(b["blocked_by"]), dist_drop(end_xy), -b["area"]),
                                  (b, epx, epy, "cluster_end")))
                    added_end = True
        if not added_end:
            if accept_xy(c) is not None:
                cands.append(((3, len(b["blocked_by"]), dist_drop(c), -b["area"]),
                              (b, b["cx"], b["cy"], "cluster_center")))

    if not cands:
        return (None, None, None, None)
    # Keep existing reachability/noise/class checks; among fallback candidates,
    # calibrated distance to the drop opening is the first priority.
    if drop_mm is not None:
        def rank(item):
            b, px, py, _ = item[1]
            xy10 = pixel_to_machine10(calib, px, py, size_mm=b.get("size_mm"))
            return (dist_drop((xy10[0] / 10.0, xy10[1] / 10.0)), item[0])
        return min(cands, key=rank)[1]
    return min(cands, key=lambda item: item[0])[1]


def tray_box(calib):
    """标定时物块中心到过的范围（mm），推的时候不出这个框；没有标定点返回 None。"""
    pts = [(p["machine_x10"] / 10.0, p["machine_y10"] / 10.0) for p in calib.get("points") or []
           if p.get("machine_x10") is not None]
    if len(pts) < 3:
        return None
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return (min(xs), max(xs), min(ys), max(ys))


def _in_box(box, p, margin):
    return box[0] - margin <= p[0] <= box[1] + margin and box[2] - margin <= p[1] <= box[3] + margin


class Occupancy:
    """托盘平面上某处有没有东西：查背景差分的前景图（比用圆近似各块准，碎块、长条都对）。"""

    def __init__(self, calib, mask_info):
        self.inv = cm._inv(tuple(fit_matrix(calib)))
        self.mask = mask_info["mask"]
        self.w, self.h, self.scale = mask_info["w"], mask_info["h"], mask_info["scale"]

    def hit(self, x, y):
        px, py = cm.project(self.inv, (x, y))
        i, j = int(px / self.scale), int(py / self.scale)
        if not (0 <= i < self.w and 0 <= j < self.h):
            return False
        return self.mask[j * self.w + i] != 0

    def free(self, c, r, step=2.0):
        k = int(r / step)
        for a in range(-k, k + 1):
            for b in range(-k, k + 1):
                if (a * a + b * b) * step * step <= r * r and self.hit(c[0] + a * step, c[1] + b * step):
                    return False
        return True

    def edge(self, p, d, limit=90.0):
        """从 p 沿方向 d 走，到第一次离开前景的距离（mm）。"""
        t = 0.0
        while t < limit and self.hit(p[0] + d[0] * t, p[1] + d[1] * t):
            t += 1.0
        return t


def _seg_dist(q, a, b):
    """点 q 到线段 ab 的距离。"""
    dx, dy = b[0] - a[0], b[1] - a[1]
    L2 = dx * dx + dy * dy
    t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((q[0] - a[0]) * dx + (q[1] - a[1]) * dy) / L2))
    return math.hypot(q[0] - a[0] - t * dx, q[1] - a[1] - t * dy)


PUSH_DIRS = 8              # 每处试 8 个方向（每 45 度）


def plan_push(calib, blobs, occ, pushed=(), lim=None):
    """没有能直接抓的块时，挑一处推开。返回 dict(start, end, contact, n, target, score) 或 None（mm）。

    对每个抓不了的块（连成一片的取两端和中间三处，其余取中心）试 8 个方向：
    推头落点 = 从接触点逆着推的方向走出前景、再让开推头半径和空隙，前景图上这一圈必须是空的；
    推头碰到物块后再走 PUSH_MM。落点和终点都在天车限位内、推完不出托盘范围（标定点围成的框），
    推过去不顶到别的块上；挑推完周围空地最多的。同一处最多推 2 次。都不行返回 None（跳过）。
    """
    box = tray_box(calib)
    if box is None or occ is None:
        return None
    if blobs and "shape" not in blobs[0]:
        annotate_clearance(calib, blobs)
    axis = finger_axis(calib)
    best = None
    for ti, t in enumerate(blobs):
        if t["isolated"]:
            continue
        sh = t["shape"]
        c = sh["c"]
        contacts = [c]
        if t["cluster"]:
            u = sh["u"]
            step = max(0.0, math.sqrt(3.0) * sh["s1"] - 15.0)
            contacts += [(c[0] + k * u[0] * step, c[1] + k * u[1] * step) for k in (1, -1)]
        for p in contacts:
            if sum(1 for q in pushed if math.hypot(p[0] - q[0], p[1] - q[1]) < PUSH_REPEAT_MM) >= 2:
                continue
            for di in range(PUSH_DIRS):
                ang = 2 * math.pi * di / PUSH_DIRS
                n = (math.cos(ang), math.sin(ang))
                r_e = occ.edge(p, (-n[0], -n[1]))
                back = r_e + PUSHER_R_MM + PUSH_GAP_MM
                s = (p[0] - n[0] * back, p[1] - n[1] * back)
                e = (p[0] + n[0] * (PUSH_MM - r_e - PUSHER_R_MM), p[1] + n[1] * (PUSH_MM - r_e - PUSHER_R_MM))
                moved = (p[0] + n[0] * PUSH_MM, p[1] + n[1] * PUSH_MM)
                if not _in_box(box, s, TRAY_MARGIN_MM) or not _in_box(box, moved, TRAY_MARGIN_MM):
                    continue
                if lim is not None and not (in_limits(lim, int(s[0] * 10), int(s[1] * 10))
                                            and in_limits(lim, int(e[0] * 10), int(e[1] * 10))):
                    continue
                if not occ.free(s, PUSHER_R_MM + PUSH_GAP_MM):
                    continue
                # 推头从落点到接触点之间不能先碰到别的块（否则是把别的块往目标上推）
                if any(_seg_dist(o["mm"], s, p) < o["d_mm"] / 2.0 * 0.8 + PUSHER_R_MM * 0.5
                       for oi, o in enumerate(blobs) if oi != ti):
                    continue
                # 推完那一块周围空出多少（离别的块、离托盘边），越大越好
                free = min(moved[0] - box[0], box[1] - moved[0], moved[1] - box[2], box[3] - moved[1]) + TRAY_MARGIN_MM
                for oi, o in enumerate(blobs):
                    if oi != ti:
                        free = min(free, math.hypot(moved[0] - o["mm"][0], moved[1] - o["mm"][1]) - o["d_mm"] / 2.0)
                if free < PUSH_GAP_MM:
                    continue                    # 推过去会顶到别的块上，没用
                score = free
                if not t["cluster"] and p is c:
                    # 推完这块两指方向上就没有别的块了（它和邻块都能直接抓）-> 优先
                    r_t = t["d_mm"] / 2.0
                    r_in = min(r_t, FINGER_OPEN_MM / 2.0 - 5.0)
                    if not any(_circle_hits_fingers(moved, r_in, axis, o["mm"], o["d_mm"] / 2.0)
                               or _circle_hits_fingers(o["mm"], min(o["d_mm"] / 2.0, FINGER_OPEN_MM / 2.0 - 5.0),
                                                       axis, moved, r_t)
                               for oi, o in enumerate(blobs) if oi != ti):
                        score += 100.0
                if best is None or score > best["score"]:
                    best = {"start": s, "end": e, "contact": p, "n": n, "target": ti, "score": score}
    return best


def push_lift_us(calib):
    lift = calib.get("lift") or {}
    if lift.get("ok"):
        best = lm.us_for_height(lift, PUSH_TIP_MM, int(lift["us_safe_min"]), int(lift["us_safe_max"]))
        if best is not None:
            return int(best[0])
    return calib["lift_pick_us"]


def push_plan(calib, push, grip_close, grip_open):
    """推开的动作：安全高度合拢夹爪 -> 到推头落点 -> 降到低处 -> 分小段推过去 -> 抬起 -> 回停靠点。"""
    safe = calib["lift_safe_us"]
    s, e = push["start"], push["end"]
    dist = math.hypot(e[0] - s[0], e[1] - s[1])
    k = max(1, int(math.ceil(dist / PUSH_STEP_MM)))
    steps = [("lift", safe), ("grip", grip_close),
             ("move", int(round(s[0] * 10)), int(round(s[1] * 10))),
             ("lift", push_lift_us(calib)), ("wait", 150)]
    for i in range(1, k + 1):
        f = i / float(k)
        steps.append(("move", int(round((s[0] + (e[0] - s[0]) * f) * 10)),
                      int(round((s[1] + (e[1] - s[1]) * f) * 10))))
    steps += [("lift", safe), ("grip", grip_open), ("move", calib["park_x10"], calib["park_y10"])]
    return steps


def same_object(before, after):
    """推之前那片和推之后找到的块形状几乎一样 -> 是一整块（不是几块挨着）。"""
    r0 = before["shape"]["s1"] / before["shape"]["s2"]
    r1 = after["shape"]["s1"] / after["shape"]["s2"]
    return (abs(after["area"] - before["area"]) <= RIGID_TOL * before["area"]
            and abs(r1 - r0) <= RIGID_TOL * r0)
