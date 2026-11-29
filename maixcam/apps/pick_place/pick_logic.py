"""Pure logic for the pick_place app (no maix imports, unit-tested on a PC).

- load_calib: read machine_calib.json written by calib_points and list what is missing
- limits_for: soft-limit window (SL) that covers park / drop / calibration points
- detect_blobs: background-difference object detection on small RGB frames
- pick_plan: the step list for one pick -> drop cycle
"""

import json

import calib_math as cm

# 固件默认软限位（0.1 mm），见 AGENTS.md 硬件要点
DEFAULT_LIMITS = (0, 1930, -500, 900)
FREE_LIMIT = 3000           # 固件 LIM_FREE_10: SL 参数不能超出 +-300 mm
LIMIT_MARGIN = 50           # 在记录过的位置外再留 5 mm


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
    return d, missing


def pixel_to_machine10(calib, px, py):
    x, y = cm.project(calib["fit"]["matrix"], (px, py))
    return int(round(x * 10)), int(round(y * 10))


def limits_for(calib, extra=()):
    """SL window (xlo, xhi, ylo, yhi) in 0.1 mm covering every recorded position.

    Returns None when the firmware default already covers them (then LM1 is enough).
    """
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
