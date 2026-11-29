#!/usr/bin/env python3
"""分析 maixcam/tools/repeat_test.py 拍的照片：夹爪在参考点 R 的偏移（像素和 mm）。

  python vision/scripts/analyze_repeat.py PHOTO_DIR [--far-mm DIST]

做法：bg.jpg（夹爪不在画面）与 gx_slow_before.jpg 做差，找出夹爪区域作模板；
在每组的 before/after 里做模板匹配，after 相对 before 的位移就是这一组累积的偏移。
像素/mm 用 far.jpg 换算：R->A 的指令距离已知（从 log.txt 读），夹爪在安全高度，
与托盘平面的换算不同，所以不用标定矩阵。
"""

import argparse
import ast
import math
import re
import sys
from pathlib import Path

import cv2
import numpy as np


def load(p):
    img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise SystemExit("cannot read %s" % p)
    return img


def gripper_box(bg, ref, thr=40):
    diff = cv2.absdiff(cv2.GaussianBlur(bg, (5, 5), 0), cv2.GaussianBlur(ref, (5, 5), 0))
    mask = (diff > thr).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n <= 1:
        raise SystemExit("gripper not found (bg vs ref identical?)")
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h = stats[i, :4]
    return int(x), int(y), int(w), int(h)


def locate(img, tmpl, box, search=60):
    x, y, w, h = box
    x0, y0 = max(0, x - search), max(0, y - search)
    x1, y1 = min(img.shape[1], x + w + search), min(img.shape[0], y + h + search)
    res = cv2.matchTemplate(img[y0:y1, x0:x1], tmpl, cv2.TM_CCOEFF_NORMED)
    _, score, _, loc = cv2.minMaxLoc(res)
    # 亚像素：抛物线拟合峰值
    lx, ly = loc
    dx = dy = 0.0
    if 0 < lx < res.shape[1] - 1:
        a, b, c = res[ly, lx - 1], res[ly, lx], res[ly, lx + 1]
        dx = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0.0
    if 0 < ly < res.shape[0] - 1:
        a, b, c = res[ly - 1, lx], res[ly, lx], res[ly + 1, lx]
        dy = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0.0
    return x0 + lx + dx, y0 + ly + dy, score


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("photo_dir")
    args = ap.parse_args(argv)
    d = Path(args.photo_dir)
    log = (d / "log.txt").read_text(encoding="utf-8")
    m = re.search(r"^R \((\-?\d+), (\-?\d+)\) A \((\-?\d+), (\-?\d+)\)", log, re.M)
    if not m:
        raise SystemExit("R/A not found in log.txt")
    R = (int(m.group(1)), int(m.group(2)))
    A = (int(m.group(3)), int(m.group(4)))
    dist_mm = math.hypot(A[0] - R[0], A[1] - R[1]) / 10.0

    bg = load(d / "bg.jpg")
    ref = load(d / "gx_slow_before.jpg")
    box = gripper_box(bg, ref)
    x, y, w, h = box
    tmpl = ref[y:y + h, x:x + w]
    print("gripper box (px):", box)

    far = load(d / "far.jpg")
    fx, fy, fs = locate(far, tmpl, box, search=max(far.shape))
    far_px = math.hypot(fx - x, fy - y)
    px_per_mm = far_px / dist_mm if dist_mm else float("nan")
    print("R->A commanded %.1f mm = %.1f px  ->  %.2f px/mm at gripper height (match %.2f)"
          % (dist_mm, far_px, px_per_mm, fs))

    ok = True
    for name in ("gx_slow", "gx_fast", "jg"):
        pb, pa = d / (name + "_before.jpg"), d / (name + "_after.jpg")
        if not (pb.exists() and pa.exists()):
            print("%-8s missing photos" % name)
            continue
        bx, by, bs = locate(load(pb), tmpl, box)
        ax, ay, as_ = locate(load(pa), tmpl, box)
        sx, sy = ax - bx, ay - by
        mm = math.hypot(sx, sy) / px_per_mm
        print("%-8s shift %+6.2f %+6.2f px = %5.2f mm   (match %.2f / %.2f)"
              % (name, sx, sy, mm, bs, as_))
        ok = ok and min(bs, as_) > 0.6
    if not ok:
        print("WARNING: weak template match, check photos")
    pos = re.findall(r"^snap (\S+) pos (\(.*\))$", log, re.M)
    for name, p in pos:
        print("  firmware POS at %-15s %s" % (name, ast.literal_eval(p)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
