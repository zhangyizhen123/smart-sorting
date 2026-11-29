"""Lens intrinsics + distortion from checkerboard photos (task C-04).

Usage:
    python vision/scripts/calibrate_lens.py PHOTO_DIR [--cols 8 --rows 6 --square-mm 20]
                                           [--out vision/configs/camera_intrinsics_maixcam2_640x480.json]

The bundled board docs/sim_calibration/checkerboard_9x7_20mm_A4.pdf has 9x7
squares of 20 mm, i.e. 8x6 inner corners.  Photos should cover the whole
image (centre, edges, corners) with the board tilted in different directions;
15-20 usable photos are plenty.

Reports overall RMS reprojection error and per-photo errors, drops photos
whose error is far above the rest (re-fit), and writes camera matrix,
distortion coefficients and image size to JSON.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np


def find_corners(paths, pattern):
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-3)
    found, size = [], None
    for p in paths:
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None:
            print("  跳过（读不出）:", p.name)
            continue
        if size is None:
            size = img.shape[::-1]
        elif img.shape[::-1] != size:
            print("  跳过（分辨率不同）:", p.name)
            continue
        ok, corners = cv2.findChessboardCorners(img, pattern, flags)
        if not ok:
            print("  未找到角点:", p.name)
            continue
        corners = cv2.cornerSubPix(img, corners, (5, 5), (-1, -1), crit)
        found.append((p, corners))
    return found, size


def coverage(found, size):
    """Fraction of a 4x3 image grid that has at least one detected corner."""
    w, h = size
    cells = set()
    for _, c in found:
        for x, y in c.reshape(-1, 2):
            cells.add((min(3, int(4 * x / w)), min(2, int(3 * y / h))))
    return len(cells) / 12.0


def calibrate(found, size, pattern, square):
    obj = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    obj[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2) * square
    objs = [obj] * len(found)
    imgs = [c for _, c in found]
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(objs, imgs, size, None, None)
    per = []
    for o, c, r, t in zip(objs, imgs, rvecs, tvecs):
        proj, _ = cv2.projectPoints(o, r, t, K, dist)
        diff = proj.reshape(-1, 2) - c.reshape(-1, 2)
        per.append(float(np.sqrt(np.mean(np.sum(diff ** 2, axis=1)))))
    return rms, K, dist, per


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("photo_dir")
    ap.add_argument("--cols", type=int, default=8, help="内角点列数")
    ap.add_argument("--rows", type=int, default=6, help="内角点行数")
    ap.add_argument("--square-mm", type=float, default=20.0)
    ap.add_argument("--out", default="vision/configs/camera_intrinsics_maixcam2_640x480.json")
    ap.add_argument("--min-photos", type=int, default=8)
    args = ap.parse_args(argv)

    paths = sorted(p for p in Path(args.photo_dir).iterdir()
                   if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    pattern = (args.cols, args.rows)
    print("照片 %d 张，棋盘内角点 %dx%d，格宽 %.1f mm" % (len(paths), args.cols, args.rows, args.square_mm))
    found, size = find_corners(paths, pattern)
    print("找到角点 %d 张，画面覆盖 %.0f%%" % (len(found), 100 * coverage(found, size) if found else 0))
    if len(found) < args.min_photos:
        print("可用照片不足 %d 张，无法可靠标定" % args.min_photos)
        return 1

    rms, K, dist, per = calibrate(found, size, pattern, args.square_mm)
    med = float(np.median(per))
    keep = [f for f, e in zip(found, per) if e <= max(3 * med, 0.5)]
    dropped = [f[0].name for f, e in zip(found, per) if e > max(3 * med, 0.5)]
    if dropped and len(keep) >= args.min_photos:
        print("剔除误差异常的照片后重算:", ", ".join(dropped))
        found = keep
        rms, K, dist, per = calibrate(found, size, pattern, args.square_mm)

    for (p, _), e in zip(found, per):
        print("  %-28s %.3f px" % (p.name, e))
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    hfov = 2 * np.degrees(np.arctan(size[0] / (2 * fx)))
    print("重投影 RMS %.3f px；fx %.1f fy %.1f cx %.1f cy %.1f；水平视场 %.1f°" % (rms, fx, fy, cx, cy, hfov))
    print("畸变 k1 k2 p1 p2 k3 =", " ".join("%.4f" % v for v in dist.ravel()[:5]))

    out = {
        "image_size": list(size),
        "camera_matrix": K.tolist(),
        "dist_coeffs": dist.ravel().tolist(),
        "rms_reprojection_px": float(rms),
        "per_image_px": {p.name: e for (p, _), e in zip(found, per)},
        "photos_used": len(found),
        "dropped": dropped,
        "coverage": coverage(found, size),
        "board": {"inner_corners": [args.cols, args.rows], "square_mm": args.square_mm},
        "hfov_deg": float(hfov),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("已保存", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
