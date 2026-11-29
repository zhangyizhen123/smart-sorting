"""Estimate the fixed camera from tray edges in the empty-tray photos of pilot_s01 (simulation line).

The user could not give the camera pose and lens field of view, so this fits a pinhole camera to tray
landmarks read from the four averaged empty-tray photos (pilot_s01_0031-0034). Brightness profiles were
read by hand (2026-11-08); the tray geometry is the repository STL 托盘（改）.STL (tray_v1).

Focal length and camera height trade off almost perfectly on these photos (RMS 2.4-3.0 px from f=220 to
800 px), so the output is a *family*: for each focal length, the best pose. The renderer samples focal
lengths inside a configured range and takes the matching pose, so every rendered tray lines up with the
real photos. A checkerboard calibration should replace this estimate when available.

Usage: python vision/scripts/sim_camera_fit.py --out vision/configs/sim/camera_family_pilot_s01.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from sim_scene import _rotation_stl

# Tray STL frame (Y up, mm). Pixels are in the 640x480 photos.
POINTS = [
    ((41.5, 5, 298.5), (143, 65), 1.0),    # far-left floor corner of the fence
    ((41.5, 5, 101.5), (479, 65), 1.0),    # far-right floor corner
    ((41.5, 20, 298.5), (120, 41), 0.7),   # far-left fence top inner corner
    ((10.5, 5, 299.0), (132, 34), 0.4),    # base of the far-left corner bolt
    ((10.5, 5, 41.0), (583, 32), 0.4),     # base of the far-right corner bolt
]
LINES = [  # two STL points spanning a straight edge -> pixels observed on it
    (((41.5, 5, 298.5), (278.5, 5, 298.5)), [(132, 100), (116, 150), (100, 200), (84, 250), (68, 300), (52, 350), (38, 400)]),
    (((41.5, 5, 101.5), (278.5, 5, 101.5)), [(491, 100), (509, 150), (525, 200), (542, 250), (558, 300), (575, 350), (590, 400)]),
    (((41.5, 20, 101.5), (41.5, 20, 298.5)), [(150, 41), (250, 41), (320, 41), (400, 41)]),
    (((41.5, 5, 101.5), (41.5, 5, 298.5)), [(150, 65), (250, 65), (320, 65), (400, 65), (470, 65)]),
    (((0, 5, 21), (0, 5, 319)), [(150, 27), (250, 27), (320, 27), (400, 27)]),
]
SOURCE = {"images": ["pilot_s01__pilot_s01_0031", "pilot_s01__pilot_s01_0032", "pilot_s01__pilot_s01_0033",
                     "pilot_s01__pilot_s01_0034"],
          "suite": "dataset/suites/pilot_s01_v2", "tray_stl": "托盘（改）.STL",
          "note": "Landmarks only (tray edges and bolts); no pixels of these photos are used for rendering or training."}


def project_stl(center, yaw, pitch, roll, f, pts):
    R = _rotation_stl(yaw, pitch, roll)
    pc = (np.asarray(pts, float) - center) @ R.T
    return np.column_stack((f * pc[:, 0] / pc[:, 2] + 320, f * pc[:, 1] / pc[:, 2] + 240)), pc[:, 2]


def polyline_distance(uv, o):
    if len(uv) < 2:
        return 1e3
    a, b = uv[:-1], uv[1:]
    ab = b - a
    t = np.clip(((o - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-9), 0, 1)
    return float(np.min(np.linalg.norm(a + t[:, None] * ab - o, axis=1)))


def residuals(q, f):
    center, (yaw, pitch, roll) = np.asarray(q[:3]), q[3:6]
    res = []
    for world, pix, w in POINTS:
        uv, _ = project_stl(center, yaw, pitch, roll, f, [world])
        res += list(w * (uv[0] - pix))
    for (a, b), obs in LINES:
        ts = np.linspace(-0.5, 1.5, 81)
        seg = np.asarray(a)[None] + ts[:, None] * (np.asarray(b) - np.asarray(a))[None]
        uv, z = project_stl(center, yaw, pitch, roll, f, seg)
        uv = uv[z > 1]
        res += [polyline_distance(uv, np.asarray(o, float)) for o in obs]
    return np.asarray(res)


def fit(f: float) -> dict:
    best = None
    lower = [0, 20, 100, -0.35, math.radians(20), -0.35]
    upper = [700, 600, 300, 0.35, math.radians(85), 0.35]
    for pitch0 in (35, 50, 65, 78):
        for y0 in (120, 200, 300):
            x0 = [min(650, 150 + f * 0.45), y0, 200, 0.0, math.radians(pitch0), 0.0]
            sol = least_squares(residuals, x0, args=(f,), bounds=(lower, upper), loss="soft_l1", f_scale=3.0)
            rms = math.sqrt(float(np.mean(residuals(sol.x, f) ** 2)))
            if best is None or rms < best[0]:
                best = (rms, sol.x)
    rms, q = best
    err = residuals(q, f)
    return {"f_px": f, "rms_px": round(rms, 3), "max_px": round(float(np.abs(err).max()), 2),
            "center_stl_mm": [round(float(v), 2) for v in q[:3]],
            "lens_height_above_floor_mm": round(float(q[1]) - 5.0, 1),
            "yaw_deg": round(math.degrees(q[3]), 3), "pitch_deg": round(math.degrees(q[4]), 3),
            "roll_deg": round(math.degrees(q[5]), 3),
            "hfov_deg": round(2 * math.degrees(math.atan(320 / f)), 1),
            "vfov_deg": round(2 * math.degrees(math.atan(240 / f)), 1)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--f-min", type=float, default=300)
    parser.add_argument("--f-max", type=float, default=760)
    parser.add_argument("--f-step", type=float, default=40)
    args = parser.parse_args()
    family = [fit(float(f)) for f in np.arange(args.f_min, args.f_max + 1e-6, args.f_step)]
    for row in family:
        print(json.dumps(row, ensure_ascii=False), flush=True)
    payload = {"version": 1, "status": "estimate_from_photos", "source": SOURCE,
               "frame": "tray STL frame, Y up, mm; camera looks towards -X; image right = -Z",
               "points": POINTS, "lines": LINES, "family": family}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
