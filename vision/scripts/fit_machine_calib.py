"""Re-check a MaixCAM calib_points result on a PC.

Usage:
    python vision/scripts/fit_machine_calib.py machine_calib.json [--pixel X Y ...]

Prints per-point fit residual and leave-one-out error (mm), flags outliers,
and optionally projects extra pixels to gantry coordinates.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "maixcam" / "apps" / "calib_points"))

import calib_math as cm  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("calib_json")
    ap.add_argument("--pixel", nargs=2, type=float, action="append", default=[],
                    metavar=("X", "Y"), help="额外换算的像素点，可重复")
    ap.add_argument("--outlier-mm", type=float, default=3.0)
    args = ap.parse_args(argv)

    data = json.loads(Path(args.calib_json).read_text(encoding="utf-8"))
    pts = [p for p in data.get("points", []) if p.get("pixel")]
    if len(pts) < cm.MIN_POINTS:
        print("只有 %d 个点，至少需要 %d 个" % (len(pts), cm.MIN_POINTS))
        return 1
    px = [tuple(p["pixel"]) for p in pts]
    mm = [(p["machine_x10"] / 10.0, p["machine_y10"] / 10.0) for p in pts]
    s = cm.summarise(px, mm)
    res = cm.residuals_mm(s["matrix"], px, mm)
    loo = s["loo_mm"] or [None] * len(pts)

    print("点  像素(x,y)          天车(mm)          拟合残差  留一误差  精修")
    for p, r, e, m in zip(pts, res, loo, mm):
        flag = "  <-- 偏大" if e is not None and e > args.outlier_mm else ""
        print("%2s  (%6.1f,%6.1f)  (%7.1f,%7.1f)  %6.2f   %s   %s%s" % (
            p.get("id", "?"), p["pixel"][0], p["pixel"][1], m[0], m[1], r,
            "%6.2f" % e if e is not None else "   -  ", "是" if p.get("refined") else "否", flag))
    print("拟合 RMS %.2f mm, 最大 %.2f mm" % (s["fit_rms_mm"], s["fit_max_mm"]))
    if s["loo_rms_mm"] is not None:
        print("留一 RMS %.2f mm, 最大 %.2f mm（这是对新位置的真实误差估计）" % (s["loo_rms_mm"], s["loo_max_mm"]))
    for k in ("park", "drop"):
        if data.get(k + "_x10") is not None:
            print("%s = (%.1f, %.1f) mm" % ("停靠点" if k == "park" else "投放孔",
                                            data[k + "_x10"] / 10.0, data[k + "_y10"] / 10.0))
    print("安全高度 %s us, 抓取高度 %s us" % (data.get("lift_safe_us"), data.get("lift_pick_us")))
    for x, y in args.pixel:
        mx, my = cm.project(s["matrix"], (x, y))
        print("像素 (%.1f, %.1f) -> 天车 (%.1f, %.1f) mm，指令 GX,%d,%d" % (
            x, y, mx, my, round(mx * 10), round(my * 10)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
