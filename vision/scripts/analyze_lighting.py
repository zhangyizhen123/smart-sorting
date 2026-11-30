"""Compare light_test photos from plan_capture to pick the final lighting (D-39).

    python vision/scripts/analyze_lighting.py dataset/raw_sessions/light_test [--out runs/lighting]

Per photo: brightness (median luma), clipped highlights (glare: any channel >= 250), deep shadow (luma < 35),
and evenness of the tray background over a 4x3 grid (each cell's 60th-percentile luma, so blocks barely count):
min/max ratio and the far-half / near-half ratio (far = top of the frame). Writes lighting.json and a contact
sheet with the numbers drawn on each photo. Lower glare and shadow, evenness near 1, and median luma around
110-160 at the locked exposure are better.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def measure(path: Path) -> dict:
    bgr = cv2.imread(str(path))
    y = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = y.shape
    cells = np.array([[np.percentile(y[r * h // 3:(r + 1) * h // 3, c * w // 4:(c + 1) * w // 4], 60)
                       for c in range(4)] for r in range(3)])
    b, g, r = (bgr[..., i].astype(np.float32) for i in range(3))
    bright = y > np.percentile(y, 60)
    return {"file": path.name, "median_luma": round(float(np.median(y)), 1),
            "glare_pct": round(100 * float((bgr.max(axis=2) >= 250).mean()), 3),
            "shadow_pct": round(100 * float((y < 35).mean()), 3),
            "evenness_min_max": round(float(cells.min() / max(cells.max(), 1)), 3),
            "far_near_ratio": round(float(cells[0].mean() / max(cells[2].mean(), 1)), 3),
            "background_rgb": [round(float(c[bright].mean()), 1) for c in (r, g, b)],
            "grid_luma": cells.round(0).tolist()}


def sheet(paths: list[Path], rows: list[dict], out: Path) -> None:
    tiles = []
    for p, m in zip(paths, rows):
        im = cv2.resize(cv2.imread(str(p)), (480, 360))
        text = [p.stem, f"luma {m['median_luma']}  glare {m['glare_pct']}%  shadow {m['shadow_pct']}%",
                f"even {m['evenness_min_max']}  far/near {m['far_near_ratio']}"]
        cv2.rectangle(im, (0, 0), (480, 70), (0, 0, 0), -1)
        for k, t in enumerate(text):
            cv2.putText(im, t, (6, 20 + 22 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
        tiles.append(im)
    while len(tiles) % 3:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)])
    cv2.imwrite(str(out), grid)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path, default=Path("runs/lighting"))
    args = p.parse_args()
    paths = sorted(args.folder.glob("light_*.jpg"))
    if not paths:
        raise SystemExit(f"No light_*.jpg in {args.folder}")
    rows = [measure(x) for x in paths]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "lighting.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    sheet(paths, rows, args.out / "lighting_sheet.jpg")
    for m in rows:
        print(json.dumps({k: v for k, v in m.items() if k != "grid_luma"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
