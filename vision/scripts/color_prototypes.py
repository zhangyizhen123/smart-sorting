"""Collect, cluster, fit and evaluate Lab colour prototypes from real photos.

Works on reviewed capture sessions (``dataset/sessions/<name>/reviews`` plus
``drafts`` / ``manual`` contours and ``dataset/raw_sessions/<name>`` images).

Subcommands::

    extract   per-instance Lab features -> CSV
    cluster   k-means on features, contact sheet per cluster for a human check
    evaluate  fit prototypes from a label CSV, leave-one-image-out confusion
              matrix, optional independent test CSV, writes a colour config

Colour labels are never guessed by this tool: ``cluster`` only proposes groups,
a person names them (``--names``) after looking at the contact sheets.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Iterable, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vision.runtime.color import COLOR_NAMES, ColorPrototypeClassifier  # noqa: E402

# Pairs the colour list (docs/视觉识别物块清单.md) marks as easy to confuse.
CONFUSABLE_PAIRS = (
    ("white", "gray"), ("gray", "black"), ("qing", "skyblue"), ("skyblue", "white"),
    ("red", "orange"), ("yellow", "orange"), ("purple", "black"), ("purple", "qing"),
)
FEATURE_FIELDS = ("L", "a", "b", "L_med", "a_med", "b_med", "L_std", "chroma", "pixels")


# ---------------------------------------------------------------- Lab maths
def rgb_to_lab_array(rgb: np.ndarray) -> np.ndarray:
    """Vectorised sRGB (0-255, ... x 3) -> CIE Lab D65, same maths as runtime."""

    value = np.asarray(rgb, dtype=np.float64) / 255.0
    linear = np.where(value > 0.04045, ((value + 0.055) / 1.055) ** 2.4, value / 12.92)
    matrix = np.array([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ])
    xyz = linear @ matrix.T / np.array([0.95047, 1.0, 1.08883])
    delta = 6 / 29
    f = np.where(xyz > delta**3, np.cbrt(xyz), xyz / (3 * delta**2) + 4 / 29)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], axis=-1)


def trimmed_median(lab: np.ndarray, low: float = 0.15, high: float = 0.10) -> np.ndarray:
    order = np.argsort(lab[:, 0], kind="stable")
    count = len(order)
    start, stop = int(count * low), count - int(count * high)
    kept = lab[order[start:stop]] if stop > start else lab
    return np.median(kept, axis=0)


# ---------------------------------------------------------------- sessions
def load_session_instances(session_dir: Path) -> list[dict]:
    """Approved, non-``not_block`` instances with their reviewed contour."""

    instances = []
    for review_path in sorted((session_dir / "reviews").glob("*.json")):
        review = json.loads(review_path.read_text(encoding="utf-8"))
        if review.get("status") != "approved":
            continue
        contours: dict[str, dict] = {}
        for source in ("drafts", "manual"):
            path = session_dir / source / review_path.name
            if path.exists():
                for item in json.loads(path.read_text(encoding="utf-8")).get("instances", []):
                    contours[item["id"]] = item.get("masks", {})
        edits = session_dir / "edits" / review_path.name
        if edits.exists():
            for item_id, masks in json.loads(edits.read_text(encoding="utf-8")).get("edits", {}).items():
                contours.setdefault(item_id, {}).update(masks)
        for item in review["instances"]:
            if item.get("class_name") in (None, "not_block") or not item.get("mask"):
                continue
            mask = contours.get(item["id"], {}).get(item["mask"])
            if not mask or not mask.get("contour"):
                continue
            instances.append({
                "id": item["id"],
                "image": review["image"],
                "shape": item["class_name"],
                "contour": mask["contour"],
            })
    return instances


def contour_mask(shape_hw: tuple[int, int], contour: Sequence[Sequence[int]], erode_px: int) -> np.ndarray:
    import cv2

    mask = np.zeros(shape_hw, dtype=np.uint8)
    cv2.fillPoly(mask, [np.asarray(contour, dtype=np.int32).reshape(-1, 1, 2)], 255)
    if erode_px > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_px + 1, 2 * erode_px + 1))
        eroded = cv2.erode(mask, kernel)
        if eroded.any():
            mask = eroded
    return mask > 0


def background_gains(image_rgb: np.ndarray, objects: np.ndarray) -> tuple[float, float, float] | None:
    """Grey-world gains from the bright, low-chroma tray around the blocks."""

    lab = rgb_to_lab_array(image_rgb)
    chroma = np.hypot(lab[..., 1], lab[..., 2])
    candidate = (~objects) & (lab[..., 0] > 60) & (chroma < 20)
    if candidate.sum() < 500:
        return None
    medians = np.median(image_rgb[candidate].astype(np.float64), axis=0)
    if medians.min() <= 0:
        return None
    return (medians[1] / medians[0], 1.0, medians[1] / medians[2])


def extract_features(session_dir: Path, image_dir: Path, erode_px: int = 3, white_balance: bool = False) -> list[dict]:
    import cv2

    rows = []
    by_image: dict[str, list[dict]] = {}
    for instance in load_session_instances(session_dir):
        by_image.setdefault(instance["image"], []).append(instance)
    for image_name, items in sorted(by_image.items()):
        bgr = cv2.imread(str(image_dir / image_name))
        if bgr is None:
            raise FileNotFoundError(image_dir / image_name)
        rgb = bgr[..., ::-1].astype(np.float64)
        masks = [contour_mask(rgb.shape[:2], item["contour"], erode_px) for item in items]
        gains = None
        if white_balance:
            union = np.zeros(rgb.shape[:2], dtype=bool)
            for item in items:
                union |= contour_mask(rgb.shape[:2], item["contour"], 0)
            gains = background_gains(rgb, union)
        image_rgb = np.clip(rgb * np.array(gains), 0, 255) if gains else rgb
        for item, mask in zip(items, masks):
            lab = rgb_to_lab_array(image_rgb[mask])
            trimmed = trimmed_median(lab)
            median = np.median(lab, axis=0)
            rows.append({
                "id": item["id"], "image": image_name, "shape": item["shape"],
                "L": round(float(trimmed[0]), 3), "a": round(float(trimmed[1]), 3), "b": round(float(trimmed[2]), 3),
                "L_med": round(float(median[0]), 3), "a_med": round(float(median[1]), 3), "b_med": round(float(median[2]), 3),
                "L_std": round(float(lab[:, 0].std()), 3),
                "chroma": round(float(np.hypot(trimmed[1], trimmed[2])), 3),
                "pixels": int(mask.sum()),
                "wb": "" if gains is None else ",".join(f"{g:.4f}" for g in gains),
            })
    return rows


# ---------------------------------------------------------------- clustering
def kmeans(points: np.ndarray, k: int, seed: int = 0, iterations: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic k-means++ (no sklearn dependency on the board side)."""

    if k < 1 or k > len(points):
        raise ValueError("k must be between 1 and the number of points")
    rng = np.random.default_rng(seed)
    centres = [points[rng.integers(len(points))]]
    for _ in range(1, k):
        distance = np.min([((points - centre) ** 2).sum(axis=1) for centre in centres], axis=0)
        total = distance.sum()
        index = int(rng.choice(len(points), p=distance / total)) if total > 0 else int(rng.integers(len(points)))
        centres.append(points[index])
    centres_arr = np.array(centres, dtype=np.float64)
    labels = np.zeros(len(points), dtype=int)
    for _ in range(iterations):
        labels = np.argmin(((points[:, None, :] - centres_arr[None]) ** 2).sum(axis=2), axis=1)
        updated = np.array([points[labels == j].mean(axis=0) if (labels == j).any() else centres_arr[j] for j in range(k)])
        if np.allclose(updated, centres_arr):
            break
        centres_arr = updated
    return labels, centres_arr


def weighted(rows: Iterable[dict], lightness_weight: float) -> np.ndarray:
    return np.array([[lightness_weight * row["L"], row["a"], row["b"]] for row in rows], dtype=np.float64)


# ---------------------------------------------------------------- fitting
def fit_prototypes(rows: Sequence[dict]) -> dict[str, tuple[float, float, float]]:
    prototypes = {}
    for name in COLOR_NAMES:
        members = np.array([[r["L"], r["a"], r["b"]] for r in rows if r["color"] == name])
        if len(members):
            prototypes[name] = tuple(round(float(v), 2) for v in np.median(members, axis=0))
    return prototypes


def build_classifier(rows: Sequence[dict], lightness_weight: float, max_distance: float, min_margin: float,
                     chroma_weight: float = 1.0) -> ColorPrototypeClassifier:
    return ColorPrototypeClassifier(
        fit_prototypes(rows), max_distance, min_margin, summary="trimmed",
        lightness_weight=lightness_weight, chroma_weight=chroma_weight, allow_partial=True,
    )


def classify_rows(classifier: ColorPrototypeClassifier, rows: Sequence[dict]) -> list[str]:
    out = []
    for row in rows:
        result = classifier.classify_lab((row["L"], row["a"], row["b"]))
        out.append("reject" if result is None else result.name)
    return out


def leave_one_image_out(rows: Sequence[dict], lightness_weight: float, max_distance: float, min_margin: float,
                        chroma_weight: float = 1.0) -> list[str]:
    predictions = ["" for _ in rows]
    for image in sorted({row["image"] for row in rows}):
        train = [r for r in rows if r["image"] != image]
        test_index = [i for i, r in enumerate(rows) if r["image"] == image]
        present = {r["color"] for r in train}
        if len(present) < 2:
            continue
        classifier = build_classifier(train, lightness_weight, max_distance, min_margin, chroma_weight)
        for index, name in zip(test_index, classify_rows(classifier, [rows[i] for i in test_index])):
            predictions[index] = name
    return predictions


def confusion(truth: Sequence[str], predicted: Sequence[str]) -> dict:
    names = [n for n in COLOR_NAMES if n in set(truth)]
    columns = names + [n for n in COLOR_NAMES if n in set(predicted) and n not in names] + ["reject"]
    matrix = {t: {p: 0 for p in columns} for t in names}
    for t, p in zip(truth, predicted):
        matrix[t][p] += 1
    correct = sum(1 for t, p in zip(truth, predicted) if t == p)
    rejected = sum(1 for p in predicted if p == "reject")
    wrong = len(truth) - correct - rejected
    return {
        "rows": names, "columns": columns, "matrix": matrix,
        "total": len(truth), "correct": correct, "rejected": rejected, "wrong": wrong,
        "accuracy": round(correct / len(truth), 4) if truth else None,
    }


def pair_report(rows: Sequence[dict], classifier: ColorPrototypeClassifier) -> list[dict]:
    """Prototype separation against within-class spread for confusable pairs."""

    report = []
    spread = {}
    for name, proto in classifier.prototypes.items():
        d = [classifier.distance((r["L"], r["a"], r["b"]), proto) for r in rows if r["color"] == name]
        spread[name] = float(np.percentile(d, 95)) if d else None
    for a, b in CONFUSABLE_PAIRS:
        if a in classifier.prototypes and b in classifier.prototypes:
            gap = classifier.distance(classifier.prototypes[a], classifier.prototypes[b])
            report.append({"pair": f"{a}/{b}", "prototype_distance": round(gap, 2),
                           "spread95": [round(spread[a], 2), round(spread[b], 2)],
                           "separable": gap > (spread[a] + spread[b])})
        else:
            report.append({"pair": f"{a}/{b}", "prototype_distance": None,
                           "missing": [n for n in (a, b) if n not in classifier.prototypes]})
    return report


def suggest_thresholds(rows: Sequence[dict], lightness_weight: float, chroma_weight: float = 1.0) -> tuple[float, float]:
    classifier = build_classifier(rows, lightness_weight, 1e9, 0.0, chroma_weight)
    within = [classifier.distance((r["L"], r["a"], r["b"]), classifier.prototypes[r["color"]]) for r in rows]
    max_distance = round(max(12.0, 1.5 * float(np.percentile(within, 99))), 1)
    return max_distance, 3.0


# ---------------------------------------------------------------- io
def read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key in FEATURE_FIELDS:
            if key in row and row[key] != "":
                row[key] = float(row[key])
    return rows


def write_rows(path: Path, rows: Sequence[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def contact_sheet(rows: Sequence[dict], groups: Sequence[int], image_dir: Path, session_dir: Path, out_path: Path, per_group: int = 12) -> None:
    import cv2

    contours = {i["id"]: i for i in load_session_instances(session_dir)}
    tiles_by_group = []
    for group in sorted(set(groups)):
        tiles = []
        for row, g in zip(rows, groups):
            if g != group or len(tiles) >= per_group:
                continue
            image = cv2.imread(str(image_dir / row["image"]))
            x, y, w, h = cv2.boundingRect(np.asarray(contours[row["id"]]["contour"], dtype=np.int32))
            crop = image[y:y + h, x:x + w]
            tiles.append(cv2.resize(crop, (72, 72)))
        while len(tiles) < per_group:
            tiles.append(np.full((72, 72, 3), 255, np.uint8))
        label = np.full((72, 72, 3), 255, np.uint8)
        cv2.putText(label, str(group), (18, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 2)
        tiles_by_group.append(np.hstack([label] + tiles))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), np.vstack(tiles_by_group))


# ---------------------------------------------------------------- cli
def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("extract")
    p.add_argument("--session", type=Path, required=True)
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--erode", type=int, default=3)
    p.add_argument("--white-balance", action="store_true", help="grey-world gains from the tray around the blocks")

    p = sub.add_parser("cluster")
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--k", type=int, required=True)
    p.add_argument("--lightness-weight", type=float, default=0.5)
    p.add_argument("--out", type=Path, required=True, help="CSV with a cluster column")
    p.add_argument("--sheet", type=Path)
    p.add_argument("--session", type=Path)
    p.add_argument("--images", type=Path)
    p.add_argument("--names", help="after checking the sheet: 0=green,1=qing,... adds a colour column")

    p = sub.add_parser("evaluate")
    p.add_argument("--labels", type=Path, required=True, help="features CSV with a colour column")
    p.add_argument("--test", type=Path, help="independent labelled CSV (another session)")
    p.add_argument("--lightness-weight", type=float, default=0.5)
    p.add_argument("--chroma-weight", type=float, default=1.0)
    p.add_argument("--search", action="store_true",
                   help="grid-search lightness/chroma weights by leave-one-image-out errors before fitting")
    p.add_argument("--max-distance", type=float)
    p.add_argument("--min-margin", type=float)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--config", type=Path, help="write a runtime colour config fitted on all labels")

    args = parser.parse_args(argv)

    if args.command == "extract":
        rows = extract_features(args.session, args.images, args.erode, args.white_balance)
        write_rows(args.out, rows)
        print(f"{len(rows)} instances -> {args.out}")
        return 0

    if args.command == "cluster":
        rows = read_rows(args.features)
        groups, centres = kmeans(weighted(rows, args.lightness_weight), args.k)
        names = dict(item.split("=") for item in args.names.split(",")) if args.names else {}
        for row, g in zip(rows, groups):
            row["cluster"] = int(g)
            if names:
                row["color"] = names[str(int(g))]
        write_rows(args.out, rows)
        for j, centre in enumerate(centres):
            size = int((groups == j).sum())
            print(f"cluster {j}: n={size} L={centre[0] / args.lightness_weight:.1f} a={centre[1]:.1f} b={centre[2]:.1f}")
        if args.sheet:
            contact_sheet(rows, list(groups), args.images, args.session, args.sheet)
        return 0

    rows = [r for r in read_rows(args.labels) if r.get("color") in COLOR_NAMES]
    search = []
    if args.search:
        for lw in (0.3, 0.5, 1.0):
            for cw in (0.0, 0.15, 0.3, 0.5, 1.0):
                md, mm = suggest_thresholds(rows, lw, cw)
                result = confusion([r["color"] for r in rows], leave_one_image_out(rows, lw, md, mm, cw))
                search.append({"lightness_weight": lw, "chroma_weight": cw, "wrong": result["wrong"],
                               "rejected": result["rejected"], "correct": result["correct"]})
        # Fewest wrong first, then fewest rejected; ties keep the plainer metric (higher weights).
        best = min(search, key=lambda r: (r["wrong"], r["rejected"], -r["chroma_weight"], -r["lightness_weight"]))
        args.lightness_weight, args.chroma_weight = best["lightness_weight"], best["chroma_weight"]
    suggested = suggest_thresholds(rows, args.lightness_weight, args.chroma_weight)
    max_distance = args.max_distance or suggested[0]
    min_margin = args.min_margin if args.min_margin is not None else suggested[1]
    loio = leave_one_image_out(rows, args.lightness_weight, max_distance, min_margin, args.chroma_weight)
    classifier = build_classifier(rows, args.lightness_weight, max_distance, min_margin, args.chroma_weight)
    report = {
        "labels": str(args.labels), "instances": len(rows), "images": len({r["image"] for r in rows}),
        "lightness_weight": args.lightness_weight, "chroma_weight": args.chroma_weight,
        "weight_search": search, "max_distance": max_distance, "min_margin": min_margin,
        "prototypes": classifier.prototypes, "missing_colours": list(classifier.missing),
        "leave_one_image_out": confusion([r["color"] for r in rows], loio),
        "pairs": pair_report(rows, classifier),
        "errors": [{"id": r["id"], "truth": r["color"], "predicted": p} for r, p in zip(rows, loio) if p != r["color"]],
    }
    if args.test:
        test_rows = [r for r in read_rows(args.test) if r.get("color") in COLOR_NAMES]
        predicted = classify_rows(classifier, test_rows)
        report["independent_test"] = {"labels": str(args.test), **confusion([r["color"] for r in test_rows], predicted)}
        report["independent_errors"] = [{"id": r["id"], "truth": r["color"], "predicted": p}
                                        for r, p in zip(test_rows, predicted) if p != r["color"]]
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    if args.config:
        config = {
            "source": f"fitted by vision/scripts/color_prototypes.py from {args.labels}",
            "partial": bool(classifier.missing), "missing": list(classifier.missing),
            "summary": "trimmed", "lightness_weight": args.lightness_weight, "chroma_weight": args.chroma_weight,
            "max_distance": max_distance, "min_margin": min_margin,
            "lab_prototypes": classifier.prototypes,
        }
        args.config.parent.mkdir(parents=True, exist_ok=True)
        args.config.write_text(json.dumps(config, ensure_ascii=False, indent=1), encoding="utf-8")
    loio_summary = report["leave_one_image_out"]
    print(f"leave-one-image-out: {loio_summary['correct']}/{loio_summary['total']} correct, "
          f"{loio_summary['rejected']} rejected, {loio_summary['wrong']} wrong")
    if args.test:
        t = report["independent_test"]
        print(f"independent test: {t['correct']}/{t['total']} correct, {t['rejected']} rejected, {t['wrong']} wrong")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
