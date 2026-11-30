"""Build a training suite that mixes frozen suites by sampling and repetition, without copying images (D-08).

Typical use: a few thousand rendered images plus a small set of reviewed real photos repeated several times,
so the real photos carry weight while the rendered ones keep classes the real set is thin on.

    python vision/scripts/build_mixed_suite.py --out dataset/suites/simv2_mix_v1 --seed 42 \
        --source dataset/sim_render_v2:train:1500:1 --source dataset/suites/draft_boot_v2:train:all:5 \
        --val dataset/suites/draft_boot_v2:train

Each --source is DIR:SPLIT:COUNT:REPEAT (COUNT is a number or "all"). Images are listed in train.txt (repeats
appear several times) and val.txt; Ultralytics finds each label next to its image (images/ -> labels/).
manifest.jsonl holds every distinct training image once with its SHA-256 and group, which is what
run_experiment.py uses to refuse leakage into evaluation suites; sources.json records the recipe.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[2]
NAMES = ["cylinder", "cube", "cuboid", "tri_prism", "pent_prism", "hex_prism", "cone", "tetrahedron", "sphere"]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def suite_rows(root: Path, directory: str, split: str) -> list[dict]:
    base = root / directory
    manifest = base / "manifest.jsonl"
    rows = []
    if manifest.exists():
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if row.get("split", split) == split:
                    rows.append(row)
    if not rows:
        rows = [{"image": p.relative_to(base).as_posix()} for p in sorted((base / "images" / split).glob("*.jpg"))]
    if not rows:
        raise ValueError(f"No {split} images in {directory}")
    for row in rows:
        image = base / row["image"]
        label = base / row.get("label", row["image"].replace("images/", "labels/", 1).rsplit(".", 1)[0] + ".txt")
        if not image.exists() or not label.exists():
            raise FileNotFoundError(f"Missing image or label for {image}")
        row["_image"], row["_label"] = image, label
    return rows


def parse_source(text: str) -> tuple[str, str, str, int]:
    parts = text.split(":")
    if len(parts) != 4:
        raise ValueError(f"--source needs DIR:SPLIT:COUNT:REPEAT, got {text}")
    directory, split, count, repeat = parts
    if count != "all" and int(count) < 1 or int(repeat) < 1:
        raise ValueError(f"bad count or repeat in {text}")
    return directory, split, count, int(repeat)


def build(root: Path, out: str, sources: list[str], val: str, seed: int) -> dict:
    out_dir = root / out
    if out_dir.exists():
        raise FileExistsError(f"{out} exists; a suite is never rebuilt in place")
    rng = random.Random(seed)
    train_lines, manifest, recipe = [], {}, []
    for text in sources:
        directory, split, count, repeat = parse_source(text)
        rows = suite_rows(root, directory, split)
        picked = rows if count == "all" else rng.sample(rows, min(int(count), len(rows)))
        picked = sorted(picked, key=lambda r: r["image"])
        for row in picked:
            digest = row.get("image_sha256") or sha256(row["_image"])
            if sha256(row["_image"]) != digest:
                raise ValueError(f"Image hash differs from its manifest: {row['_image']}")
            manifest[digest] = {"image": row["_image"].relative_to(root).as_posix(), "image_sha256": digest,
                                "group_id": row.get("group_id") or directory, "source": directory}
            train_lines += [row["_image"].resolve().as_posix()] * repeat
        recipe.append({"source": directory, "split": split, "available": len(rows), "picked": len(picked),
                       "repeat": repeat})
    val_dir, val_split = val.split(":")
    val_lines = [r["_image"].resolve().as_posix() for r in suite_rows(root, val_dir, val_split)]
    out_dir.mkdir(parents=True)
    (out_dir / "train.txt").write_text("\n".join(train_lines) + "\n", encoding="utf-8", newline="\n")
    (out_dir / "val.txt").write_text("\n".join(val_lines) + "\n", encoding="utf-8", newline="\n")
    rows = sorted(manifest.values(), key=lambda r: r["image"])
    (out_dir / "manifest.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                            encoding="utf-8", newline="\n")
    (out_dir / "data.yaml").write_text(
        f"path: {out_dir.resolve().as_posix()}\ntrain: train.txt\nval: val.txt\nnc: 9\nnames: [{', '.join(NAMES)}]\n",
        encoding="utf-8", newline="\n")
    summary = {"seed": seed, "sources": recipe, "val": val, "train_entries": len(train_lines),
               "distinct_train_images": len(rows), "val_images": len(val_lines)}
    (out_dir / "sources.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n",
                                          encoding="utf-8", newline="\n")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--source", action="append", required=True)
    p.add_argument("--val", required=True, help="DIR:SPLIT used for Ultralytics' per-epoch validation")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    print(json.dumps(build(ROOT, args.out, args.source, args.val, args.seed), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
