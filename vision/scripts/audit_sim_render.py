"""Audit a simulation dataset directory that is still being filled (before freezing).

Checks every scene record against the files on disk: ok records must have an image and a label whose
SHA-256 match the record; rejected records must have no image or label; no image or label may exist
without an ok record; the scene JSON a record was made from must still be what the sampler produces
(same scene_sha256), so resumed rendering cannot mix two recipes. Prints a JSON summary and exits 1 on
any problem. With --remove-orphans, images/labels that have no ok record (left by an interrupted run;
their scene is re-rendered on resume) are deleted and listed.

    python vision/scripts/audit_sim_render.py --out dataset/sim_render_v1 [--remove-orphans]
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import render_sim_scene as rss
import sim_scene


def audit(out: Path, remove_orphans: bool = False, check_scenes: bool = True) -> dict:
    out = Path(out).resolve()
    identity = json.loads((out / "generation_identity.json").read_text(encoding="utf-8"))
    cfg = identity["config"]
    records = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted((out / "_records").glob("*.json"))}
    problems: list[str] = []
    status = Counter(r["status"] for r in records.values())
    revisions = Counter(str(r.get("render_revision", 0)) for r in records.values())
    reasons = Counter(r.get("reason", "").split(" (")[0] for r in records.values() if r["status"] != "ok")
    expected_files = set()
    for key, r in records.items():
        if r["key"] != key:
            problems.append(f"{key}: record key mismatch")
        if r["status"] == "ok":
            for kind in ("image", "label"):
                path = out / r[kind]
                expected_files.add(path.resolve())
                if not path.exists():
                    problems.append(f"{key}: missing {kind}")
                elif rss.digest(path) != r[kind + "_sha256"]:
                    problems.append(f"{key}: {kind} hash mismatch")
        else:
            for kind, ext in (("images", ".jpg"), ("labels", ".txt")):
                if (out / kind / r["split"] / f"{key}{ext}").exists():
                    problems.append(f"{key}: rejected scene has a {kind[:-1]} file")
    orphans = []
    for kind in ("images", "labels"):
        for path in sorted((out / kind).rglob("*.*")):
            if path.resolve() not in expected_files and path.stem not in records:
                orphans.append(path.relative_to(out).as_posix())
    if orphans and remove_orphans:
        for rel in orphans:
            (out / rel).unlink()
    elif orphans:
        problems.append(f"{len(orphans)} image/label files without a record")
    leftovers = sorted(p.name for p in (out / "_render").iterdir()) if (out / "_render").exists() else []
    scene_mismatch = []
    if check_scenes:
        sampler = sim_scene.SceneSampler(cfg)
        for key, r in records.items():
            split, index = key.split("_")[1], int(key.split("_")[2])
            if rss.canonical_sha(sampler.sample(split, index)) != r["scene_sha256"]:
                scene_mismatch.append(key)
        if scene_mismatch:
            problems.append(f"{len(scene_mismatch)} records were made from a different scene than the sampler gives now")
    splits = cfg.get("splits", {})
    expected = {f"sim_{s}_{i:06d}" for s, n in splits.items() for i in range(n)}
    summary = {
        "out": out.as_posix(), "records": len(records), "status": dict(status),
        "ok_images": sum(1 for p in (out / "images").rglob("*.jpg")),
        "ok_labels": sum(1 for p in (out / "labels").rglob("*.txt")),
        "rejected_reasons": dict(reasons), "records_per_render_revision": dict(sorted(revisions.items())),
        "render_revisions": [{k: v for k, v in r.items() if k != "registered_at"} for r in identity.get("render_revisions", [])],
        "remaining_scenes": len(expected - set(records)),
        "orphans": orphans, "orphans_removed": bool(orphans and remove_orphans),
        "render_dir_leftovers": leftovers, "scene_mismatches": scene_mismatch[:10],
        "problems": problems, "passed": not problems,
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--remove-orphans", action="store_true")
    parser.add_argument("--skip-scene-check", action="store_true")
    args = parser.parse_args()
    summary = audit(args.out, args.remove_orphans, not args.skip_scene_check)
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    sys.exit(0 if summary["passed"] else 1)


if __name__ == "__main__":
    main()
