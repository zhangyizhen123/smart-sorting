"""Simulation line: render a frozen YOLO-seg training set with a perspective camera, a rendered tray and
physically based lighting (Blender Cycles), with labels taken from the rendered geometry.

Pipeline per scene: sim_scene.SceneSampler (seeded scene JSON) -> blender_render_scenes.py inside Blender
(linear RGB + object-index EXR) -> post-processing here (exposure from the tray floor, white balance,
lens distortion, blur, sensor noise, JPEG) -> one polygon per visible block from the index map. The index
map is checked against an independent numpy projection of the same meshes, so a camera mismatch between
Blender and the pinhole model stops the run instead of producing shifted labels.

    python vision/scripts/render_sim_scene.py generate --config vision/configs/sim/sim_render_v1.json \
        --out dataset/sim_render_v1 --blender PATH/TO/blender.exe [--device CPU|OPTIX] [--chunk 25]
    python vision/scripts/render_sim_scene.py verify --out dataset/sim_render_v1

The output directory is append-only while rendering (resumable) and frozen at the end: manifest.jsonl
(per-file SHA-256), freeze.json and data.yaml, in the same format run_experiment.py checks for leakage.
Rendered data are training data only (final_test_eligible = false).
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time

import cv2
import numpy as np
from PIL import Image
import yaml

import sim_scene

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = Path(__file__).resolve().parent
TRAY_FLOOR_INDEX = 100
LABEL_RULES = {
    "min_visible_px": 60,          # smaller slivers stay unlabelled (as a human labeller would)
    "min_main_component": 0.92,    # visible area outside the largest piece; above this the scene is rejected
    "max_hole_fraction": 0.02,     # filled polygon must not swallow an occluder
    "max_outside_silhouette": 0.03,  # index pixels outside the projected silhouette (camera agreement)
    "polygon_epsilon_px": 0.6,
    "min_roundtrip_iou": 0.97,
    # Rasterising a polygon traced through boundary pixel centres loses about half a pixel along the outline,
    # which matters for 25%-size blocks (a few hundred pixels): allow that much boundary loss on top.
    "roundtrip_boundary_px": 0.6,
}
# Functions that decide pixels and labels. Together with sim_scene.py, the config, the camera family, the
# STLs and LABEL_RULES they form the strict "recipe" of a dataset directory. How the renderer is driven
# (parallel Blender processes, denoising on CPU or GPU) is a render-backend setting: allowed to change
# while a directory is being filled, recorded per image as a numbered render revision.
RECIPE_FUNCTIONS = ["srgb_encode", "distortion_maps", "post_process", "distorted_silhouette", "instance_polygon",
                    "labels_for_scene", "depth_of_field"]
IDENTITY_VERSION = 2
# Identity files written before the recipe/backend split (v1) hashed whole files. A v1 directory may be
# continued only if its render_sim_scene.py is listed here with the recipe-function hash it contains; that
# hash was computed from the archived file and must equal the current one.
LEGACY_RECIPE_EQUIVALENT = {
    "1d27946d26a628ac87af86d6d69d91a1c46b0ccf5b222011bb2769cd4f54dc71": "2beaf75a99ecb1927adf763b045329cda0d183660038b40264ab427a8496775c",
}


def digest(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def text_digest(path: Path) -> str:
    """Hash of a source/config text file with CRLF normalised to LF (git may check either out on Windows)."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def canonical_sha(data) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def write_lf(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8", newline="\n")


# ----------------------------------------------------------------------------- post-processing


def srgb_encode(linear: np.ndarray) -> np.ndarray:
    linear = np.clip(linear, 0, None)
    return np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * np.power(linear, 1 / 2.4) - 0.055)


def distortion_maps(camera: dict, k1: float):
    """Remap tables that apply radial distortion x_d = x_u * (1 + k1 r^2) to an undistorted render."""
    h, w = camera["height"], camera["width"]
    fx, fy, cx, cy = camera["fx"], camera["fy"], camera["cx"], camera["cy"]
    v, u = np.mgrid[0:h, 0:w].astype(np.float64)
    xd, yd = (u - cx) / fx, (v - cy) / fy
    xu, yu = xd.copy(), yd.copy()
    for _ in range(8):   # invert the forward model by fixed-point iteration
        r2 = xu * xu + yu * yu
        xu, yu = xd / (1 + k1 * r2), yd / (1 + k1 * r2)
    return (xu * fx + cx).astype(np.float32), (yu * fy + cy).astype(np.float32)


def depth_of_field(rgb_linear: np.ndarray, depth_mm: np.ndarray, fx: float, dof: dict) -> np.ndarray:
    """Thin-lens defocus in linear light from the depth pass (layered gather; labels are not affected).

    Blur-circle diameter c = fx * A * |d - s| / (s * d) pixels for aperture diameter A and focus distance s.
    The image is blurred with disk kernels at a ladder of diameters and every pixel interpolates between the
    two layers bracketing its own diameter.
    """
    s, a = dof["focus_mm"], dof["aperture_mm"]
    d = np.where(np.isfinite(depth_mm) & (depth_mm > 1.0), depth_mm, 1e7).astype(np.float64)
    coc = np.clip(fx * a * np.abs(d - s) / (s * d), 0.0, dof["max_coc_px"]).astype(np.float32)
    ladder = [0.0, 1.0, 2.0, 3.0, 4.5, 6.5, 9.0, 12.0, 16.0]
    ladder = [x for x in ladder if x < dof["max_coc_px"]] + [float(dof["max_coc_px"])]
    out = np.zeros_like(rgb_linear, dtype=np.float32)
    weight = np.zeros(coc.shape, np.float32)
    for i, diameter in enumerate(ladder):
        if diameter <= 1.0:
            layer = rgb_linear.astype(np.float32)
        else:
            r = diameter / 2
            n = int(np.ceil(r))
            yy, xx = np.mgrid[-n:n + 1, -n:n + 1]
            kernel = np.clip(r + 0.5 - np.sqrt(xx * xx + yy * yy), 0, 1).astype(np.float32)
            layer = cv2.filter2D(rgb_linear.astype(np.float32), -1, kernel / kernel.sum(), borderType=cv2.BORDER_REFLECT)
        lo = ladder[i - 1] if i else -1.0
        if i + 1 < len(ladder):
            hi = ladder[i + 1]
            above = np.clip((hi - coc) / (hi - diameter), 0, 1)
        else:
            above = np.ones_like(coc)      # coc is clipped to the last rung
        w = np.where(coc <= diameter, np.clip((coc - lo) / max(diameter - lo, 1e-6), 0, 1), above).astype(np.float32)
        out += layer * w[..., None]
        weight += w
    return out / np.maximum(weight, 1e-6)[..., None]


def post_process(rgb_linear: np.ndarray, index: np.ndarray, scene: dict,
                 depth_mm: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, dict]:
    post = scene["post"]
    rng = np.random.default_rng(scene["seed"] % (2 ** 32))
    camera = scene["camera"]
    if post.get("dof"):
        if depth_mm is None:
            raise ValueError(f"{scene['key']}: depth of field requested but no depth pass was rendered")
        rgb_linear = depth_of_field(rgb_linear, depth_mm, camera["fx"], post["dof"])
    mx, my = distortion_maps(camera, post["k1"])
    rgb = cv2.remap(rgb_linear.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    index = cv2.remap(index.astype(np.float32), mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    index = np.rint(index).astype(np.int32)
    floor = index == TRAY_FLOOR_INDEX
    # The camera's white balance is not locked: neutralise the white tray floor (grey world on the tray),
    # then leave a small random residual cast.
    if floor.sum() > 500:
        floor_rgb = np.median(rgb[floor], axis=0)
        rgb = rgb * (floor_rgb.mean() / np.maximum(floor_rgb, 1e-6)).astype(np.float32)
    rgb = rgb * np.asarray(post["wb_gains"], np.float32)
    luminance = rgb @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    reference = float(np.median(luminance[floor])) if floor.sum() > 500 else float(np.percentile(luminance, 60))
    target_linear = ((post["floor_target"] / 255 + 0.055) / 1.055) ** 2.4
    rgb = rgb * (target_linear / max(reference, 1e-6))
    h, w = index.shape
    yy, xx = np.mgrid[0:h, 0:w]
    r2 = ((xx - camera["cx"]) ** 2 + (yy - camera["cy"]) ** 2) / (0.25 * (w * w + h * h))
    rgb = rgb * (1 - post["vignette"] * r2)[..., None]
    img = srgb_encode(rgb)
    mean = img.mean(axis=2, keepdims=True)
    img = mean + (img - mean) * post["saturation"]
    img = 0.5 + (img - 0.5) * post["contrast"]
    img = cv2.GaussianBlur(img.astype(np.float32), (0, 0), post["blur_sigma"])
    img = img * 255 + rng.normal(0, post["noise_sigma"], img.shape) \
        + rng.normal(0, post["chroma_noise"], (h, w, 1)) * np.array([1.0, -0.5, 1.0])
    img = np.clip(np.rint(img), 0, 255).astype(np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(img).save(buffer, format="JPEG", quality=post["jpeg_quality"], subsampling=2)
    return buffer.getvalue(), index, {"floor_reference_linear": reference}


def distorted_silhouette(camera: dict, tri: np.ndarray, k1: float) -> np.ndarray:
    mx, my = distortion_maps(camera, k1)
    sil = sim_scene.silhouette(camera, tri).astype(np.float32)
    return cv2.remap(sil, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0.5


def instance_polygon(mask: np.ndarray, rules: dict = LABEL_RULES) -> tuple[np.ndarray | None, dict]:
    """One YOLO polygon for a visible mask, or None with the reason. Raises SceneRejected on ambiguity."""
    area = int(mask.sum())
    info = {"visible_px": area}
    if area < rules["min_visible_px"]:
        return None, {**info, "dropped": "too_small"}
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    main = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    main_area = int(stats[main, cv2.CC_STAT_AREA])
    info["main_component_fraction"] = main_area / area
    if main_area / area < rules["min_main_component"]:
        raise SceneRejected(f"visible mask split into pieces ({main_area / area:.2f} in the largest)")
    component = (labels == main).astype(np.uint8)
    contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=cv2.contourArea)
    filled = np.zeros_like(component)
    cv2.drawContours(filled, [contour], -1, 1, -1)
    holes = int(filled.sum()) - main_area
    if holes / main_area > rules["max_hole_fraction"]:
        raise SceneRejected("visible mask has a hole (another object inside its outline)")
    poly = cv2.approxPolyDP(contour, rules["polygon_epsilon_px"], True).reshape(-1, 2)
    if len(poly) < 3:
        return None, {**info, "dropped": "degenerate"}
    h, w = mask.shape
    normalized = np.round(poly.astype(np.float64) / [w, h], 7)
    recon = np.zeros_like(component)
    cv2.fillPoly(recon, [np.rint(normalized * [w, h]).astype(np.int32)], 1)
    iou = float((recon & component).sum() / max(1, (recon | component).sum()))
    info["roundtrip_iou"] = iou
    perimeter = cv2.arcLength(contour, True)
    tolerance = max(1 - rules["min_roundtrip_iou"], rules["roundtrip_boundary_px"] * perimeter / main_area)
    if iou < 1 - tolerance:
        raise SceneRejected(f"polygon round trip IoU {iou:.3f} (allowed {1 - tolerance:.3f})")
    return normalized, info


class SceneRejected(ValueError):
    pass


def labels_for_scene(scene: dict, index: np.ndarray, meshes: dict) -> tuple[list[str], list[dict]]:
    lines, records = [], []
    camera, k1 = scene["camera"], scene["post"]["k1"]
    for i, obj in enumerate(scene["objects"], start=1):
        visible = index == i
        tri = sim_scene.object_triangles(obj, meshes)
        full = distorted_silhouette(camera, tri, k1)
        if visible.any():
            grown = cv2.dilate(full.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
            outside = float((visible & ~grown).sum() / visible.sum())
            if outside > LABEL_RULES["max_outside_silhouette"]:
                raise RuntimeError(f"{scene['key']} object {i}: {outside:.1%} of rendered pixels fall outside the "
                                   "projected silhouette; Blender camera and pinhole model disagree")
        polygon, info = instance_polygon(visible)
        info.update({"class_id": obj["class_id"], "name": obj["name"], "pose": obj["pose"],
                     "contact": obj["contact"], "color_name": obj["color_name"],
                     **({"size_level": obj["size_level"]} if "size_level" in obj else {}),
                     "silhouette_px": int(full.sum()),
                     "visible_fraction": float(visible.sum() / full.sum()) if full.sum() else 0.0})
        if polygon is not None:
            lines.append(f"{obj['class_id']} " + " ".join(f"{v:.7f}" for v in polygon.ravel()))
            info["labelled"] = True
        else:
            info["labelled"] = False
        records.append(info)
    return lines, records


# ----------------------------------------------------------------------------- dataset


def recipe_functions_sha256(source: str) -> str:
    """Hash of the recipe functions' exact source text, extracted with ast from a module's source."""
    source = source.replace("\r\n", "\n")
    tree = ast.parse(source)
    found = {node.name: ast.get_source_segment(source, node) for node in tree.body
             if isinstance(node, ast.FunctionDef) and node.name in RECIPE_FUNCTIONS}
    missing = set(RECIPE_FUNCTIONS) - set(found)
    if missing:
        raise ValueError(f"Recipe functions missing: {sorted(missing)}")
    text = "\n\n".join(found[name] for name in RECIPE_FUNCTIONS)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def recipe_identity(cfg: dict) -> dict:
    return {"version": IDENTITY_VERSION, "config": cfg, "config_sha256": canonical_sha(cfg),
            "sim_scene_sha256": text_digest(SCRIPTS / "sim_scene.py"),
            "recipe_functions_sha256": recipe_functions_sha256(Path(__file__).read_text(encoding="utf-8")),
            "camera_family_sha256": text_digest(ROOT / cfg["camera_family"]),
            "stl_sha256": sim_scene.mesh_digests(), "label_rules": LABEL_RULES,
            "tray_floor_index": TRAY_FLOOR_INDEX}


def backend_identity(device: str, denoise_gpu: bool, workers: int) -> dict:
    return {"blender_script_sha256": text_digest(SCRIPTS / "blender_render_scenes.py"), "device": device,
            "denoise_gpu": bool(denoise_gpu), "workers": int(workers)}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def migrate_legacy(old: dict, recipe: dict) -> dict:
    """Turn a v1 identity into v2 when every recipe part is provably unchanged; otherwise refuse."""
    code = old.get("code_sha256", {})
    recipe_json = json.loads(json.dumps(recipe))
    checks = {
        "config": old.get("config") == recipe_json["config"],
        "sim_scene.py": code.get("sim_scene.py") == recipe["sim_scene_sha256"],
        "recipe functions": LEGACY_RECIPE_EQUIVALENT.get(code.get("render_sim_scene.py"))
                            == recipe["recipe_functions_sha256"],
        "camera family": old.get("camera_family_sha256") == recipe["camera_family_sha256"],
        "stl": old.get("stl_sha256") == recipe["stl_sha256"],
        "label rules": old.get("label_rules") == recipe_json["label_rules"],
    }
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise ValueError(f"Cannot continue this directory: recipe changed ({', '.join(failed)}); use a new one")
    revision0 = {"revision": 0, "blender_script_sha256": code.get("blender_render_scenes.py"),
                 "device": "as recorded per image", "denoise_gpu": "Blender default (not set by the script)",
                 "workers": 1, "note": "rendered before the recipe/backend split", "registered_at": now()}
    return {**recipe_json, "migrated_from_v1": old, "render_revisions": [revision0]}


def open_identity(out: Path, recipe: dict, backend: dict) -> int:
    """Create, check or extend generation_identity.json; returns the render revision for new images."""
    path = out / "generation_identity.json"
    recipe_json = json.loads(json.dumps(recipe))
    if not path.exists():
        out.mkdir(parents=True, exist_ok=True)
        identity = {**recipe_json, "render_revisions": []}
    else:
        identity = json.loads(path.read_text(encoding="utf-8"))
        if identity.get("version") != IDENTITY_VERSION:
            identity = migrate_legacy(identity, recipe)
        changed = sorted(k for k in recipe_json if identity.get(k) != recipe_json[k])
        if changed:
            raise ValueError(f"Recipe changed since this directory was started ({', '.join(changed)}); "
                             "use a new output directory")
    revisions = identity["render_revisions"]
    last = revisions[-1] if revisions else None
    if last is None or {k: last.get(k) for k in backend} != backend:
        revisions.append({"revision": len(revisions), **backend, "registered_at": now()})
    write_lf(path, json.dumps(identity, ensure_ascii=False, indent=1) + "\n")
    return revisions[-1]["revision"]


def blender_command(blender: Path, scenes_path: Path, render_dir: Path, cfg: dict, device: str, threads: int,
                    denoise_gpu: bool) -> list[str]:
    command = [str(blender), "-b", "--factory-startup", "--python-exit-code", "3",
               "-P", str(SCRIPTS / "blender_render_scenes.py"), "--",
               "--scenes", str(scenes_path.resolve()), "--out", str(render_dir.resolve()),
               "--samples", str(cfg["render"]["samples"]), "--device", device, "--threads", str(threads),
               "--models", str(sim_scene.MODEL_DIR)]
    return command + (["--denoise-gpu"] if denoise_gpu else [])


def run_blender_parallel(commands: list[list[str]], log: Path) -> None:
    """Run several Blender processes at once (each on its own scene list); fail if any fails."""
    with log.open("a", encoding="utf-8") as stream:
        processes = [subprocess.Popen(c, stdout=stream, stderr=subprocess.STDOUT) for c in commands]
        codes = [p.wait() for p in processes]
    if any(codes):
        raise subprocess.CalledProcessError(next(c for c in codes if c), commands[0])


def generate(config_path: Path, out: Path, blender: Path, device: str = "CPU", threads: int = 0,
             chunk: int = 25, limit: int | None = None, workers: int = 1, denoise_gpu: bool = False) -> dict:
    out = Path(out).resolve()
    cfg = sim_scene.load_config(config_path)
    splits = cfg.get("splits", {"train": 100, "val": 10})
    if (out / "freeze.json").exists():
        raise FileExistsError("Dataset already frozen; use a new output directory")
    workers = max(1, int(workers))
    revision = open_identity(out, recipe_identity(cfg), backend_identity(device, denoise_gpu, workers))
    sampler = sim_scene.SceneSampler(cfg)
    meshes = sampler.meshes
    render_dir = out / "_render"
    record_dir = out / "_records"
    for d in (render_dir, record_dir):
        d.mkdir(exist_ok=True)
    todo = []
    for split, count in splits.items():
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        for i in range(count):
            key = f"sim_{split}_{i:06d}"
            if not (record_dir / f"{key}.json").exists():
                todo.append((split, i))
    if limit is not None:
        todo = todo[:limit]
    log = out / "render.log"
    for start in range(0, len(todo), chunk):
        batch = [sampler.sample(split, i) for split, i in todo[start:start + chunk]]
        commands, lists = [], []
        for w in range(workers):
            part = batch[w::workers]
            if not part:
                continue
            scenes_path = render_dir / f"_batch_{start:06d}_w{w}.jsonl"
            write_lf(scenes_path, "".join(json.dumps(s, ensure_ascii=False) + "\n" for s in part))
            lists.append(scenes_path)
            commands.append(blender_command(blender, scenes_path, render_dir, cfg, device, threads, denoise_gpu))
        tick = time.time()
        run_blender_parallel(commands, log)
        for scene in batch:
            finish_scene(out, scene, meshes, revision)
        for scenes_path in lists:
            scenes_path.unlink()
        done = len(list(record_dir.glob("*.json")))
        print(json.dumps({"rendered": start + len(batch), "of": len(todo), "records": done,
                          "batch_seconds": round(time.time() - tick, 1), "render_revision": revision}), flush=True)
    return {"render_revision": revision, "scheduled": len(todo)}


def finish_scene(out: Path, scene: dict, meshes: dict, revision: int = 0) -> None:
    key, split = scene["key"], scene["split"]
    render_dir = out / "_render"
    rgb = np.load(render_dir / f"{key}_rgb.npy")
    index = np.load(render_dir / f"{key}_index.npy").astype(np.int32)
    depth_path = render_dir / f"{key}_depth.npy"
    depth = np.load(depth_path).astype(np.float32) if depth_path.exists() else None
    done = json.loads((render_dir / f"{key}_done.json").read_text(encoding="utf-8"))
    record = {"key": key, "split": split, "scene_sha256": canonical_sha(scene), "render": done,
              "render_revision": revision}
    try:
        jpeg, distorted_index, stats = post_process(rgb, index, scene, depth)
        lines, instances = labels_for_scene(scene, distorted_index, meshes)
    except SceneRejected as error:
        record.update(status="rejected", reason=str(error))
    else:
        image_path = out / "images" / split / f"{key}.jpg"
        label_path = out / "labels" / split / f"{key}.txt"
        image_path.write_bytes(jpeg)
        write_lf(label_path, "\n".join(lines) + ("\n" if lines else ""))
        record.update(status="ok", image=image_path.relative_to(out).as_posix(),
                      label=label_path.relative_to(out).as_posix(), image_sha256=digest(image_path),
                      label_sha256=digest(label_path), instances=instances,
                      classes=[int(line.split()[0]) for line in lines],
                      camera_f_px=scene["camera"]["fx"], tray_variant=scene["tray"]["variant"],
                      distractors=[d["kind"] for d in scene["distractors"]],
                      **({"near_field": [n["kind"] for n in scene["near_field"]]} if "near_field" in scene else {}),
                      **stats)
    write_lf(out / "_records" / f"{key}.json", json.dumps(record, ensure_ascii=False) + "\n")
    for suffix in ("rgb.npy", "index.npy", "depth.npy", "done.json"):
        (render_dir / f"{key}_{suffix}").unlink(missing_ok=True)


def freeze(out: Path) -> dict:
    if (out / "freeze.json").exists():
        raise FileExistsError("Already frozen")
    identity = json.loads((out / "generation_identity.json").read_text(encoding="utf-8"))
    cfg = identity["config"]
    splits = cfg.get("splits", {})
    records = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((out / "_records").glob("*.json"))]
    expected = {f"sim_{s}_{i:06d}" for s, n in splits.items() for i in range(n)}
    missing = expected - {r["key"] for r in records}
    if missing:
        raise ValueError(f"{len(missing)} scenes not rendered yet, e.g. {sorted(missing)[:3]}")
    rows, rejected, counts = [], [], {s: Counter() for s in splits}
    for r in records:
        if r["status"] != "ok":
            rejected.append({"key": r["key"], "reason": r["reason"]})
            continue
        rows.append({"key": r["key"], "split": r["split"], "group_id": r["key"], "domain": "sim_render",
                     "image": r["image"], "label": r["label"], "image_sha256": r["image_sha256"],
                     "label_sha256": r["label_sha256"], "classes": r["classes"], "scene_sha256": r["scene_sha256"],
                     "camera_f_px": r["camera_f_px"], "tray_variant": r["tray_variant"],
                     "instances": r["instances"], "render_revision": r.get("render_revision", 0),
                     "final_test_eligible": False})
        counts[r["split"]].update(sim_scene.CLASSES[c] for c in r["classes"])
    manifest = out / "manifest.jsonl"
    write_lf(manifest, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    seconds = [r["render"]["seconds"] for r in records if "render" in r]
    lock = {"version": 1, "domain": "sim_render", "task": "sim_line", "manifest_sha256": digest(manifest),
            "generation_identity_sha256": digest(out / "generation_identity.json"),
            "images": len(rows), "images_per_split": {s: sum(r["split"] == s for r in rows) for s in splits},
            "empty_images": sum(not r["classes"] for r in rows), "rejected_scenes": rejected,
            "instances_per_split": {s: dict(sorted(c.items())) for s, c in counts.items()},
            "render_seconds_median": float(np.median(seconds)) if seconds else None,
            "blender": records[0]["render"].get("blender") if records else None,
            "images_per_render_revision": dict(sorted(Counter(str(r["render_revision"]) for r in rows).items())),
            "render_revisions": identity.get("render_revisions", []),
            "final_test_eligible": False,
            "scope": "Rendered training data for the simulation line; no real photo pixels are used."}
    write_lf(out / "freeze.json", json.dumps(lock, ensure_ascii=False, indent=1) + "\n")
    data = {"path": out.resolve().as_posix(), "train": "images/train", "val": "images/val",
            "names": sim_scene.CLASSES, "nc": len(sim_scene.CLASSES)}
    write_lf(out / "data.yaml", yaml.safe_dump(data, allow_unicode=True, sort_keys=False))
    verify(out)
    return lock


def verify(out: Path) -> dict:
    lock = json.loads((out / "freeze.json").read_text(encoding="utf-8"))
    manifest = out / "manifest.jsonl"
    if digest(manifest) != lock["manifest_sha256"]:
        raise ValueError("Manifest changed after freezing")
    if digest(out / "generation_identity.json") != lock["generation_identity_sha256"]:
        raise ValueError("Generation identity changed after freezing")
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != lock["images"]:
        raise ValueError("Image count changed")
    for row in rows:
        if row["final_test_eligible"] or row["domain"] != "sim_render":
            raise ValueError("Rendered rows may only be training data")
        for key in ("image", "label"):
            path = (out / row[key]).resolve()
            if not path.is_relative_to(out.resolve()) or digest(path) != row[key + "_sha256"]:
                raise ValueError(f"Changed {key}: {row[key]}")
    return lock


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    gen = commands.add_parser("generate")
    gen.add_argument("--config", type=Path, required=True)
    gen.add_argument("--out", type=Path, required=True)
    gen.add_argument("--blender", type=Path, required=True)
    gen.add_argument("--device", default="CPU", choices=["CPU", "CUDA", "OPTIX"])
    gen.add_argument("--threads", type=int, default=0)
    gen.add_argument("--chunk", type=int, default=25)
    gen.add_argument("--limit", type=int)
    gen.add_argument("--no-freeze", action="store_true")
    gen.add_argument("--workers", type=int, default=1, help="Blender processes run at the same time")
    gen.add_argument("--denoise-gpu", action="store_true", help="denoise on the GPU (render backend setting)")
    check = commands.add_parser("verify")
    check.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "generate":
        generate(args.config, args.out, args.blender, args.device, args.threads, args.chunk, args.limit,
                 args.workers, args.denoise_gpu)
        if not args.no_freeze and args.limit is None:
            print(json.dumps(freeze(args.out), ensure_ascii=False, indent=1))
    else:
        print(json.dumps(verify(args.out), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
