"""Scene sampler for the simulation line: perspective camera, tray, resting blocks, lights (no Blender).

Every scene is a plain JSON-serializable dict derived only from (config, seed, index), so the same
inputs always give the same scene. The renderer (blender_render_scenes.py, run inside Blender) turns a
scene into pixels and an object-index map; this module also provides the numpy projection used to
cross-check that Blender's camera matches the pinhole model the labels rely on.

World frame: Z up, millimetres. It is the tray STL frame (Y up) rotated by M = [[1,0,0],[0,0,-1],[0,1,0]],
i.e. world = (X_stl, -Z_stl, Y_stl). The camera sits on the +X side of the tray and looks towards -X.

Camera model (OpenCV convention): p_cam = R @ (P_world - C); u = fx * x/z + cx; v = fy * y/z + cy, with
camera x right, y down, z forward. R rows are the camera axes expressed in world coordinates.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
import random

import numpy as np
from scipy.spatial import ConvexHull

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "models" / "blocks_40mm"
CLASSES = ["cylinder", "cube", "cuboid", "tri_prism", "pent_prism", "hex_prism", "cone", "tetrahedron", "sphere"]
STL_TO_WORLD = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
SCENE_VERSION = 1

# Tray tray_v1 = 托盘（改）.STL measured in the STL frame and converted to world (mm).
TRAY_V1 = {
    "plate": [0.0, 340.0, -340.0, 0.0],          # x0, x1, y0, y1; plate top at z = plate_thickness
    "plate_thickness": 5.0,
    "corner_notch": 21.0,
    "fence_inner": [41.5, 278.5, -298.5, -101.5],  # x0, x1, y0, y1 (floor of the play area)
    "fence_thickness": 3.0,
    "fence_height": 15.0,                         # above the plate top
    "hole_center": [170.0, -60.0],
    "hole_inner_radius": 28.4,
    "hole_ring_outer_radius": 31.5,
    "slot": [309.5, 319.5, -289.5, -50.5],
    "bolt_holes": [[10.5, -41.0], [10.5, -299.0], [41.0, -10.5], [41.0, -329.5],
                   [299.0, -10.5], [299.0, -329.5], [329.5, -41.0], [329.5, -299.0]],
}

DEFAULTS = {
    "image_width": 640,
    "image_height": 480,
    # Camera family fitted on the averaged empty-tray photos (vision/scripts/sim_camera_fit.py): every row
    # reproduces the tray edges within ~3 px; the photos alone cannot separate focal length from height.
    "camera_family": "vision/configs/sim/camera_family_pilot_s01.json",
    "focal_range_px": [440.0, 600.0],          # photos + mount 3MF: lens 15-20 cm up, axis about 50 deg down (pitch 49-58)
    "camera_jitter": {"position_mm": 4.0, "angle_deg": 1.0, "principal_point_px": 6.0},
    "tray_variants": {"tray_v1": 0.6, "tray_short": 0.4},
    "tray_short_cut_mm": [40.0, 120.0],          # removed from the near (camera, +x) side of the fence/plate
    "instances": [1, 8],
    "empty_fraction": 0.05,
    "side_pose_probability": 0.35,               # cylinder/prisms/cone lying on a side, cuboid not on its largest face
    "contact_probability": 0.35,                 # a new block is pushed against an existing one
    "same_color_probability": 0.45,
    "wall_margin_mm": 1.0,
    "min_gap_mm": 2.0,
    "placement_attempts": 60,
    "class_scale": {"cone": [0.60, 0.72]},       # cone printed smaller than 40 mm (estimated from photos)
    "scale_jitter": [0.96, 1.06],
    "distractor_probability": 0.2,
    "palette": "bambu_pla_basic",
    "light_count": [1, 3],
    "seed": 20261108,
    # v2 additions; the defaults switch them off so a v1 config draws exactly the same random stream.
    "size_levels": None,        # {"1.0": w, "0.75": w, ...}: printed size grades relative to the STL
    "near_field": None,         # hands / remote / dark blocks outside or above the tray near the camera
    "depth_of_field": None,     # thin-lens defocus applied in post-processing from the depth pass
}

# Approximate sRGB of common matte PLA colours; jittered per scene. Real colours seen: green, grey, purple,
# yellow, white. The final ten competition colours are not known yet, so hue coverage is deliberately wide.
PALETTE = {
    "green": (0, 174, 66), "grey": (138, 137, 140), "purple": (94, 67, 183), "yellow": (244, 238, 42),
    "white": (240, 240, 236), "red": (193, 46, 31), "orange": (255, 106, 19), "blue": (10, 90, 200),
    "black": (30, 30, 32), "pink": (245, 140, 175), "brown": (125, 82, 50), "cyan": (0, 155, 200),
    "dark_green": (22, 96, 52), "beige": (230, 210, 170),
}


# ----------------------------------------------------------------------------- meshes


def load_binary_stl(path: Path) -> np.ndarray:
    raw = Path(path).read_bytes()
    count = int(np.frombuffer(raw, "<u4", 1, 80)[0])
    if len(raw) != 84 + count * 50:
        raise ValueError(f"Not a binary STL: {path}")
    dtype = np.dtype([("normal", "<f4", (3,)), ("vertices", "<f4", (9,)), ("attribute", "<u2")])
    tri = np.frombuffer(raw, dtype=dtype, offset=84)["vertices"].reshape(-1, 3, 3).astype(np.float64)
    if not np.isfinite(tri).all() or not len(tri):
        raise ValueError(f"Invalid mesh: {path}")
    return tri


def sphere_mesh(radius: float = 20.0, lat: int = 32, lon: int = 64) -> np.ndarray:
    pts = lambda j, i: radius * np.array([math.sin(math.pi * j / lat) * math.cos(2 * math.pi * i / lon),
                                          math.sin(math.pi * j / lat) * math.sin(2 * math.pi * i / lon),
                                          math.cos(math.pi * j / lat)]) + [0, 0, radius]
    faces = []
    for j in range(lat):
        for i in range(lon):
            a, b, c, d = pts(j, i), pts(j, i + 1), pts(j + 1, i + 1), pts(j + 1, i)
            if j > 0:
                faces.append((a, c, b))
            if j < lat - 1:
                faces.append((a, d, c))
    return np.asarray(faces)


def load_meshes(model_dir: Path = MODEL_DIR) -> dict[str, np.ndarray]:
    meshes = {name: load_binary_stl(model_dir / f"{name}.stl") for name in CLASSES if name != "sphere"}
    meshes["sphere"] = sphere_mesh()
    for name, tri in meshes.items():   # centre in x/y, bottom at z=0 in the design pose
        v = tri.reshape(-1, 3)
        shift = np.array([(v[:, 0].min() + v[:, 0].max()) / 2, (v[:, 1].min() + v[:, 1].max()) / 2, v[:, 2].min()])
        meshes[name] = tri - shift
    return meshes


def mesh_digests(model_dir: Path = MODEL_DIR) -> dict[str, str]:
    return {name: hashlib.sha256((model_dir / f"{name}.stl").read_bytes()).hexdigest()
            for name in CLASSES if name != "sphere"}


def center_of_mass(tri: np.ndarray) -> np.ndarray:
    """Volume centroid of a closed triangle mesh (signed tetrahedra from the origin)."""
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    vol = np.einsum("ij,ij->i", a, np.cross(b, c)) / 6.0
    return ((a + b + c) / 4.0 * vol[:, None]).sum(0) / vol.sum()


def resting_faces(tri: np.ndarray, merge_deg: float = 0.2, margin_mm: float = 0.0) -> list[dict]:
    """Stable support planes: convex-hull facets whose polygon contains the centre-of-mass projection.

    Coplanar hull triangles are merged; each entry has the outward normal, the support polygon area and
    whether the plane is a design-pose end face (normal parallel to the design z axis)."""
    verts = np.unique(np.round(tri.reshape(-1, 3), 6), axis=0)
    hull = ConvexHull(verts)
    com = center_of_mass(tri)
    groups: list[dict] = []
    for simplex, eq in zip(hull.simplices, hull.equations):
        normal, offset = eq[:3], eq[3]
        for g in groups:
            if g["normal"] @ normal > math.cos(math.radians(merge_deg)) and abs(g["offset"] - offset) < 0.05:
                g["points"].extend(verts[simplex])
                break
        else:
            groups.append({"normal": normal / np.linalg.norm(normal), "offset": offset,
                           "points": list(verts[simplex])})
    faces = []
    for g in groups:
        n = g["normal"]
        pts = np.asarray(g["points"])
        u = np.cross(n, [0, 0, 1] if abs(n[2]) < 0.9 else [1, 0, 0]); u /= np.linalg.norm(u)
        w = np.cross(n, u)
        p2 = np.column_stack((pts @ u, pts @ w))
        c2 = np.array([com @ u, com @ w])
        if len(np.unique(np.round(p2, 4), axis=0)) < 3:
            continue
        h2 = ConvexHull(p2)
        poly = p2[h2.vertices]
        # Inside test with margin: all edge equations negative.
        inside = all(eq[:2] @ c2 + eq[2] < -margin_mm - 1e-9 for eq in h2.equations)
        if not inside:
            continue
        faces.append({"normal": n.tolist(), "area": float(h2.volume), "end_face": bool(abs(n[2]) > 0.99),
                      "polygon_2d": poly.tolist()})
    if not faces:
        raise ValueError("Mesh has no stable resting face")
    return faces


def rotation_to_floor(normal, yaw: float) -> np.ndarray:
    """Rotation that turns the outward support normal to -z, followed by a yaw about z."""
    n = np.asarray(normal, float) / np.linalg.norm(normal)
    down = np.array([0.0, 0.0, -1.0])
    axis = np.cross(n, down)
    s, c = np.linalg.norm(axis), float(n @ down)
    if s < 1e-9:
        align = np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    else:
        k = axis / s
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        align = np.eye(3) + s * K + (1 - c) * (K @ K)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ align


# ----------------------------------------------------------------------------- camera


def _rotation_stl(yaw: float, pitch: float, roll: float) -> np.ndarray:
    f = np.array([-math.cos(pitch), -math.sin(pitch), 0.0])
    r = np.array([0.0, 0.0, -1.0])
    R = np.stack([r, np.cross(f, r), f])
    cy, sy = math.cos(yaw), math.sin(yaw)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    cr, sr = math.cos(roll), math.sin(roll)
    Rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    return Rz @ R @ Ry.T


def camera_from_stl_params(center_stl, yaw: float, pitch: float, roll: float, f: float,
                           width: int = 640, height: int = 480, cx: float | None = None,
                           cy: float | None = None) -> dict:
    """Camera dict in the world frame from parameters fitted in the tray STL frame (angles in radians)."""
    R = _rotation_stl(yaw, pitch, roll) @ STL_TO_WORLD.T
    C = STL_TO_WORLD @ np.asarray(center_stl, float)
    return {"width": width, "height": height, "fx": float(f), "fy": float(f),
            "cx": float(width / 2 if cx is None else cx), "cy": float(height / 2 if cy is None else cy),
            "R": R.tolist(), "C": C.tolist()}


def project(camera: dict, points) -> tuple[np.ndarray, np.ndarray]:
    P = np.asarray(points, float).reshape(-1, 3)
    pc = (P - np.asarray(camera["C"])) @ np.asarray(camera["R"]).T
    z = pc[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = np.column_stack((camera["fx"] * pc[:, 0] / z + camera["cx"], camera["fy"] * pc[:, 1] / z + camera["cy"]))
    return uv, z


def load_camera_family(path: Path) -> list[dict]:
    rows = json.loads(Path(path).read_text(encoding="utf-8"))["family"]
    return sorted(rows, key=lambda r: r["f_px"])


def family_camera(family: list[dict], f: float) -> dict:
    """Linear interpolation of the fitted camera family at focal length f (pixels)."""
    fs = [r["f_px"] for r in family]
    if not fs[0] <= f <= fs[-1]:
        raise ValueError(f"Focal length {f} outside the fitted family [{fs[0]}, {fs[-1]}]")
    j = max(0, min(len(fs) - 2, int(np.searchsorted(fs, f)) - 1))
    a, b = family[j], family[j + 1]
    t = (f - a["f_px"]) / (b["f_px"] - a["f_px"])
    mix = lambda k: (1 - t) * np.asarray(a[k], float) + t * np.asarray(b[k], float)
    return {"f_px": f, "center_stl_mm": mix("center_stl_mm").tolist(), "yaw_deg": float(mix("yaw_deg")),
            "pitch_deg": float(mix("pitch_deg")), "roll_deg": float(mix("roll_deg"))}


def sample_camera(rng: random.Random, cfg: dict, family: list[dict]) -> dict:
    f = rng.uniform(*cfg["focal_range_px"])
    base = family_camera(family, f)
    jit = cfg["camera_jitter"]
    center = np.asarray(base["center_stl_mm"]) + [rng.gauss(0, jit["position_mm"]) for _ in range(3)]
    ang = [math.radians(base[k] + rng.gauss(0, jit["angle_deg"])) for k in ("yaw_deg", "pitch_deg", "roll_deg")]
    w, h = cfg["image_width"], cfg["image_height"]
    pp = jit["principal_point_px"]
    cam = camera_from_stl_params(center, *ang, f, w, h, w / 2 + rng.uniform(-pp, pp), h / 2 + rng.uniform(-pp, pp))
    cam["family_f_px"] = f
    return cam


# ----------------------------------------------------------------------------- tray and placement


def make_tray(rng: random.Random, cfg: dict) -> dict:
    variants = cfg["tray_variants"]
    name = rng.choices(list(variants), weights=list(variants.values()), k=1)[0]
    tray = copy.deepcopy(TRAY_V1)
    tray["variant"] = name
    tray["near_cut_mm"] = 0.0
    if name == "tray_short":
        cut = rng.uniform(*cfg["tray_short_cut_mm"])
        tray["near_cut_mm"] = cut
        tray["fence_inner"][1] -= cut
        tray["plate"][1] -= cut
        tray["slot"] = [tray["slot"][0] - cut, tray["slot"][1] - cut, *tray["slot"][2:]]
        tray["bolt_holes"] = [[x - cut if x > 170 else x, y] for x, y in tray["bolt_holes"]]
    tint = rng.uniform(-6, 4)
    tray["color"] = [round(min(255, 236 + tint + rng.uniform(-3, 3))) for _ in range(3)]
    tray["roughness"] = rng.uniform(0.35, 0.7)
    tray["subsurface"] = rng.uniform(0.0, 0.25)
    return tray


def footprint(tri: np.ndarray, tolerance_mm: float = 0.05) -> np.ndarray:
    """Convex hull of the mesh projected on the floor, with near-collinear hull points removed."""
    import cv2
    pts = tri.reshape(-1, 3)[:, :2]
    hull = ConvexHull(np.unique(np.round(pts, 4), axis=0))
    poly = hull.points[hull.vertices]
    if len(poly) > 24:   # dense curved outlines (cylinder, cone, sphere): keep the shape within tolerance
        scale = 1000.0
        approx = cv2.approxPolyDP(np.rint(poly * scale).astype(np.int64).reshape(-1, 1, 2).astype(np.int32),
                                  tolerance_mm * scale, True).reshape(-1, 2) / scale
        # approxPolyDP keeps vertices of the hull, so the result stays inside it; grow back by the tolerance.
        centre = approx.mean(0)
        direction = approx - centre
        approx = approx + direction / np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-9) * tolerance_mm
        poly = approx
    return poly


def convex_overlap(a: np.ndarray, b: np.ndarray) -> bool:
    """Separating-axis test for two convex polygons (touching counts as overlap)."""
    for poly in (a, b):
        edges = np.roll(poly, -1, axis=0) - poly
        normals = np.column_stack((edges[:, 1], -edges[:, 0]))
        pa, pb = a @ normals.T, b @ normals.T
        if np.any((pa.max(0) < pb.min(0)) | (pb.max(0) < pa.min(0))):
            return False
    return True


def _points_to_segments(points: np.ndarray, poly: np.ndarray) -> float:
    a, b = poly, np.roll(poly, -1, axis=0)
    ab = b - a
    ap = points[:, None, :] - a[None]
    t = np.clip((ap * ab[None]).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-12)[None], 0, 1)
    closest = a[None] + t[..., None] * ab[None]
    return float(np.linalg.norm(points[:, None, :] - closest, axis=-1).min())


def polygon_distance(a: np.ndarray, b: np.ndarray) -> float:
    """0 if the convex polygons overlap or touch, else the smallest gap (mm)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if convex_overlap(a, b):
        return 0.0
    return min(_points_to_segments(a, b), _points_to_segments(b, a))


def posed_mesh(mesh: np.ndarray, rotation: np.ndarray, scale: float, translation) -> np.ndarray:
    out = (mesh * scale) @ np.asarray(rotation).T
    out[..., 2] -= out[..., 2].min()
    return out + np.asarray(translation, float)


def sample_pose(rng: random.Random, name: str, faces: list[dict], cfg: dict) -> tuple[np.ndarray, dict]:
    if name == "sphere":
        a, b, c = (rng.uniform(-math.pi, math.pi) for _ in range(3))
        R = rotation_to_floor([0, 0, -1], a) @ rotation_to_floor([math.sin(b), 0, math.cos(b)], c)
        return R, {"pose": "any"}
    if name == "cuboid":
        side = [f for f in faces if f["area"] < max(g["area"] for g in faces) - 1]
        top = [f for f in faces if f not in side]
    else:
        side = [f for f in faces if not f["end_face"]]
        top = [f for f in faces if f["end_face"]]
    if name in ("cube", "tetrahedron") or not side:
        pool, label = faces, "any_face"
    elif not top or rng.random() < cfg["side_pose_probability"]:
        pool, label = side, "side"
    else:
        pool, label = top, "upright"
    face = rng.choices(pool, weights=[f["area"] for f in pool], k=1)[0]
    return rotation_to_floor(face["normal"], rng.uniform(-math.pi, math.pi)), {"pose": label}


def sample_color(rng: random.Random) -> tuple[str, list[int]]:
    name = rng.choice(list(PALETTE))
    base = np.asarray(PALETTE[name], float)
    jitter = np.asarray([rng.gauss(0, 8) for _ in range(3)])
    return name, [int(v) for v in np.clip(base * rng.uniform(0.9, 1.08) + jitter, 0, 255)]


def place_objects(rng: random.Random, cfg: dict, tray: dict, meshes: dict, faces: dict) -> list[dict]:
    lo, hi = cfg["instances"]
    count = 0 if rng.random() < cfg["empty_fraction"] else rng.randint(lo, hi)
    x0, x1, y0, y1 = tray["fence_inner"]
    m = cfg["wall_margin_mm"]
    floor = tray["plate_thickness"]
    same = rng.random() < cfg["same_color_probability"]
    shared = sample_color(rng)
    placed: list[dict] = []
    for _ in range(count):
        cls = rng.randrange(len(CLASSES))
        name = CLASSES[cls]
        lo_s, hi_s = cfg["class_scale"].get(name, cfg["scale_jitter"])
        levels = cfg.get("size_levels")
        if levels:   # printed size grades relative to the STL (v2+); absent in v1 so its random stream is unchanged
            grades = sorted(levels, key=float, reverse=True)
            level = float(rng.choices(grades, weights=[levels[g] for g in grades])[0])
            scale = level * rng.uniform(lo_s, hi_s)
        else:
            level = None
            scale = rng.uniform(lo_s, hi_s)
        R, pose = sample_pose(rng, name, faces[name], cfg)
        local = posed_mesh(meshes[name], R, scale, (0, 0, floor))
        fp = footprint(local)
        contact = placed and rng.random() < cfg["contact_probability"]
        for _attempt in range(cfg["placement_attempts"]):
            if contact:
                anchor = rng.choice(placed)
                ax, ay = anchor["translation"][:2]
                ang = rng.uniform(0, 2 * math.pi)
                d = np.array([math.cos(ang), math.sin(ang)])
                near, far = 0.0, 120.0
                for _ in range(30):   # largest approach that still does not overlap the anchor
                    mid = (near + far) / 2
                    if convex_overlap(fp + [ax, ay] + d * mid, np.asarray(anchor["footprint"])):
                        near = mid
                    else:
                        far = mid
                tx, ty = np.array([ax, ay]) + d * (far + rng.uniform(0.0, 0.8))
            else:
                tx, ty = rng.uniform(x0, x1), rng.uniform(y0, y1)
            moved = fp + [tx, ty]
            if moved[:, 0].min() < x0 + m or moved[:, 0].max() > x1 - m or \
               moved[:, 1].min() < y0 + m or moved[:, 1].max() > y1 - m:
                continue
            gaps = [polygon_distance(moved, np.asarray(p["footprint"])) for p in placed]
            if contact:
                anchor_gap = polygon_distance(moved, np.asarray(anchor["footprint"]))
                if anchor_gap > 1.0 or any(g <= 0.0 for g in gaps):
                    continue
            elif any(g < cfg["min_gap_mm"] for g in gaps):
                continue
            color_name, color = shared if same else sample_color(rng)
            placed.append({
                "class_id": cls, "name": name, "scale": scale, **({"size_level": level} if levels else {}),
                "rotation": R.tolist(),
                "translation": [float(tx), float(ty), floor], **pose, "contact": bool(contact),
                "color_name": color_name, "color": color, "roughness": rng.uniform(0.3, 0.65),
                "specular": rng.uniform(0.3, 0.6), "layer_lines": rng.uniform(0.0, 1.0),
                "footprint": moved.tolist(),
            })
            break
    return placed


def sample_distractors(rng: random.Random, cfg: dict, tray: dict, placed: list[dict]) -> list[dict]:
    """Non-block objects lying on the tray floor (remote-control-like flat boxes, rods).

    They never intersect the blocks or each other. Nothing block-sized and box-like is generated, so an
    unlabelled distractor cannot look like a cube or cuboid."""
    items = []
    if rng.random() >= cfg["distractor_probability"]:
        return items
    x0, x1, y0, y1 = tray["fence_inner"]
    prints = [np.asarray(p["footprint"]) for p in placed]
    for _ in range(rng.randint(1, 2)):
        kind = rng.choices(["flat_box", "rod"], weights=[0.55, 0.45], k=1)[0]
        if kind == "flat_box":
            size = [rng.uniform(70, 140), rng.uniform(25, 50), rng.uniform(6, 14)]
        else:
            size = [rng.uniform(70, 160), rng.uniform(5, 12), 0.0]
            size[2] = size[1]
        for _attempt in range(cfg["placement_attempts"]):
            yaw = rng.uniform(-math.pi, math.pi)
            t = [rng.uniform(x0, x1), rng.uniform(y0, y1)]
            c, s_ = math.cos(yaw), math.sin(yaw)
            hx, hy = size[0] / 2, size[1] / 2
            corners = np.array([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]]) @ np.array([[c, s_], [-s_, c]]) + t
            if corners[:, 0].min() < x0 + 1 or corners[:, 0].max() > x1 - 1 or                corners[:, 1].min() < y0 + 1 or corners[:, 1].max() > y1 - 1:
                continue
            if any(polygon_distance(corners, other) < cfg["min_gap_mm"] for other in prints):
                continue
            prints.append(corners)
            items.append({"kind": kind, "size": size, "yaw": yaw,
                          "translation": [t[0], t[1], tray["plate_thickness"]], "footprint": corners.tolist(),
                          "color": [int(v) for v in (np.array([rng.uniform(15, 70)] * 3) if rng.random() < 0.7
                                                     else np.array(sample_color(rng)[1]) * 0.6)],
                          "roughness": rng.uniform(0.3, 0.8)})
            break
    return items


SKIN_TONES = [(232, 190, 160), (214, 164, 128), (190, 135, 100), (150, 100, 70), (110, 75, 55), (240, 205, 185)]


def floor_point(camera: dict, u: float, v: float, z: float) -> np.ndarray | None:
    """World point where the ray through pixel (u, v) meets the horizontal plane at height z (mm)."""
    R, C = np.asarray(camera["R"]), np.asarray(camera["C"])
    d = R.T @ np.array([(u - camera["cx"]) / camera["fx"], (v - camera["cy"]) / camera["fy"], 1.0])
    if d[2] >= -1e-6:
        return None
    t = (z - C[2]) / d[2]
    return C + t * d if t > 0 else None


def _near_field_rect(item: dict) -> tuple[float, float, float, float]:
    """Padded local rectangle (x0, x1, y0, y1) in mm; local +x is the item's front (finger tips)."""
    if item["kind"] == "hand":
        L, W, _ = item["palm_mm"]
        fl = item["finger_len_mm"]
        x0, x1, y0, y1 = -L / 2, L / 2 + fl, -W / 2 - 0.7 * fl, W / 2
        if item.get("holds_remote"):
            R = item["remote"]["size_mm"]
            x0, x1 = min(x0, L * 0.15 - R[0] / 2), max(x1, L * 0.15 + R[0] / 2)
    else:
        L, W, _ = item["size_mm"]
        x0, x1, y0, y1 = -L / 2, L / 2, -W / 2, W / 2
    pad = 10.0   # tilt and rounding
    return x0 - pad, x1 + pad, y0 - pad, y1 + pad


def _yaw_matrix(yaw: float) -> np.ndarray:
    """Row-vector rotation (points @ M), the same turn blender_render_scenes.py applies."""
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, s], [-s, c]])


def near_field_footprint(item: dict) -> np.ndarray:
    """Conservative floor-plane rectangle (mm) covering an item as built in blender_render_scenes.py."""
    x0, x1, y0, y1 = _near_field_rect(item)
    corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    c, s = math.cos(item["yaw"]), math.sin(item["yaw"])
    return corners @ np.array([[c, s], [-s, c]]) + item["anchor"][:2]


def sample_near_field(rng: random.Random, cfg: dict, camera: dict, tray: dict, placed: list[dict],
                      distractors: list[dict]) -> list[dict]:
    """Unlabelled things close to the camera: a hand (often holding a remote), a remote alone or a dark block.

    The item reaches in from outside the frame: its front edge sits where the ray through a pixel in one of
    the two bottom corners of the image meets a plane 0-40 mm above the plate, and its front faces the tray
    centre (+-40 deg). This matches the real false positives (a hand holding a remote over the near fence at
    the bottom-right corner). Where it overlaps the fence, the drop-hole ring or a bolt it is lifted 25-45 mm
    above the plate (clear of them); its floor footprint never overlaps a block or a distractor, so it can
    partly hide blocks from the camera but never intersects them.
    """
    nf = cfg["near_field"]
    if rng.random() >= nf["probability"]:
        return []
    floor = tray["plate_thickness"]
    x0, x1, y0, y1 = tray["fence_inner"]
    box = lambda a0, a1, b0, b1: np.array([[a0, b0], [a1, b0], [a1, b1], [a0, b1]], float)
    g = tray["fence_thickness"] + 5.0
    hx, hy = tray["hole_center"]
    rr = tray["hole_ring_outer_radius"] + 3.0
    raised = [box(x0 - g, x1 + g, y0 - g, y1 + g), box(hx - rr, hx + rr, hy - rr, hy + rr)] +         [box(bx - 8, bx + 8, by - 8, by + 8) for bx, by in tray["bolt_holes"]]
    lift_over = (tray["fence_height"] + 10.0, tray["fence_height"] + 30.0)
    solid = [np.asarray(o["footprint"]) for o in placed] + [np.asarray(d["footprint"]) for d in distractors]
    w, h = camera["width"], camera["height"]
    items, prints = [], []
    for _ in range(rng.randint(*nf["count"])):
        kind = rng.choices(["hand", "remote", "dark_block"], weights=nf["kind_weights"], k=1)[0]
        item = {"kind": kind, "roughness": rng.uniform(0.35, 0.8)}
        if kind == "hand":
            item.update(color=[int(np.clip(c * rng.uniform(0.85, 1.1), 0, 255)) for c in rng.choice(SKIN_TONES)],
                        palm_mm=[rng.uniform(75, 95), rng.uniform(70, 90), rng.uniform(22, 30)],
                        finger_len_mm=rng.uniform(55, 80), finger_curl=rng.uniform(0.0, 0.9),
                        holds_remote=rng.random() < 0.5)
            if item["holds_remote"]:
                item["remote"] = {"size_mm": [rng.uniform(140, 190), rng.uniform(38, 50), rng.uniform(14, 22)],
                                  "color": [int(rng.uniform(15, 60))] * 3}
        elif kind == "remote":
            item.update(size_mm=[rng.uniform(140, 190), rng.uniform(38, 50), rng.uniform(14, 22)],
                        color=[int(rng.uniform(15, 60))] * 3)
        else:
            item.update(size_mm=[rng.uniform(30, 120), rng.uniform(20, 60), rng.uniform(15, 50)],
                        color=[int(rng.uniform(20, 90))] * 3)
        for _attempt in range(nf["attempts"]):
            u = rng.choice([rng.uniform(0.0, 0.25), rng.uniform(0.75, 1.0)]) * w
            v = rng.uniform(0.8, 1.0) * h
            lift = rng.uniform(*nf["height_mm"])
            yaw_jitter, tilt = rng.uniform(-0.7, 0.7), rng.uniform(-0.35, 0.35)
            reach = rng.uniform(*nf["reach_mm"])     # how far the front edge pokes past the sampled point
            fp = None
            for _ in range(2):   # a second pass when the item has to be lifted over the fence
                p = floor_point(camera, u, v, floor + lift)
                if p is None:
                    break
                # Reach in from outside: front faces the tray centre and its edge sits at the sampled point.
                inward = np.array([(x0 + x1) / 2, (y0 + y1) / 2]) - p[:2]
                yaw = math.atan2(inward[1], inward[0]) + yaw_jitter
                item.update(yaw=yaw, tilt=tilt, reach_mm=reach, anchor=[0.0, 0.0, float(p[2])])
                rx0, rx1, ry0, ry1 = _near_field_rect(item)
                offset = np.array([rx1 - reach, (ry0 + ry1) / 2]) @ _yaw_matrix(yaw)
                item["anchor"] = [float(p[0] - offset[0]), float(p[1] - offset[1]), float(p[2])]
                fp = near_field_footprint(item)
                if lift < lift_over[0] and any(convex_overlap(fp, r) for r in raised):
                    lift = rng.uniform(*lift_over)
                    fp = None
                    continue
                break
            if fp is None:
                continue
            if any(convex_overlap(fp, other) for other in solid + prints):
                continue
            prints.append(fp)
            items.append(item)
            break
    return items


def sample_dof(rng: random.Random, cfg: dict, camera: dict) -> dict:
    """Thin-lens defocus: focus distance and the blur-circle diameter (pixels) at a near reference distance.

    The MaixCAM lens is fixed-focus; in the real photos the near tray edge is clearly defocused while the
    far end is only slightly soft. Aperture diameter follows from the sampled near blur.
    """
    dof = cfg["depth_of_field"]
    focus = rng.uniform(*dof["focus_mm"])
    near_coc = rng.uniform(*dof["near_coc_px"])
    ref = dof["reference_mm"]
    aperture = near_coc * focus * ref / (camera["fx"] * abs(focus - ref))
    return {"focus_mm": focus, "aperture_mm": aperture, "max_coc_px": dof["max_coc_px"]}


def sample_environment(rng: random.Random) -> dict:
    desk = rng.choice([(196, 160, 112), (214, 186, 140), (120, 120, 120), (60, 60, 64), (225, 225, 220)])
    return {
        "desk_color": [int(np.clip(c + rng.gauss(0, 12), 0, 255)) for c in desk],
        "desk_noise": rng.uniform(0.0, 0.6),
        "posts": rng.random() < 0.8,
        "back_wall_color": [int(rng.uniform(40, 230))] * 3,
        "back_wall_distance_mm": rng.uniform(250, 900),
        "world_strength": rng.uniform(0.4, 1.2),
        "world_color_kelvin": rng.uniform(3500, 7000),
        "clutter_boxes": rng.randint(0, 4),
        "clutter_seed": rng.randrange(2**31),
    }


def sample_lights(rng: random.Random, cfg: dict, tray: dict) -> list[dict]:
    lights = []
    cx, cy = (tray["fence_inner"][0] + tray["fence_inner"][1]) / 2, (tray["fence_inner"][2] + tray["fence_inner"][3]) / 2
    for i in range(rng.randint(*cfg["light_count"])):
        spot = i > 0 and rng.random() < 0.15
        lights.append({
            "type": "spot_area" if spot else "area",
            "position": [cx + rng.uniform(-900, 900), cy + rng.uniform(-900, 900), rng.uniform(600, 2200)],
            "size_mm": rng.uniform(60, 250) if spot else rng.uniform(800, 2500),
            "relative_power": rng.uniform(0.3, 1.0),
            "kelvin": rng.uniform(3200, 6800),
        })
    return lights


def sample_post(rng: random.Random) -> dict:
    """Camera-side effects applied after rendering (blur, noise, white balance, JPEG)."""
    return {
        "floor_target": rng.uniform(150, 215),      # median tray-floor luminance after exposure
        "wb_gains": [rng.uniform(0.94, 1.04), 1.0, rng.uniform(0.96, 1.10)],   # residual cast after auto white balance
        "blur_sigma": rng.uniform(0.5, 1.8),
        "noise_sigma": rng.uniform(0.8, 3.5),
        "chroma_noise": rng.uniform(0.0, 1.5),
        "vignette": rng.uniform(0.0, 0.25),
        "saturation": rng.uniform(0.85, 1.15),
        "contrast": rng.uniform(0.9, 1.1),
        "jpeg_quality": rng.randint(70, 95),
        "k1": rng.uniform(-0.04, 0.04),
    }


# ----------------------------------------------------------------------------- scenes


def scene_seed(base_seed: int, split: str, index: int) -> int:
    return int(hashlib.sha256(f"sim_v{SCENE_VERSION}:{base_seed}:{split}:{index}".encode()).hexdigest()[:12], 16)


class SceneSampler:
    def __init__(self, cfg: dict, root: Path = ROOT):
        self.cfg = cfg
        self.family = load_camera_family(root / cfg["camera_family"])
        self.meshes = load_meshes()
        self.faces = {name: resting_faces(mesh) for name, mesh in self.meshes.items() if name != "sphere"}
        self.faces["sphere"] = [{"normal": [0, 0, -1], "area": 1.0, "end_face": True}]

    def sample(self, split: str, index: int) -> dict:
        seed = scene_seed(self.cfg["seed"], split, index)
        rng = random.Random(seed)
        tray = make_tray(rng, self.cfg)
        scene = {
            "version": SCENE_VERSION, "key": f"sim_{split}_{index:06d}", "split": split, "index": index,
            "seed": seed, "camera": sample_camera(rng, self.cfg, self.family), "tray": tray,
            "objects": place_objects(rng, self.cfg, tray, self.meshes, self.faces),
            "distractors": None,
            "environment": sample_environment(rng), "lights": sample_lights(rng, self.cfg, tray),
            "post": sample_post(rng),
        }
        # Distractors are drawn last so that adding them never changes the block layout above.
        scene["distractors"] = sample_distractors(rng, self.cfg, tray, scene["objects"])
        # v2 additions come after everything else and only when configured, so v1 scenes are unchanged.
        if self.cfg.get("near_field"):
            scene["near_field"] = sample_near_field(rng, self.cfg, scene["camera"], tray, scene["objects"],
                                                    scene["distractors"])
        if self.cfg.get("depth_of_field"):
            scene["post"]["dof"] = sample_dof(rng, self.cfg, scene["camera"])
        return scene


def object_triangles(scene_obj: dict, meshes: dict) -> np.ndarray:
    tri = (meshes[scene_obj["name"]] * scene_obj["scale"]) @ np.asarray(scene_obj["rotation"]).T
    tri[..., 2] -= tri[..., 2].min()
    return tri + np.asarray(scene_obj["translation"])


def silhouette(camera: dict, tri: np.ndarray) -> np.ndarray:
    """Unoccluded silhouette of a mesh under the pinhole model (bool HxW); triangles behind the camera skipped."""
    import cv2
    h, w = camera["height"], camera["width"]
    uv, z = project(camera, tri.reshape(-1, 3))
    uv, z = uv.reshape(-1, 3, 2), z.reshape(-1, 3)
    mask = np.zeros((h, w), np.uint8)
    keep = (z > 1).all(1)
    # One call per triangle: a single fillPoly over overlapping triangles uses an even-odd fill.
    for p in np.rint(uv[keep] * 16).astype(np.int32):
        cv2.fillConvexPoly(mask, p, 1, lineType=cv2.LINE_8, shift=4)
    return mask.astype(bool)


def load_config(path: Path | None) -> dict:
    cfg = copy.deepcopy(DEFAULTS)
    if path is not None:
        overrides = json.loads(Path(path).read_text(encoding="utf-8"))
        unknown = set(overrides) - set(DEFAULTS) - {"description", "render", "splits"}
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        cfg.update(overrides)
    return cfg
