"""Render sampled simulation scenes with Blender Cycles (runs inside Blender, not the project venv).

    blender -b --factory-startup --python-exit-code 3 -P vision/scripts/blender_render_scenes.py -- \
        --scenes scenes.jsonl --out RENDER_DIR [--samples 48] [--device CPU|CUDA|OPTIX] [--threads 0]

For every scene line it writes RENDER_DIR/<key>_rgb.npy (linear scene-referred RGB, float32) and
RENDER_DIR/<key>_index.npy (object index pass: blocks 1..N, tray parts 100-104, distractors 200+, near-field
items 300+, 0 = rest), RENDER_DIR/<key>_depth.npy (camera depth in mm, only for scenes with depth of field)
plus RENDER_DIR/<key>_done.json. Existing done markers are skipped, so an interrupted batch resumes.
Geometry, camera and every random choice come from the scene JSON (sim_scene.py); this script draws no
random numbers of its own except the Cycles sampling seed, which is also taken from the scene.
"""
import argparse
import json
import math
from pathlib import Path
import sys
import time

import bpy
from mathutils import Matrix
import numpy as np

MM = 0.001
SCRIPT_SHA256 = __import__("hashlib").sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
INDEX_PLATE, INDEX_FENCE, INDEX_RING, INDEX_BOLT, INDEX_BIN = 100, 101, 102, 103, 104


def args_after_dashes():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenes", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--samples", type=int, default=48)
    parser.add_argument("--device", default="CPU")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--denoise-gpu", action="store_true",
                        help="run OpenImageDenoise on the GPU (render backend setting; pixels differ slightly)")
    parser.add_argument("--models", required=True)
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    return parser.parse_args(argv)


# ----------------------------------------------------------------------------- helpers


def srgb_to_linear(c):
    c = np.asarray(c, float) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def kelvin_rgb(k):
    """Approximate black-body colour (Tanner Helland), normalised so green = 1, linear-ish."""
    t = k / 100.0
    r = 255 if t <= 66 else 329.698727446 * (t - 60) ** -0.1332047592
    g = 99.4708025861 * math.log(t) - 161.1195681661 if t <= 66 else 288.1221695283 * (t - 60) ** -0.0755148492
    b = 255 if t >= 66 else (0 if t <= 19 else 138.5177312231 * math.log(t - 10) - 305.0447927307)
    rgb = srgb_to_linear(np.clip([r, g, b], 1, 255))
    return (rgb / rgb[1]).tolist()


def load_stl(path):
    raw = Path(path).read_bytes()
    count = int(np.frombuffer(raw, "<u4", 1, 80)[0])
    dtype = np.dtype([("normal", "<f4", (3,)), ("vertices", "<f4", (9,)), ("attribute", "<u2")])
    return np.frombuffer(raw, dtype=dtype, offset=84)["vertices"].reshape(-1, 3, 3).astype(np.float64)


def sphere_mesh(radius=20.0, lat=32, lon=64):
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


def mesh_object(name, tri_mm, smooth_angle=None):
    verts, inverse = np.unique(np.round(tri_mm.reshape(-1, 3), 5), axis=0, return_inverse=True)
    faces = inverse.reshape(-1, 3)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata((verts * MM).tolist(), [], faces.tolist())
    mesh.validate()
    if smooth_angle is not None:
        mesh.shade_smooth()
        mesh.set_sharp_from_angle(angle=math.radians(smooth_angle))
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def box_tris(x0, x1, y0, y1, z0, z1):
    v = np.array([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
                  [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], float)
    q = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    return np.array([[v[a], v[b], v[c]] for a, b, c, d in q] + [[v[a], v[c], v[d]] for a, b, c, d in q])


def tube_tris(cx, cy, r_in, r_out, z0, z1, n=96):
    tris = []
    for i in range(n):
        a0, a1 = 2 * math.pi * i / n, 2 * math.pi * (i + 1) / n
        o0 = [cx + r_out * math.cos(a0), cy + r_out * math.sin(a0)]
        o1 = [cx + r_out * math.cos(a1), cy + r_out * math.sin(a1)]
        i0 = [cx + r_in * math.cos(a0), cy + r_in * math.sin(a0)]
        i1 = [cx + r_in * math.cos(a1), cy + r_in * math.sin(a1)]
        for p0, p1, flip in ((o0, o1, False), (i0, i1, True)):
            quad = [[*p0, z0], [*p1, z0], [*p1, z1], [*p0, z1]]
            if flip:
                quad = quad[::-1]
            tris += [[quad[0], quad[1], quad[2]], [quad[0], quad[2], quad[3]]]
        for z, up in ((z1, True), (z0, False)):
            quad = [[*o0, z], [*o1, z], [*i1, z], [*i0, z]]
            if not up:
                quad = quad[::-1]
            tris += [[quad[0], quad[1], quad[2]], [quad[0], quad[2], quad[3]]]
    return np.asarray(tris, float)


def prism_tris(cx, cy, radius, sides, z0, z1, phase=0.0):
    tris = []
    ring = [[cx + radius * math.cos(phase + 2 * math.pi * i / sides), cy + radius * math.sin(phase + 2 * math.pi * i / sides)]
            for i in range(sides)]
    for i in range(sides):
        p0, p1 = ring[i], ring[(i + 1) % sides]
        tris += [[[*p0, z0], [*p1, z0], [*p1, z1]], [[*p0, z0], [*p1, z1], [*p0, z1]]]
        tris += [[[cx, cy, z1], [*p0, z1], [*p1, z1]], [[cx, cy, z0], [*p1, z0], [*p0, z0]]]
    return np.asarray(tris, float)


def material(name, rgb255, roughness=0.5, specular=0.5, subsurface=0.0, metallic=0.0, layer_lines=0.0,
             noise=0.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    bsdf = nodes["Principled BSDF"]
    color = [*srgb_to_linear(rgb255).tolist(), 1.0]
    bsdf.inputs["Base Color"].default_value = color
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Specular IOR Level"].default_value = specular
    bsdf.inputs["Metallic"].default_value = metallic
    if subsurface > 0:
        bsdf.inputs["Subsurface Weight"].default_value = subsurface
        bsdf.inputs["Subsurface Radius"].default_value = (0.004, 0.004, 0.004)
        bsdf.inputs["Subsurface Scale"].default_value = 1.0
    if noise > 0:   # low-frequency brightness variation (desk, background)
        tex = nodes.new("ShaderNodeTexNoise")
        tex.inputs["Scale"].default_value = 18.0
        mix = nodes.new("ShaderNodeMixRGB")
        mix.blend_type = "MULTIPLY"
        mix.inputs["Fac"].default_value = noise
        mix.inputs["Color1"].default_value = color
        links.new(tex.outputs["Color"], mix.inputs["Color2"])
        links.new(mix.outputs["Color"], bsdf.inputs["Base Color"])
    if layer_lines > 0:   # FDM layer lines along the object's design z axis (0.2 mm pitch)
        coord = nodes.new("ShaderNodeTexCoord")
        sep = nodes.new("ShaderNodeSeparateXYZ")
        wave = nodes.new("ShaderNodeMath")
        wave.operation = "SINE"
        scale = nodes.new("ShaderNodeMath")
        scale.operation = "MULTIPLY"
        scale.inputs[1].default_value = 2 * math.pi / (0.2 * MM)
        bump = nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.08 * layer_lines
        bump.inputs["Distance"].default_value = 0.00005
        links.new(coord.outputs["Object"], sep.inputs[0])
        links.new(sep.outputs["Z"], scale.inputs[0])
        links.new(scale.outputs[0], wave.inputs[0])
        links.new(wave.outputs[0], bump.inputs["Height"])
        links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def assign(obj, mat, index):
    obj.data.materials.append(mat)
    obj.pass_index = index


# ----------------------------------------------------------------------------- scene


def clear_scene():
    for collection in (bpy.data.objects, bpy.data.meshes, bpy.data.materials, bpy.data.lights,
                       bpy.data.cameras, bpy.data.worlds, bpy.data.images, bpy.data.node_groups):
        for item in list(collection):
            if collection is bpy.data.images and item.name in ("Render Result", "Viewer Node"):
                continue
            collection.remove(item)


def setup_render(args):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = args.samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    if hasattr(scene.cycles, "denoising_use_gpu"):
        scene.cycles.denoising_use_gpu = bool(args.denoise_gpu)
    elif args.denoise_gpu:
        raise RuntimeError("This Blender build has no GPU denoising switch")
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 2
    scene.cycles.transmission_bounces = 2
    scene.cycles.filter_width = 1.0
    scene.render.film_transparent = False
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.render.use_persistent_data = False
    if args.threads > 0:
        scene.render.threads_mode = "FIXED"
        scene.render.threads = args.threads
    if args.device != "CPU":
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = args.device
        prefs.get_devices()
        for device in prefs.devices:
            device.use = device.type == args.device
        scene.cycles.device = "GPU"
    else:
        scene.cycles.device = "CPU"
    bpy.context.view_layer.use_pass_object_index = True
    bpy.context.view_layer.use_pass_z = True
    scene.use_nodes = True
    tree = scene.node_tree
    for node in list(tree.nodes):
        tree.nodes.remove(node)
    layers = tree.nodes.new("CompositorNodeRLayers")
    composite = tree.nodes.new("CompositorNodeComposite")
    tree.links.new(layers.outputs["Image"], composite.inputs["Image"])
    out = tree.nodes.new("CompositorNodeOutputFile")
    out.format.file_format = "OPEN_EXR"
    out.format.color_depth = "32"
    out.format.exr_codec = "ZIP"
    out.file_slots.clear()
    out.file_slots.new("rgb_")
    out.file_slots.new("index_")
    tree.links.new(layers.outputs["Image"], out.inputs["rgb_"])
    tree.links.new(layers.outputs["IndexOB"], out.inputs["index_"])
    out.file_slots.new("depth_")
    tree.links.new(layers.outputs["Depth"], out.inputs["depth_"])
    return out


def set_camera(cam):
    scene = bpy.context.scene
    scene.render.resolution_x = cam["width"]
    scene.render.resolution_y = cam["height"]
    scene.render.resolution_percentage = 100
    scene.render.pixel_aspect_x = scene.render.pixel_aspect_y = 1.0
    data = bpy.data.cameras.new("camera")
    data.sensor_fit = "HORIZONTAL"
    data.sensor_width = 36.0
    data.lens = cam["fx"] * 36.0 / cam["width"]
    data.shift_x = (cam["width"] / 2 - cam["cx"]) / cam["width"]
    data.shift_y = (cam["cy"] - cam["height"] / 2) / cam["width"]
    data.clip_start = 0.005
    data.clip_end = 20.0
    obj = bpy.data.objects.new("camera", data)
    bpy.context.scene.collection.objects.link(obj)
    R = np.asarray(cam["R"])       # rows: camera right, down, forward in world
    basis = np.column_stack((R[0], -R[1], -R[2]))   # Blender camera: +x right, +y up, looks along -z
    M = np.eye(4)
    M[:3, :3] = basis
    M[:3, 3] = np.asarray(cam["C"]) * MM
    obj.matrix_world = Matrix(M.tolist())
    scene.camera = obj


def build_tray(tray):
    px0, px1, py0, py1 = tray["plate"]
    t = tray["plate_thickness"]
    mat = material("tray", tray["color"], tray["roughness"], 0.4, tray["subsurface"])
    # Plate: box with the drop hole and slot cut by booleans.
    plate = mesh_object("plate", box_tris(px0, px1, py0, py1, 0, t))
    hx, hy = tray["hole_center"]
    cutters = [mesh_object("hole_cut", prism_tris(hx, hy, tray["hole_inner_radius"], 96, -5, t + 5))]
    sx0, sx1, sy0, sy1 = tray["slot"]
    if sx1 < px1:
        cutters.append(mesh_object("slot_cut", box_tris(sx0, sx1, sy0, sy1, -5, t + 5)))
    for cutter in cutters:
        mod = plate.modifiers.new("cut", "BOOLEAN")
        mod.operation = "DIFFERENCE"
        mod.object = cutter
        mod.solver = "EXACT"
        cutter.hide_render = True
    assign(plate, mat, INDEX_PLATE)
    fx0, fx1, fy0, fy1 = tray["fence_inner"]
    th, h = tray["fence_thickness"], tray["fence_height"]
    walls = np.concatenate([box_tris(fx0 - th, fx1 + th, fy0 - th, fy0, t, t + h),
                            box_tris(fx0 - th, fx1 + th, fy1, fy1 + th, t, t + h),
                            box_tris(fx0 - th, fx0, fy0, fy1, t, t + h),
                            box_tris(fx1, fx1 + th, fy0, fy1, t, t + h)])
    assign(mesh_object("fence", walls), mat, INDEX_FENCE)
    ring = tube_tris(hx, hy, tray["hole_inner_radius"], tray["hole_ring_outer_radius"], 0, t + h)
    assign(mesh_object("ring", ring, smooth_angle=40), mat, INDEX_RING)
    steel = material("bolt", (150, 150, 152), 0.35, 0.5, metallic=0.8)
    for bx, by in tray["bolt_holes"]:
        if bx > px1 - 3:
            continue
        assign(mesh_object("bolt", prism_tris(bx, by, 4.6, 6, t, t + 9, phase=0.3)), steel, INDEX_BOLT)
    # Dark bin below the drop hole.
    bin_mat = material("bin", (40, 42, 44), 0.8, 0.2)
    assign(mesh_object("bin", box_tris(hx - 80, hx + 80, hy - 80, hy + 80, -90, -85)), bin_mat, INDEX_BIN)


def build_environment(env, tray):
    rng = np.random.default_rng(env["clutter_seed"])
    desk = material("desk", env["desk_color"], 0.6, 0.3, noise=env["desk_noise"])
    assign(mesh_object("desk", box_tris(-1500, 1800, -1800, 1500, -110, -100)), desk, 0)
    plinth = material("base", [min(255, c + 10) for c in env["desk_color"]], 0.5, 0.3)
    px0, px1, py0, py1 = tray["plate"]
    assign(mesh_object("machine_base", box_tris(px0 - 60, px1 + 60, py0 - 60, py1 + 60, -100, -0.5)), plinth, 0)
    wall = material("wall", env["back_wall_color"], 0.8, 0.2, noise=0.3)
    d = env["back_wall_distance_mm"]
    assign(mesh_object("back_wall", box_tris(-d - 10, -d, -1500, 1200, -100, 1500)), wall, 0)
    if env["posts"]:
        alu = material("alu", (175, 178, 182), 0.35, 0.5, metallic=0.9)
        for y in (py1 + 5, py0 - 25):
            assign(mesh_object("post", box_tris(px0 - 25, px0 - 5, y, y + 20, -100, 420)), alu, 0)
        assign(mesh_object("beam", box_tris(px0 - 25, px0 - 5, py0 - 25, py1 + 25, 380, 400)), alu, 0)
    for i in range(env["clutter_boxes"]):
        size = rng.uniform([30, 30, 10], [160, 160, 120])
        x = rng.uniform(-d + 20, px0 - 40)
        y = rng.uniform(py0 - 200, py1 + 200)
        col = rng.integers(20, 235, 3).tolist()
        mat = material(f"clutter{i}", col, float(rng.uniform(0.3, 0.9)), 0.4)
        assign(mesh_object("clutter", box_tris(x - size[0] / 2, x + size[0] / 2, y - size[1] / 2, y + size[1] / 2,
                                               -100, -100 + size[2] + 100)), mat, 0)


def build_objects(scene, meshes):
    for i, item in enumerate(scene["objects"], start=1):
        tri = (meshes[item["name"]] * item["scale"]) @ np.asarray(item["rotation"]).T
        tri[..., 2] -= tri[..., 2].min()
        tri = tri + np.asarray(item["translation"])
        smooth = 30 if item["name"] in ("cylinder", "cone", "sphere") else None
        obj = mesh_object(f"block{i}_{item['name']}", tri, smooth_angle=smooth)
        # Layer lines follow the print direction: object-space z of the design pose.
        R = np.asarray(item["rotation"])
        obj_mat = material(f"m{i}", item["color"], item["roughness"], item["specular"],
                           subsurface=0.08 if sum(item["color"]) > 600 else 0.0, layer_lines=item["layer_lines"])
        assign(obj, obj_mat, i)
        # Mesh vertices are already in world coordinates; give the shader the design frame for layer lines.
        frame = bpy.data.objects.new(f"frame{i}", None)
        bpy.context.scene.collection.objects.link(frame)
        M = np.eye(4)
        M[:3, :3] = R
        M[:3, 3] = np.asarray(item["translation"]) * MM
        frame.matrix_world = Matrix(M.tolist())
        for node in obj_mat.node_tree.nodes:
            if node.type == "TEX_COORD":
                node.object = frame
    for j, item in enumerate(scene["distractors"]):
        sx, sy, sz = item["size"]
        if item["kind"] == "rod":
            tri = prism_tris(0, 0, sy / 2, 24, -sx / 2, sx / 2)   # centred, so it matches the sampled footprint
            tri = tri @ np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], float).T
            tri[..., 2] -= tri[..., 2].min()
        else:
            tri = box_tris(-sx / 2, sx / 2, -sy / 2, sy / 2, 0, sz)
        c, s = math.cos(item["yaw"]), math.sin(item["yaw"])
        tri = tri @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]).T + np.asarray(item["translation"])
        assign(mesh_object(f"distractor{j}", tri), material(f"d{j}", item["color"], item["roughness"], 0.4), 200 + j)


def _place(tri, item):
    """Tilt about the local y axis, turn by yaw, then put the lowest point at the anchor."""
    a, yaw = item["tilt"], item["yaw"]
    tilt = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    c, s = math.cos(yaw), math.sin(yaw)
    turn = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    tri = tri @ (turn @ tilt).T
    tri[..., 2] -= tri[..., 2].min()
    return tri + np.asarray(item["anchor"])


def _remote_tris(size):
    L, W, H = size
    body = box_tris(-L / 2, L / 2, -W / 2, W / 2, 0, H)
    buttons = [prism_tris(L * f, 0, W * 0.16, 16, H, H + 1.5) for f in (-0.3, -0.18, -0.06)]
    return body, np.concatenate(buttons)


def _finger(x0, y, length, radius, curl):
    """Finger along +x from (x0, y), bent down by curl (radians) halfway along."""
    half = length / 2
    seg = prism_tris(0, 0, radius, 12, 0, half) @ np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], float).T
    first = seg + [x0, y, 0]
    bend = np.array([[math.cos(curl), 0, math.sin(curl)], [0, 1, 0], [-math.sin(curl), 0, math.cos(curl)]])
    second = seg @ bend.T + [x0 + half, y, 0]
    return np.concatenate([first, second])


def build_near_field(scene):
    for j, item in enumerate(scene.get("near_field") or []):
        mat = material(f"nf{j}", item["color"], item["roughness"], 0.35,
                       subsurface=0.15 if item["kind"] == "hand" else 0.0)
        if item["kind"] == "hand":
            L, W, T = item["palm_mm"]
            parts = [box_tris(-L / 2, L / 2, -W / 2, W / 2, -T / 2, T / 2)]
            r = W / 9
            for k, f in enumerate((-0.36, -0.12, 0.12, 0.36)):
                length = item["finger_len_mm"] * (0.85 if k in (0, 3) else 1.0)
                parts.append(_finger(L / 2 - r, W * f, length, r, item["finger_curl"]))
            thumb = _finger(0, 0, item["finger_len_mm"] * 0.7, r * 1.1, 0.3)
            yaw_t = np.array([[0.5, -0.866, 0], [0.866, 0.5, 0], [0, 0, 1]])
            parts.append(thumb @ yaw_t.T + [-L * 0.1, -W / 2, 0])
            tri = np.concatenate(parts)
            remote = None
            if item.get("holds_remote"):
                body, buttons = _remote_tris(item["remote"]["size_mm"])
                shift = [L * 0.15, 0, -T / 2 - item["remote"]["size_mm"][2]]
                remote = (body + shift, buttons + shift)
            pieces = [("hand", tri, mat)]
            if remote:
                rmat = material(f"nfr{j}", item["remote"]["color"], 0.5, 0.4)
                bmat = material(f"nfb{j}", [min(255, item["remote"]["color"][0] + 70)] * 3, 0.4, 0.4)
                pieces += [("remote", remote[0], rmat), ("buttons", remote[1], bmat)]
            # Place all pieces with one rigid transform (anchor = lowest point of the group).
            stacked = np.concatenate([p[1] for p in pieces])
            placed = _place(stacked, item)
            offset = 0
            for name, tri_p, m in pieces:
                n = len(tri_p)
                obj = mesh_object(f"nf{j}_{name}", placed[offset:offset + n], smooth_angle=60 if name == "hand" else None)
                assign(obj, m, 300 + j)
                offset += n
        else:
            if item["kind"] == "remote":
                body, buttons = _remote_tris(item["size_mm"])
                stacked = np.concatenate([body, buttons])
                placed = _place(stacked, item)
                assign(mesh_object(f"nf{j}_remote", placed[:len(body)]), mat, 300 + j)
                bmat = material(f"nfb{j}", [min(255, item["color"][0] + 70)] * 3, 0.4, 0.4)
                assign(mesh_object(f"nf{j}_buttons", placed[len(body):]), bmat, 300 + j)
            else:
                L, W, H = item["size_mm"]
                assign(mesh_object(f"nf{j}_block", _place(box_tris(-L / 2, L / 2, -W / 2, W / 2, 0, H), item)), mat, 300 + j)


def build_lights(scene):
    env = scene["environment"]
    world = bpy.data.worlds.new("world")
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = [*kelvin_rgb(env["world_color_kelvin"]), 1.0]
    bg.inputs["Strength"].default_value = env["world_strength"]
    bpy.context.scene.world = world
    fx0, fx1, fy0, fy1 = scene["tray"]["fence_inner"]
    target = np.array([(fx0 + fx1) / 2, (fy0 + fy1) / 2, 0.0])
    for k, light in enumerate(scene["lights"]):
        data = bpy.data.lights.new(f"light{k}", "AREA")
        data.shape = "DISK"
        data.size = light["size_mm"] * MM
        dist = np.linalg.norm(np.asarray(light["position"]) - target) * MM
        # Power scaled with distance^2 so irradiance on the tray stays in a sane range.
        data.energy = 60.0 * light["relative_power"] * dist ** 2 * (4.0 if light["type"] == "spot_area" else 1.0)
        data.color = kelvin_rgb(light["kelvin"])
        if light["type"] == "spot_area":
            data.spread = math.radians(35)
        obj = bpy.data.objects.new(f"light{k}", data)
        bpy.context.scene.collection.objects.link(obj)
        pos = np.asarray(light["position"]) * MM
        forward = (target * MM - pos)
        forward /= np.linalg.norm(forward)
        z = -forward
        x = np.cross([0, 0, 1], z)
        x = x / np.linalg.norm(x) if np.linalg.norm(x) > 1e-6 else np.array([1.0, 0, 0])
        y = np.cross(z, x)
        M = np.eye(4)
        M[:3, :3] = np.column_stack((x, y, z))
        M[:3, 3] = pos
        obj.matrix_world = Matrix(M.tolist())


def main():
    args = args_after_dashes()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    names = ["cylinder", "cube", "cuboid", "tri_prism", "pent_prism", "hex_prism", "cone", "tetrahedron"]
    meshes = {}
    for name in names:
        tri = load_stl(Path(args.models) / f"{name}.stl")
        v = tri.reshape(-1, 3)
        meshes[name] = tri - [(v[:, 0].min() + v[:, 0].max()) / 2, (v[:, 1].min() + v[:, 1].max()) / 2, v[:, 2].min()]
    meshes["sphere"] = sphere_mesh()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    lines = [json.loads(line) for line in Path(args.scenes).read_text(encoding="utf-8").splitlines() if line.strip()]
    for scene in lines:
        done = out_dir / f"{scene['key']}_done.json"
        if done.exists():
            continue
        tick = time.time()
        clear_scene()
        file_output = setup_render(args)
        bpy.context.scene.cycles.seed = scene["seed"] % (2 ** 31)
        set_camera(scene["camera"])
        build_tray(scene["tray"])
        build_environment(scene["environment"], scene["tray"])
        build_objects(scene, meshes)
        build_near_field(scene)
        build_lights(scene)
        stage = out_dir / f"_stage_{scene['key']}"
        file_output.base_path = str(stage.resolve()) + "\\"
        bpy.context.scene.frame_set(1)
        bpy.ops.render.render(write_still=False)
        for slot, name in (("rgb_", "rgb"), ("index_", "index"), ("depth_", "depth")):
            produced = sorted(stage.glob(f"{slot}*.exr"))
            if len(produced) != 1:
                raise RuntimeError(f"Expected one {slot} EXR in {stage}, found {len(produced)}")
            image = bpy.data.images.load(str(produced[0]), check_existing=False)
            image.colorspace_settings.name = "Non-Color"
            w, h = image.size
            pixels = np.empty(w * h * 4, np.float32)
            image.pixels.foreach_get(pixels)
            pixels = pixels.reshape(h, w, 4)[::-1]          # Blender rows start at the bottom
            if name == "rgb":
                np.save(out_dir / f"{scene['key']}_rgb.npy", pixels[..., :3].astype(np.float32))
            elif name == "depth":
                if scene["post"].get("dof"):   # metres -> mm; only kept when post-processing needs it
                    np.save(out_dir / f"{scene['key']}_depth.npy", (pixels[..., 0] * 1000.0).astype(np.float32))
            else:
                np.save(out_dir / f"{scene['key']}_index.npy", np.rint(pixels[..., 0]).astype(np.uint16))
            bpy.data.images.remove(image)
            produced[0].unlink()
        stage.rmdir()
        done.write_text(json.dumps({"key": scene["key"], "seconds": round(time.time() - tick, 3),
                                    "blender": bpy.app.version_string, "samples": args.samples,
                                    "device": args.device, "denoise_gpu": bool(args.denoise_gpu),
                                    "script_sha256": SCRIPT_SHA256}) + "\n", encoding="utf-8")
        print(f"rendered {scene['key']} in {time.time() - tick:.1f}s", flush=True)


if __name__ == "__main__":
    main()
