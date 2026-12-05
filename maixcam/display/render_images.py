"""用 models/blocks_40mm 的 STL 渲染屏幕用物品图（4 形状 × 4 颜色，240×240 PNG）。

用法：python maixcam/display/render_images.py [输出目录]
纯 numpy + Pillow：正交投影、画家算法、平滑/平直着色，深色背景（白色物块也看得清）。
另输出 16_blank.png 作为「空白」资源（ID 16）。
"""

import os
import sys
import math

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from display_map import DISPLAY_ORDER, image_filename  # noqa: E402

STL_DIR = os.path.join(HERE, "..", "..", "models", "blocks_40mm")
SIZE, SS = 240, 3
BG = (38, 44, 58)
RGB = {"white": (238, 238, 238), "red": (214, 40, 40), "green": (40, 165, 70), "qing": (36, 92, 205)}
SMOOTH = {"cylinder", "cone", "sphere"}


def load_stl(path):
    raw = open(path, "rb").read()
    n = int(np.frombuffer(raw[80:84], "<u4")[0])
    if 84 + 50 * n == len(raw):
        rec = np.frombuffer(raw[84:], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
        return rec["v"].astype(np.float64)
    tris = []  # ASCII 兜底
    cur = []
    for line in raw.decode("ascii", "ignore").splitlines():
        p = line.split()
        if p and p[0] == "vertex":
            cur.append([float(x) for x in p[1:4]])
            if len(cur) == 3:
                tris.append(cur)
                cur = []
    return np.array(tris)


def face_normals(tri):
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def smooth_normals(tri, fn, cos_thr=0.8):
    """每个面的法线 = 共顶点且夹角小于阈值的相邻面法线之和（保留棱，圆面变光滑）。"""
    key = np.round(tri.reshape(-1, 3), 3)
    _, vid = np.unique(key, axis=0, return_inverse=True)
    vid = vid.reshape(-1, 3)
    owners = {}
    for f, ids in enumerate(vid):
        for v in ids:
            owners.setdefault(int(v), []).append(f)
    out = np.empty_like(fn)
    for f, ids in enumerate(vid):
        acc = fn[f].copy()
        seen = {f}
        for v in ids:
            for g in owners[int(v)]:
                if g not in seen:
                    seen.add(g)
                    if fn[g] @ fn[f] > cos_thr:
                        acc += fn[g]
        out[f] = acc / max(np.linalg.norm(acc), 1e-12)
    return out


def rot(az, el):
    a, e = math.radians(az), math.radians(el)
    rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    rx = np.array([[1, 0, 0], [0, math.cos(e), -math.sin(e)], [0, math.sin(e), math.cos(e)]])
    return rx @ (rz.T).T


def render(shape, color):
    tri = load_stl(os.path.join(STL_DIR, shape + ".stl"))
    tri = tri - np.array([20.0, 20.0, 0.0]) * 0 - (tri.reshape(-1, 3).min(0) + tri.reshape(-1, 3).max(0)) / 2
    R = rot(35, 55)                # 绕 z 转 35°，再俯视（z 轴朝上，相机在斜上方）
    tri_c = tri @ R.T
    fn = face_normals(tri)
    nn = smooth_normals(tri, fn) if shape in SMOOTH else fn
    light = np.array([-0.45, -0.60, 0.65])
    light /= np.linalg.norm(light)
    ln = nn @ R.T
    # 相机沿 -y（屏幕外）看向 +y：可见面法线 y 分量 < 0 的朝向观察者
    view = np.array([0.0, -1.0, 0.0])
    vis = (fn @ R.T) @ view > 0
    lam = np.clip(ln @ (R @ light), 0, 1)
    bright = 0.30 + 0.75 * lam
    spec = 0.25 * np.clip(ln @ ((R @ light + view) / np.linalg.norm(R @ light + view)), 0, 1) ** 24
    base = np.array(RGB[color], float)
    col = np.clip(base[None] * bright[:, None] + 255 * spec[:, None], 0, 255).astype(int)

    xy = tri_c[:, :, [0, 2]].copy()
    xy[:, :, 1] *= -1
    span = np.abs(xy).max()
    scale = SIZE * SS * 0.40 / span
    xy = xy * scale + SIZE * SS / 2
    depth = tri_c[:, :, 1].mean(axis=1)
    order = np.argsort(-depth)       # 远的先画
    im = Image.new("RGB", (SIZE * SS, SIZE * SS), BG)
    d = ImageDraw.Draw(im)
    # 投影阴影
    foot = xy[:, :, :].reshape(-1, 2)
    cx, cy = SIZE * SS / 2, SIZE * SS * 0.80
    w = (foot[:, 0].max() - foot[:, 0].min()) * 0.55
    d.ellipse([cx - w, cy - w * 0.28, cx + w, cy + w * 0.28], fill=(28, 33, 44))
    for i in order:
        if vis[i]:
            c = tuple(int(x) for x in col[i])
            d.polygon([tuple(p) for p in xy[i]], fill=c, outline=c)
    return im.resize((SIZE, SIZE), Image.LANCZOS)


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "images")
    os.makedirs(out, exist_ok=True)
    for shape, color in DISPLAY_ORDER:
        render(shape, color).save(os.path.join(out, image_filename(shape, color)))
    Image.new("RGB", (SIZE, SIZE), BG).save(os.path.join(out, "16_blank.png"))
    print("wrote", len(DISPLAY_ORDER) + 1, "images to", out)


if __name__ == "__main__":
    main()
