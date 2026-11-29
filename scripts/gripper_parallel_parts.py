"""生成夹爪平行四连杆改造件的 STL（不需要 CAD 软件）。

改造思路见 docs/夹爪平行连杆改造说明.md。保留现有两个模数 2、14 齿的摆臂齿轮和 MG995 夹爪舵机，
每侧加一根随动连杆，把原来自由摆动的指垫换成「指座」：指座一端挂在齿轮摆臂末端原有的 Ø2 销上，
另一端接随动连杆，随动连杆的固定铰点在齿轮中心水平向外 20 mm 处，于是摆臂、随动连杆、指座和
固定板构成平行四边形，指面在任何开口下都保持竖直。

坐标约定（指座）：铰链销轴为原点；x 指向夹爪中心（左指座），y 向上，z 沿销轴方向，
z = 0 为齿轮背面（贴固定板一侧）。齿轮厚 9 mm，摆臂本体在 z = 2–7，臂端两侧各伸出一段
Ø2 × 2 mm 的销（z = 0–2、7–9）。指座做成 U 形叉，两片叉耳的 Ø2.3 孔扣在这两段销上。

用法：python scripts/gripper_parallel_parts.py [--gap 0.5 1.0 1.5 2.0] [--out 目录]
  --gap 为齿轮背面到固定板正面的实测距离（mm），只影响固定铰点垫套的长度。
"""
import argparse
import math
import os

import manifold3d as mf
import numpy as np
import trimesh

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PRINT_DIR = os.path.join(ROOT, "命题解析与建模文件", "3D打印")
OLD_PLATE = os.path.join(PRINT_DIR, "下方舵机固定板.STL")

# ---- 由现有 STL 实测的几何 ----
ARM = 33.1             # 齿轮中心到摆臂末端销孔
IDLER_C = (12.0, 10.0)  # 固定板上从动齿轮轴孔中心（STL 坐标）
SERVO_C = (40.0, 10.0)  # 舵机齿轮中心 = 从动轴 + 28 mm（m2 × 14 齿）；板上孔为 Ø11，留调节量
PLATE_Z = (15.0, 20.0)  # 固定板厚度方向范围，z > 20 一侧装齿轮

# ---- 改造设计参数 ----
OFFSET = 20.0          # 随动连杆固定铰点 = 齿轮中心水平向外 20 mm（平行四边形的另一条边）
PIVOT_D = 3.4          # M3 销孔
PIN_D = 2.3            # 臂端 Ø2 销
PRONGS = ((0.0, 1.8), (7.2, 9.0))  # 两片叉耳，中间 5.4 mm 让开 5 mm 厚的摆臂
ARM_STUB_R = 4.2       # 臂端超出销中心的最大半径，指座在此半径内（下方）不能有实体
PLATE_LAYER = (10.0, 14.0)   # 指座连接板（在齿轮前方）
LINK_LAYER_T = 4.0
LINK_W = 8.0
PAD_FACE = 5.0         # 指面（未贴硅胶）到销轴的水平距离；贴 1 mm 硅胶后为 6
PAD_TOP, PAD_BOT = -6.0, -26.0
PAD_Z = (-7.5, 16.5)   # 指面宽 24 mm，以叉口中面 z = 4.5 为中心
SEG = 64


def box(x0, x1, y0, y1, z0, z1):
    return mf.Manifold.cube([x1 - x0, y1 - y0, z1 - z0]).translate([x0, y0, z0])


def cyl_z(cx, cy, r, z0, z1):
    return mf.Manifold.cylinder(z1 - z0, r, r, SEG).translate([cx, cy, z0])


def slot_z(cx, cy, half_len, r, z0, z1):
    """沿 x 方向的长圆孔。"""
    a = cyl_z(cx - half_len, cy, r, z0, z1)
    b = cyl_z(cx + half_len, cy, r, z0, z1)
    return mf.Manifold.batch_hull([a, b])


def hex_z(cx, cy, flat, z0, z1):
    r = flat / math.sqrt(3)
    return mf.Manifold.cylinder(z1 - z0, r, r, 6).translate([cx, cy, z0])


def extrude_poly(points, z0, z1):
    cs = mf.CrossSection([points])
    return mf.Manifold.extrude(cs, z1 - z0).translate([0, 0, z0])


def to_trimesh(m):
    mesh = m.to_mesh()
    return trimesh.Trimesh(vertices=np.asarray(mesh.vert_properties)[:, :3],
                           faces=np.asarray(mesh.tri_verts), process=True)


def from_trimesh(t):
    mesh = mf.Mesh(vert_properties=np.asarray(t.vertices, dtype=np.float32),
                   tri_verts=np.asarray(t.faces, dtype=np.uint32))
    return mf.Manifold(mesh)


def carrier_left():
    """左指座。右指座由它沿 yz 平面镜像得到。"""
    p0, p1 = PLATE_LAYER
    prongs = None
    for z0, z1 in PRONGS:
        pr = cyl_z(0, 0, 3.0, z0, z1) + box(-3, 3, -9.5, 0, z0, z1)
        prongs = pr if prongs is None else prongs + pr
    block = box(-3, PAD_FACE, -9.5, -6.5, PAD_Z[0], p1)
    pad = extrude_poly([(2.0, PAD_BOT + 2), (4.0, PAD_BOT), (PAD_FACE, PAD_BOT),
                        (PAD_FACE, PAD_TOP), (2.0, PAD_TOP)], *PAD_Z)
    # 连接板：从销轴向外 OFFSET 处接随动连杆
    plate = box(-OFFSET - 4.5, 3, -9.5, 4.5, p0, p1)
    body = prongs + block + pad + plate
    body = body - cyl_z(0, 0, PIN_D / 2, -1, 10)
    body = body - cyl_z(-OFFSET, 0, PIVOT_D / 2, p0 - 1, p1 + 1)
    body = body - hex_z(-OFFSET, 0, 5.8, p0 - 0.01, p0 + 2.6)   # 背面 M3 螺母槽
    return body


def link():
    a = cyl_z(0, 0, LINK_W / 2, 0, LINK_LAYER_T)
    b = cyl_z(ARM, 0, LINK_W / 2, 0, LINK_LAYER_T)
    body = mf.Manifold.batch_hull([a, b])
    body = body - cyl_z(0, 0, PIVOT_D / 2, -1, LINK_LAYER_T + 1)
    body = body - cyl_z(ARM, 0, PIVOT_D / 2, -1, LINK_LAYER_T + 1)
    return body


def spacer(length):
    return cyl_z(0, 0, 3.0, 0, length) - cyl_z(0, 0, PIVOT_D / 2, -1, length + 1)


def new_plate():
    """原固定板加左右两个耳板，各开一个 M3 长圆孔（±1 mm 调节）作随动连杆固定铰点。"""
    old = from_trimesh(trimesh.load(OLD_PLATE))
    z0, z1 = PLATE_Z
    lx, ly = IDLER_C[0] - OFFSET, IDLER_C[1]
    rx, ry = SERVO_C[0] + OFFSET, SERVO_C[1]
    ears = box(lx - 6, 1.0, ly - 7, ly + 7, z0, z1) + box(57.0, rx + 7, ry - 7, ry + 7, z0, z1)
    plate = old + ears
    plate = plate - slot_z(lx, ly, 1.0, PIVOT_D / 2, z0 - 1, z1 + 1)
    plate = plate - slot_z(rx, ry, 1.0, PIVOT_D / 2, z0 - 1, z1 + 1)
    return plate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gap", type=float, nargs="+", default=[0.5, 1.0, 1.5, 2.0],
                    help="齿轮背面到固定板正面的距离 mm；未实测时按 0.5/1/1.5/2 各出一个垫套")
    ap.add_argument("--out", default=os.path.join(PRINT_DIR, "夹爪平行连杆改造"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    left = carrier_left()
    right = left.mirror([1, 0, 0])
    # 随动连杆在连接板前方，与连接板之间垫 1 片 M3 垫片（0.5 mm）
    link_back = PLATE_LAYER[1] + 0.5
    parts = {
        "指座_左.STL": left,
        "指座_右.STL": right,
        "随动连杆.STL": link(),
        "下方舵机固定板_加耳.STL": new_plate(),
    }
    for g in a.gap:
        parts[f"固定铰点垫套_间隙{g:.1f}_长{link_back + g:.1f}.STL"] = spacer(link_back + g)
    for name, m in parts.items():
        t = to_trimesh(m)
        assert t.is_watertight, name
        t.export(os.path.join(a.out, name))
        ext = np.ptp(t.vertices, axis=0)
        print(f"{name}: {ext[0]:.1f} × {ext[1]:.1f} × {ext[2]:.1f} mm，体积 {t.volume / 1000:.2f} cm³，"
              f"实体 {t.body_count}")


if __name__ == "__main__":
    main()
