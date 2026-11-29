"""平行四连杆改造夹爪的装配干涉与行程核查（桌面估算，不代替试装）。

把现有齿轮 STL、加耳固定板和 gripper_parallel_parts.py 生成的指座、随动连杆、垫套
按设计位置装配，在整个开合范围内逐个角度求两两相交体积，并输出开口与指尖高度。

用法：python scripts/gripper_parallel_check.py [--gap 1.0] [--step 2]
"""
import argparse
import itertools
import math
import os
import sys

import numpy as np
import trimesh

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gripper_parallel_parts as gp  # noqa: E402

GEAR_STL = os.path.join(gp.PRINT_DIR, "齿轮.STL")
GEAR_C = np.array([15.507, 34.122])   # 齿轮 STL 中的齿轮中心
GEAR_PIN = np.array([27.55, 3.30])    # 齿轮 STL 中的臂端销中心
MID_X = (gp.IDLER_C[0] + gp.SERVO_C[0]) / 2


def rot_z(deg, about=(0.0, 0.0)):
    m = np.eye(4)
    a = math.radians(deg)
    m[:2, :2] = [[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]
    t1 = np.eye(4)
    t1[:2, 3] = -np.asarray(about)
    t2 = np.eye(4)
    t2[:2, 3] = about
    return t2 @ m @ t1


def move(m, x=0.0, y=0.0, z=0.0):
    return m.translate([x, y, z])


def mirror_mid(m):
    return m.mirror([1, 0, 0]).translate([2 * MID_X, 0, 0])


def transform(m, mat):
    return m.transform(mat[:3, :].tolist())


def assemble(theta, gap, gear, carrier, link, spacer, plate):
    """theta：摆臂偏离竖直向内的角度（度）。返回 {名称: Manifold}（左右两侧）。"""
    z_gear = gp.PLATE_Z[1] + gap
    vec = GEAR_PIN - GEAR_C
    arm = float(np.hypot(*vec))
    theta0 = math.degrees(math.atan2(vec[0], -vec[1]))
    gx, gy = gp.IDLER_C
    g = move(gear, -GEAR_C[0], -GEAR_C[1])
    g = transform(g, rot_z(theta - theta0))
    g = move(g, gx, gy, z_gear)
    hx = gx + arm * math.sin(math.radians(theta))
    hy = gy - arm * math.cos(math.radians(theta))
    c = move(carrier, hx, hy, z_gear)
    phi = math.degrees(math.atan2(-math.cos(math.radians(theta)), math.sin(math.radians(theta))))
    px, py = gx - gp.OFFSET, gy
    lk = move(transform(link, rot_z(phi)), px, py, z_gear + gp.PLATE_LAYER[1] + 0.5)
    sp = move(spacer, px, py, gp.PLATE_Z[1])
    left = {"齿轮": g, "指座": c, "随动连杆": lk, "垫套": sp}
    parts = {f"左{k}": v for k, v in left.items()}
    parts.update({f"右{k}": mirror_mid(v) for k, v in left.items()})
    parts["固定板"] = plate
    return parts, (hx, hy)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gap", type=float, default=1.0, help="齿轮背面到固定板正面距离 mm")
    ap.add_argument("--step", type=float, default=2.0)
    a = ap.parse_args()
    gear = gp.from_trimesh(trimesh.load(GEAR_STL))
    carrier = gp.carrier_left()
    link = gp.link()
    spacer = gp.spacer(gp.PLATE_LAYER[1] + 0.5 + a.gap)
    plate = gp.new_plate()
    face = gp.PAD_FACE + 1.0  # 贴 1 mm 硅胶
    th_close = math.degrees(math.asin((28 - 2 * face) / (2 * gp.ARM)))
    th_open = math.degrees(math.asin((28 - 2 * face - 62) / (2 * gp.ARM)))
    print(f"摆臂角范围 {th_close:.1f}°（两指贴合）到 {th_open:.1f}°（开口 62 mm），共 {th_close - th_open:.1f}°")
    print("| 摆臂角 ° | 指面间距 mm | 指尖相对齿轮轴 mm | 干涉（>0.5 mm³） |")
    print("|---|---|---|---|")
    bad = 0
    th = th_close
    while th >= th_open - 1e-6:
        parts, (hx, hy) = assemble(th, a.gap, gear, carrier, link, spacer, plate)
        hits = []
        for (n1, m1), (n2, m2) in itertools.combinations(parts.items(), 2):
            if {n1, n2} == {"左齿轮", "右齿轮"}:
                continue  # 齿轮啮合由原设计保证
            v = (m1 ^ m2).volume()
            if v > 0.5:
                hits.append(f"{n1}/{n2} {v:.1f}")
        gap_mm = 2 * (gp.IDLER_C[0] + 14 - hx) - 2 * face
        tip = hy + gp.PAD_BOT - gp.IDLER_C[1]
        print(f"| {th:.1f} | {gap_mm:.1f} | {tip:.1f} | {'；'.join(hits) or '无'} |")
        bad += bool(hits)
        th -= a.step
    print("全部角度无干涉" if not bad else f"{bad} 个角度有干涉")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
