"""现装夹爪（双齿轮摆臂 + 铰接指垫）的开合几何估算。桌面估算，不代替实物测试。

几何参数来自 PR #3 中 `命题解析与建模文件/3D打印/` 的 STL 实测（见 docs/夹爪现状与改进方案.md）：
- 两个模数 2、14 齿的齿轮互相啮合，中心距 C = 28 mm（下方舵机固定板上两孔中心距也是 28 mm）；
- 齿轮臂长 L = 33.1 mm（齿轮中心到指垫铰链孔）；
- 指垫通过铰链挂在臂端，可绕与齿轮轴平行的销自由转动；
  带折边指垫（零件4）接触面到铰链轴约 12.2 mm，平板指垫（夹板）约 3.3 mm。

记 θ 为摆臂偏离竖直向内的角度（向内为正），则：
  铰链间距 g = C - 2·L·sinθ；两指接触面间距 G = g - (o1 + o2)；
  铰链相对齿轮轴的高度 z = -L·cosθ（指尖高度随开口变化）。

舵机：两齿轮反向等角转动，所以 θ 的变化量等于舵机转角。舵机每微秒的转角（deg/µs）
和 1300 µs 时的实际开口都未实测，用参数给出，脚本输出各物块需要的脉宽。

用法：
  python scripts/gripper_linkage_check.py [--deg-per-us 0.09] [--close-us 1300] [--close-gap 0]
         [--open-us 1900] [--margin 5] [--squeeze 1] [--zb 1]
"""
import argparse
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gripper_grasp_check import cases  # noqa: E402

C = 28.0      # 齿轮中心距 mm（m2 × 14 齿）
L = 33.1      # 摆臂长 mm
O_LIP = 12.2  # 零件4（折边指垫）接触面到铰链轴 mm
O_FLAT = 3.3  # 夹板（平板指垫）接触面到铰链轴 mm


def gap_to_theta(gap, offsets):
    """接触面间距 → 摆臂角（度，向内为正）。超出几何范围返回 None。"""
    s = (C - (gap + offsets)) / (2 * L)
    if abs(s) > 1:
        return None
    return math.degrees(math.asin(s))


def theta_to_gap(theta, offsets):
    return C - 2 * L * math.sin(math.radians(theta)) - offsets


def hinge_z(theta):
    return -L * math.cos(math.radians(theta))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deg-per-us", type=float, default=0.09,
                    help="舵机每微秒转角；MG995/MG996R 标称约 0.09（2000 µs 对应 180°），实测常见 0.09–0.12")
    ap.add_argument("--close-us", type=float, default=1300, help="当前“合”脉宽 µs")
    ap.add_argument("--open-us", type=float, default=1900, help="当前“开”脉宽 µs")
    ap.add_argument("--close-gap", type=float, default=0.0,
                    help="合脉宽下两指接触面间距 mm（实测后填；0 表示刚好贴合）")
    ap.add_argument("--margin", type=float, default=5.0, help="单侧余量 mm（定位误差+间隙）")
    ap.add_argument("--squeeze", type=float, default=1.0, help="单侧压紧量 mm")
    ap.add_argument("--zb", type=float, default=1.0, help="指尖下缘离托盘高度 mm")
    a = ap.parse_args()

    off = O_LIP + O_FLAT
    th_close = gap_to_theta(a.close_gap, off)
    if th_close is None:
        sys.exit("close-gap 超出几何范围")
    sign = 1 if a.open_us > a.close_us else -1

    def us_for_gap(gap):
        th = gap_to_theta(gap, off)
        return None if th is None else a.close_us + sign * (th_close - th) / a.deg_per_us

    th_open = th_close - abs(a.open_us - a.close_us) * a.deg_per_us
    g_open = theta_to_gap(th_open, off)
    print(f"假设：合 {a.close_us:.0f} µs 时接触面间距 {a.close_gap:.1f} mm（摆臂 {th_close:.1f}°），"
          f"舵机 {a.deg_per_us:.3f} °/µs")
    print(f"开 {a.open_us:.0f} µs：摆臂 {th_open:.1f}°，接触面间距约 {g_open:.1f} mm")
    print()
    print("| 接触面间距 mm | 摆臂角 ° | 所需脉宽 µs | 铰链高度 mm（相对齿轮轴） |")
    print("|---|---|---|---|")
    for gap in (0, 5, 10, 20, 30, 40, 50, 60):
        th = gap_to_theta(gap, off)
        if th is None:
            print(f"| {gap} | 超出 | — | — |")
            continue
        print(f"| {gap} | {th:.1f} | {us_for_gap(gap):.0f} | {hinge_z(th):.1f} |")
    print()

    rows = list(cases(a.zb, a.margin, a.squeeze))
    ok = 0
    worst = []
    for r in rows:
        if r["need_close"] >= a.close_gap and r["need_open"] <= g_open:
            ok += 1
        else:
            worst.append(f"{r['name']} {int(r['scale'] * 100)}%")
    print(f"行程核查（夹爪已转到最佳方向）：通过 {ok}/{len(rows)}")
    if worst:
        print("不通过：" + "、".join(worst))
    need = gap_to_theta(5, off) - gap_to_theta(50, off)
    print(f"覆盖 5→50 mm 需要摆臂转 {need:.1f}°，约 {need / a.deg_per_us:.0f} µs；"
          f"当前 1300→1900 µs 给出 {abs(a.open_us - a.close_us) * a.deg_per_us:.0f}°")
    dz = hinge_z(gap_to_theta(50, off)) - hinge_z(gap_to_theta(5, off))
    print(f"开口 50 mm 时铰链比开口 5 mm 时高 {dz:.1f} mm：指尖下缘随开口上下移动，下降高度要按物块档位分别标定")


if __name__ == "__main__":
    main()
