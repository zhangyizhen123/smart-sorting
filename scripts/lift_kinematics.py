"""升降机构运动学与脉宽标定（桌面计算，不代替实测）。

升降结构（由 夹爪.SLDASM 预览和 上左/上右杆/零件10 的内嵌网格量得，见 docs/升降机构分析与标定.md）：
- 顶部 MG995（SP2）带动一对互相啮合的齿轮臂 `上左`、`上右杆`：齿顶圆约 Ø39，约 28–29 齿，
  两齿轮中心距约 36.4 mm（半距 A = 18.2），齿轮中心到臂端孔 L1 = 71 mm；
- 臂端经 `零件10`（孔距 L2 = 55 mm）连到 `下方舵机固定板` 顶部耳片的两个孔，两孔相距 30.2 mm（半距 B = 15.1）；
- 两齿轮反向等角转动，左右对称，所以下方夹爪只做竖直平移，姿态不变，也没有水平漂移。

记 β 为齿轮臂偏离竖直向外的角度，则下铰点在齿轮中心下方：
    H(β) = L1·cosβ + sqrt(L2² − (A − B + L1·sinβ)²)
β = 0 时腿伸直（死点附近，H 最大、灵敏度最低）；β ≈ 46.9° 时 零件10 变成水平（奇异位置，不能到达）。
安全使用范围取 β = 3°–42°。

用法：
  python scripts/lift_kinematics.py                         # 打印 H(β) 表
  python scripts/lift_kinematics.py --fit 1500:62,1600:48,1700:30,1800:9   # 用「脉宽:指尖离托盘高度 mm」拟合
  python scripts/lift_kinematics.py --selftest
"""
import argparse
import math
import sys

L1 = 71.0
L2 = 55.0
A = 18.2
B = 15.1
BETA_SAFE = (3.0, 42.0)
W_N = 2.0   # 下方组件重量估计（N），用于估算舵机扭矩


def height(beta_deg):
    b = math.radians(beta_deg)
    dx = A - B + L1 * math.sin(b)
    if abs(dx) >= L2:
        return None
    return L1 * math.cos(b) + math.sqrt(L2 * L2 - dx * dx)


def slope(beta_deg, d=0.25):
    h1, h2 = height(beta_deg - d), height(beta_deg + d)
    return (h2 - h1) / (2 * d)


def table():
    print("| β ° | 下铰点在齿轮中心下方 mm | 每度高度变化 mm | 舵机所需扭矩 kg·cm（负载 2 N） |")
    print("|---|---|---|---|")
    for beta in (0, 3, 6, 10, 15, 20, 25, 30, 35, 38, 40, 42, 44, 46):
        h = height(beta)
        s = slope(beta) if beta > 0 else 0.0
        tau = W_N * abs(s) * 180 / math.pi / 9.81 / 10   # N·mm → kg·cm
        print(f"| {beta} | {h:.1f} | {s:.2f} | {tau:.2f} |")
    lo, hi = BETA_SAFE
    print(f"\n安全范围 β {lo:.0f}°–{hi:.0f}°：竖直行程 {height(lo) - height(hi):.1f} mm")


def model(params, us):
    z0, beta0, k = params
    h = height(beta0 + k * (us - 1500.0))
    return None if h is None else z0 - h


def fit(points):
    """最小二乘拟合 Z0（齿轮中心到托盘的等效高度）、β(1500 µs)、k（°/µs，正负表示方向）。"""
    from scipy.optimize import least_squares

    us = [p[0] for p in points]
    hm = [p[1] for p in points]

    def resid(x):
        out = []
        for u, h in zip(us, hm):
            v = model(x, u)
            out.append(1e3 if v is None else v - h)
        return out

    # β 限制在两臂端相碰（约 −14°）到 零件10 水平（约 46.9°）之间；MG995 约 0.07–0.14 °/µs
    best = None
    for sign in (1, -1):
        kb = (0.06, 0.15) if sign > 0 else (-0.15, -0.06)
        for beta0 in range(-10, 44, 4):
            z0 = hm[0] + height(beta0)
            r = least_squares(resid, [z0, beta0, sign * 0.1],
                              bounds=([-1e4, -14.0, kb[0]], [1e4, 46.0, kb[1]]))
            if best is None or r.cost < best.cost:
                best = r
    return best


def report(res, points):
    z0, beta0, k = res.x
    rms = math.sqrt(2 * res.cost / len(points))
    print(f"拟合：β(1500 µs) = {beta0:.1f}°，k = {k:+.4f} °/µs，Z0 = {z0:.1f} mm，残差 RMS {rms:.2f} mm")
    if len(points) < 4:
        print("⚠ 测量点少于 4 个，拟合没有冗余，结果不可靠")
    if rms > 2.0:
        print("⚠ 残差超过 2 mm：测量有误，或实物与模型尺寸不符，不要使用下面的表")
    lo, hi = BETA_SAFE
    us_lo = 1500 + (lo - beta0) / k
    us_hi = 1500 + (hi - beta0) / k
    u0, u1 = sorted((us_lo, us_hi))
    u0, u1 = max(u0, 500.0), min(u1, 2500.0)
    print(f"安全脉宽：{u0:.0f}–{u1:.0f} µs（对应 β {lo:.0f}°–{hi:.0f}°）")
    print("| 脉宽 µs | β ° | 指尖离托盘 mm |")
    print("|---|---|---|")
    u = math.ceil(u0 / 25) * 25
    while u <= u1:
        print(f"| {u:.0f} | {beta0 + k * (u - 1500):.1f} | {model(res.x, u):.1f} |")
        u += 25
    for target in (1.0, 10.0, 46.0):
        cand = None
        uu = u0
        while uu <= u1:
            h = model(res.x, uu)
            if h is not None and (cand is None or abs(h - target) < abs(cand[1] - target)):
                cand = (uu, h)
            uu += 1
        print(f"指尖离托盘 {target:.0f} mm：约 {cand[0]:.0f} µs（模型 {cand[1]:.1f} mm）")


def selftest():
    truth = (150.0, 18.0, 0.1)
    pts = [(u, model(truth, u)) for u in (1380, 1480, 1580, 1680, 1730)]
    res = fit(pts)
    ok = all(abs(a - b) < 0.05 for a, b in zip(res.x, truth))
    print("selftest", "OK" if ok else f"FAIL {res.x}")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", help="逗号分隔的 脉宽:指尖离托盘高度(mm)，例如 1500:62,1600:48")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.fit:
        table()
        return 0
    points = [tuple(float(v) for v in item.split(":")) for item in a.fit.split(",")]
    res = fit(points)
    report(res, points)
    return 0


if __name__ == "__main__":
    sys.exit(main())
