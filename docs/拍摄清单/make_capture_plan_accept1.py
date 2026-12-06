"""第一次验收拍摄清单：红绿蓝白 × 正方体/圆柱/圆锥/球，只用 100% 尺寸，共 16 块，每块一个（确定性，种子固定）。

输出 capture_plan_accept1.csv 和板上 app 用的 plan.json（会话名沿用 eval_s03 / train_s04）。
"""
import csv, json, random, sys
SHAPES = ["正方体", "圆柱", "圆锥", "球"]
COLORS = ["红", "绿", "蓝", "白"]
BLOCKS = [c + s for s in SHAPES for c in COLORS]
# 场景, 每张块数, 张数
EVAL = [("全部16块", 16, 4), ("散放", 6, 8), ("紧贴+侧躺", 8, 6), ("手/遥控器在底角", 6, 4), ("空盘", 0, 2),
        ("散放·换光照", 8, 6)]
# 训练集 v2（2026-12-05，按 eval_s03 结果加强圆锥和白色）：圆锥 34/57、白色 45/59 最差，
# 主要是圆锥被认成四面体/球、侧躺圆柱被认成球、白圆锥/白球在白托盘上漏检。
# 第 4 项是必放的块；其余随机补足，白色和圆锥抽中概率加倍。
CONES = [c + "圆锥" for c in COLORS]
WHITES = ["白" + s for s in SHAPES]
LYING = [c + s for s in ("圆柱", "圆锥") for c in COLORS]
TRAIN = [("全部16块", 16, 8, []), ("散放", 5, 10, []), ("散放", 10, 8, []), ("紧贴+侧躺", 8, 10, []),
         ("圆锥专项：4个圆锥朝向各不同", 6, 10, CONES),
         ("白色专项：白块放中间、分开", 6, 10, WHITES),
         ("侧躺专项：圆柱圆锥都躺下", 6, 8, []),
         ("手/遥控器在底角", 6, 4, []), ("空盘", 0, 2, []), ("空盘+手/遥控器在底角", 0, 2, []),
         ("换光照", 8, 8, [])]
WEIGHT = {b: (2 if b in CONES or b in WHITES else 1) for b in BLOCKS}


def plan(session, seed, spec, light_last=False):
    rng = random.Random(seed)
    deck = []
    spec = [t if len(t) == 4 else t + ([],) for t in spec]
    items = [(scene, n, must) for scene, n, k, must in spec for _ in range(k)]
    rng.shuffle(items)
    if light_last:   # 评估集把换光照的几张放到最后，先拍完顶灯的
        items.sort(key=lambda x: "换光照" in x[0])
    rows = []
    for i, (scene, n, must) in enumerate(items, 1):
        pool = LYING if scene.startswith("侧躺专项") else BLOCKS
        chosen = list(must)
        while len(chosen) < n:
            if session != "eval_s03":   # 训练集按权重抽，不重复；评估集保持原抽法（已拍完，不能变）
                cand = [x for x in (pool if len(chosen) < 4 else BLOCKS) if x not in chosen]
                chosen.append(rng.choices(cand, [WEIGHT[x] for x in cand])[0]); continue
            if not deck:
                deck = BLOCKS[:]; rng.shuffle(deck)
            b = deck.pop()
            if b in chosen:
                deck.insert(0, b); continue
            chosen.append(b)
        chosen.sort(key=BLOCKS.index)
        rows.append({"session": session, "photo": f"{session}_{i:04d}", "scene": scene, "count": n,
                     "blocks": "、".join(b + "100%" for b in chosen) or "—"})
    return rows


if __name__ == "__main__":
    rows = plan("eval_s03", 20261130, EVAL, light_last=True) + plan("train_s04", 20261201, TRAIN)
    with open("capture_plan_accept1.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["session", "photo", "scene", "count", "blocks"]); w.writeheader(); w.writerows(rows)
    out = {}
    for r in rows:
        out.setdefault(r["session"], []).append({"photo": r["photo"], "scene": r["scene"],
                                                 "blocks": [] if r["blocks"] == "—" else r["blocks"].split("、")})
    with open(sys.argv[1] if len(sys.argv) > 1 else "plan.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, separators=(",", ":"))
    from collections import Counter
    for s in out:
        c = Counter(b for p in out[s] for b in p["blocks"])
        print(s, len(out[s]), "photos", sum(c.values()), "blocks", min(c.values()), "-", max(c.values()), "per block")

# 注：2026-12-05 训练集已按旧清单（提交 2d27be3）拍了 1–13 张，当时板上 plan.json 的 train_s04 改为
# 「旧清单前 13 张 + 本脚本新清单去掉 13 张普通场景后的 67 张」，重新编号。以 vision/maixcam/plan_capture/plan.json 为准，
# 不要再直接用本脚本覆盖 train_s04。
