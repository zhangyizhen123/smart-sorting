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
TRAIN = [("全部16块", 16, 10), ("散放", 5, 16), ("散放", 10, 14), ("紧贴+侧躺", 8, 14), ("手/遥控器在底角", 6, 8),
         ("空盘", 0, 3), ("空盘+手/遥控器在底角", 0, 3), ("换光照", 8, 12)]


def plan(session, seed, spec, light_last=False):
    rng = random.Random(seed)
    deck = []
    items = [(scene, n) for scene, n, k in spec for _ in range(k)]
    rng.shuffle(items)
    if light_last:   # 评估集把换光照的几张放到最后，先拍完顶灯的
        items.sort(key=lambda x: "换光照" in x[0])
    rows = []
    for i, (scene, n) in enumerate(items, 1):
        chosen = []
        while len(chosen) < n:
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
