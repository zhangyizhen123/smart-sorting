"""生成四档尺寸混放拍摄清单 v2（确定性，种子固定）。

物块 = 9 形状 × 10 颜色 × 4 尺寸档，共 360 块，每块唯一。每张照片列出要摆的物块；同一张内不重复用同一块。
- 比赛式：6 个「形状+颜色」类别，每类 2 块不同尺寸，共 12 块（对应每轮 6 类、12 件）。
- 其他场景从 360 块里按洗牌发牌抽取，保证形状、颜色、尺寸三维都均衡。
"""
import csv, random, sys
from collections import Counter
SHAPES = ["圆柱", "正方体", "长方体", "三棱柱", "五棱柱", "六棱柱", "圆锥", "四面体", "球"]
COLORS = ["白", "青", "天蓝", "黄", "红", "灰", "绿", "紫", "黑", "橙"]
SIZES = ["100%", "75%", "50%", "25%"]
PAIRS = [(a, b) for i, a in enumerate(SIZES) for b in SIZES[i + 1:]]   # 6 种两档组合


class Deck:
    def __init__(self, items, rng): self.items, self.rng, self.cards = items, rng, []
    def draw(self, n, avoid=()):
        out, skipped = [], 0
        while len(out) < n:
            if not self.cards:
                self.cards = self.items[:]; self.rng.shuffle(self.cards)
            c = self.cards.pop()
            if c in out or c in avoid or any(c[:2] == o[:2] for o in out if len(c) == 2):
                self.cards.insert(0, c); skipped += 1
                if skipped > 10 * len(self.items): raise RuntimeError("cannot draw")
                continue
            out.append(c)
        return out


def plan(session, seed, spec):
    rng = random.Random(seed)
    blocks = Deck([(s, c, z) for s in SHAPES for c in COLORS for z in SIZES], rng)
    cats = Deck([(s, c) for s in SHAPES for c in COLORS], rng)
    pairs = Deck(PAIRS, rng)
    items = [(scene, n) for scene, n, count in spec for _ in range(count)]
    rng.shuffle(items)
    rows = []
    for i, (scene, n) in enumerate(items, 1):
        if scene == "比赛式" and len(SIZES) == 1:   # 只有一档尺寸：从全部块里取 12 块不同的
            chosen = blocks.draw(n)
        elif scene == "比赛式":
            chosen = []
            for s, c in cats.draw(6):
                a, b = pairs.draw(1)[0]
                chosen += [(s, c, a), (s, c, b)]
        else:
            chosen = blocks.draw(n) if n else []
        chosen.sort(key=lambda b: (SHAPES.index(b[0]), COLORS.index(b[1]), SIZES.index(b[2])))
        rows.append({"session": session, "photo": f"{session}_{i:04d}", "scene": scene, "count": len(chosen),
                     "blocks": "、".join(f"{c}{s}{z}" for s, c, z in chosen), "_b": chosen})
    return rows


# 场景, 每张块数, 张数
EVAL = [("空盘", 0, 2), ("空盘+手/遥控器在底角", 0, 4), ("比赛式", 12, 24), ("散放", 6, 10),
        ("紧贴+侧躺", 8, 8), ("手/遥控器在底角", 6, 6), ("小块靠远端", 6, 6)]
TRAIN = [("空盘", 0, 4), ("空盘+手/遥控器在底角", 0, 6), ("比赛式", 12, 50), ("散放", 4, 14), ("散放", 8, 16),
         ("紧贴+侧躺", 8, 16), ("手/遥控器在底角", 6, 10), ("小块靠远端", 6, 14), ("换光照", 8, 20)]


def stats(rows):
    b = [x for r in rows for x in r["_b"]]
    return {"photos": len(rows), "blocks": len(b), "distinct_blocks": len(set(b)),
            "shape": dict(Counter(x[0] for x in b)), "color": dict(Counter(x[1] for x in b)),
            "size": dict(Counter(x[2] for x in b))}


if __name__ == "__main__":
    if "--accept1" in sys.argv:   # 第一次验收：只有 4 形状 × 4 颜色（红、绿、蓝、白），蓝按"天蓝"
        sys.argv.remove("--accept1")
        SHAPES[:] = ["圆柱", "正方体", "圆锥", "球"]
        COLORS[:] = ["白", "天蓝", "红", "绿"]
        SIZES[:] = ["100%"]   # 只有 40 mm 的块，共 16 块
    ev, tr = plan("eval_s03", 20261129, EVAL), plan("train_s04", 20261130, TRAIN)
    out = sys.argv[1] if len(sys.argv) > 1 else "capture_plan.csv"
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["session", "photo", "scene", "count", "blocks"]); w.writeheader()
        for r in ev + tr: w.writerow({k: v for k, v in r.items() if k != "_b"})
    for name, rows in (("eval_s03", ev), ("train_s04", tr)):
        print(name, stats(rows))
