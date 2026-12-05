"""串口屏显示内容的编号与名称（和屏幕工程里的图片资源顺序一一对应）。

第一次验收只有 4 形状 × 4 颜色 = 16 张图，资源 ID = 形状序号 × 4 + 颜色序号。
形状 / 颜色标签与 vision/runtime、docs/视觉识别物块清单.md 一致。
"""

SHAPE_NAMES_ZH = {
    "cylinder": "圆柱体", "cube": "正方体", "cuboid": "长方体",
    "tri_prism": "正三棱柱", "pent_prism": "正五棱柱", "hex_prism": "正六棱柱",
    "cone": "圆锥", "tetrahedron": "正四面体", "sphere": "球",
}
# qing = 实物的中蓝/钴蓝，屏幕上写「蓝色」（用户口径：红绿蓝白）。
# 若组委会官方颜色名不是「蓝」，只改这里和屏幕图片，不动别处。
COLOR_NAMES_ZH = {
    "white": "白色", "qing": "蓝色", "skyblue": "天蓝色", "yellow": "黄色", "red": "红色",
    "gray": "灰色", "green": "绿色", "purple": "紫色", "black": "黑色", "orange": "橙色",
}

# 第一次验收范围；顺序决定图片资源 ID，改动后必须同步重导屏幕工程里的图片。
DISPLAY_SHAPES = ("cube", "cylinder", "cone", "sphere")
DISPLAY_COLORS = ("white", "red", "green", "qing")
DISPLAY_ORDER = tuple((s, c) for s in DISPLAY_SHAPES for c in DISPLAY_COLORS)


def pic_id(shape, color):
    """屏幕工程里该物品图片的资源 ID（0 起）。不在范围内抛 KeyError。"""
    try:
        return DISPLAY_ORDER.index((shape, color))
    except ValueError:
        raise KeyError((shape, color))


def item_name(shape, color):
    """如 ('cube','red') -> '红色正方体'。"""
    return COLOR_NAMES_ZH[color] + SHAPE_NAMES_ZH[shape]


def image_filename(shape, color):
    return "%02d_%s_%s.png" % (pic_id(shape, color), shape, color)
