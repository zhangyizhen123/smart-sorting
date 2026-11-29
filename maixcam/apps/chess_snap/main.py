#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
棋盘格拍照（C-04 镜头畸变标定用）

  全屏实时画面，点 SNAP 保存一张 640x480 原图到 /root/sorting/calib/chess/。
  每拍一张就把棋盘格换个位置和倾角：画面中心、四角、四边都要覆盖，
  倾斜 20~40 度朝不同方向，共 15~20 张。拍完按 EXIT，电脑上运行
  python vision/scripts/calibrate_lens.py <照片目录>。
  不使用串口，不会让机械动。
"""

import os
import traceback

from maix import app, camera, display, image, time, touchscreen

CAM_W, CAM_H = 640, 480
OUT_DIR = "/root/sorting/calib/chess"
LOG = "/root/chess_snap.log"
TARGET = 18


def log(*a):
    try:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(" ".join(str(x) for x in a) + "\n")
    except Exception:
        pass


def hit(x, y, r):
    return r[0] <= x < r[0] + r[2] and r[1] <= y < r[1] + r[3]


def next_index():
    os.makedirs(OUT_DIR, exist_ok=True)
    n = 0
    for name in os.listdir(OUT_DIR):
        if name.startswith("chess_") and name.endswith(".jpg"):
            try:
                n = max(n, int(name[6:9]))
            except ValueError:
                pass
    return n + 1


def main():
    disp = display.Display()
    W, H = disp.width(), disp.height()
    ts = touchscreen.TouchScreen()
    cam = camera.Camera(CAM_W, CAM_H)
    B_SNAP = (W // 2 - 110, H - 70, 220, 62)
    B_EXIT = (W - 110, 6, 104, 44)
    idx = next_index()
    msg = "move board, then SNAP"
    flash = 0
    was = False
    while not app.need_exit():
        img = cam.read()
        x, y, pressed = ts.read()
        tap = pressed and not was
        was = pressed
        if tap and hit(x, y, B_EXIT):
            break
        if tap and hit(x, y, B_SNAP):
            path = "%s/chess_%03d.jpg" % (OUT_DIR, idx)
            try:
                img.save(path)
                log("saved", path)
                msg = "saved %d / %d - move board" % (idx, TARGET)
                idx += 1
                flash = 4
            except Exception as e:
                msg = "save failed: %s" % e
                log(traceback.format_exc())
        show = img if (W, H) == (CAM_W, CAM_H) else img.resize(W, H)
        # 九宫格参考线，提醒覆盖四角和四边
        for k in (1, 2):
            show.draw_line(W * k // 3, 0, W * k // 3, H, image.COLOR_GRAY, 1)
            show.draw_line(0, H * k // 3, W, H * k // 3, image.COLOR_GRAY, 1)
        if flash:
            show.draw_rect(0, 0, W, H, image.COLOR_WHITE, 8)
            flash -= 1
        show.draw_rect(B_SNAP[0], B_SNAP[1], B_SNAP[2], B_SNAP[3], image.COLOR_GREEN, 3)
        show.draw_string(B_SNAP[0] + 62, B_SNAP[1] + 18, "SNAP", image.COLOR_GREEN, 3)
        show.draw_rect(B_EXIT[0], B_EXIT[1], B_EXIT[2], B_EXIT[3], image.COLOR_RED, 2)
        show.draw_string(B_EXIT[0] + 18, B_EXIT[1] + 12, "EXIT", image.COLOR_RED, 2)
        show.draw_string(8, 8, "photos %d" % (idx - 1), image.COLOR_YELLOW, 2)
        show.draw_string(8, 40, msg, image.COLOR_YELLOW, 1)
        disp.show(show)
        time.sleep_ms(10)
    log("exit")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log("fatal:\n" + traceback.format_exc())
