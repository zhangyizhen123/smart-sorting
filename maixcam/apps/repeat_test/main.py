#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
重复定位测试 app（在屏幕上启动，避免从 ssh 启动相机）

  点 START 后夹爪抬到高位 1700 us，在标定点范围内做三组往返（约 3 分钟），
  每组前后在参考点拍照，结果在 /root/sorting/repeat/，电脑上用
  vision/scripts/analyze_repeat.py 分析。测试过程中点 EXIT 无效（会在当前动作后结束），
  需要紧急停止请断电。
"""

import traceback

from maix import app, display, image, touchscreen

LOG = "/root/repeat_test_app.log"


def log(*a):
    try:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(" ".join(str(x) for x in a) + "\n")
    except Exception:
        pass


def hit(x, y, r):
    return r[0] <= x < r[0] + r[2] and r[1] <= y < r[1] + r[3]


def main():
    disp = display.Display()
    W, H = disp.width(), disp.height()
    ts = touchscreen.TouchScreen()
    B_START = (W // 2 - 120, H // 2 - 10, 240, 70)
    B_EXIT = (W - 96, 4, 90, 36)
    lines = ["Repeat test: gripper moves ~3 min", "at HIGH lift (1700 us), XY only.",
             "Clear the tray area, then START."]

    def show(button=True):
        img = image.Image(W, H)
        img.draw_rect(0, 0, W, H, image.COLOR_BLACK, -1)
        for i, s in enumerate(lines[-8:]):
            img.draw_string(10, 10 + i * 22, s[:70], image.COLOR_WHITE, 1)
        if button:
            img.draw_rect(B_START[0], B_START[1], B_START[2], B_START[3], image.COLOR_GREEN, 2)
            img.draw_string(B_START[0] + 70, B_START[1] + 24, "START", image.COLOR_GREEN, 2)
        img.draw_rect(B_EXIT[0], B_EXIT[1], B_EXIT[2], B_EXIT[3], image.COLOR_RED, 2)
        img.draw_string(B_EXIT[0] + 14, B_EXIT[1] + 10, "EXIT", image.COLOR_RED, 2)
        disp.show(img)

    was = False
    done = False
    while not app.need_exit():
        x, y, pressed = ts.read()
        tap = pressed and not was
        was = pressed
        if tap and hit(x, y, B_EXIT):
            break
        if tap and not done and hit(x, y, B_START):
            lines.append("running...")
            show(False)

            def status(s):
                log(s)
                lines.append(s)
                show(False)
            try:
                import repeat_core
                rc = repeat_core.run(10, "/root/sorting/repeat", status)
                lines.append("finished rc=%s - photos in /root/sorting/repeat" % rc)
            except Exception as e:
                lines.append("ERROR: %s" % e)
                log(traceback.format_exc())
            done = True
        show(not done)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log("fatal:\n" + traceback.format_exc())
