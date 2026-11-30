#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
清单拍照（D-39 拍摄会话 eval_s03 / train_s04）

  主页三个按钮：
    灯光测试 —— 每换一种打光拍一张，存 /root/sorting/capture/light_test/light_NN.jpg，电脑上分析后定灯光。
    评估集   —— eval_s03，30 张；训练集 —— train_s04，80 张。按 plan.json（由 docs/拍摄清单/capture_plan.csv
               生成）逐张显示场景和要摆的物块，点「拍照」存 /root/sorting/capture/<会话>/<会话>_NNNN.jpg 并跳到下一张。
  相机锁定：640x480，曝光、增益按 camera_lock.json（默认 9994 / 2688，与以前的训练照片一致）。
  白平衡：第一次进入评估集或训练集时，自动白平衡先稳定 2 秒，再把当时的白平衡增益写进 camera_lock.json 并锁定；
          之后两组都用同一组值。所以第一次进会话前要先把最终灯光开好。
  每拍一张都会更新 <会话>/session.json（与 train_s02 的格式兼容，另记白平衡和清单内容）。
  不使用串口，不会让机械动。
"""

import json
import os
import traceback

from maix import app, camera, display, image, time, touchscreen

CAM_W, CAM_H = 640, 480
BASE = "/root/sorting/capture"
LOCK = BASE + "/camera_lock.json"
LOG = "/root/plan_capture.log"
APP_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_LOCK = {"exposure": 9994, "gain": 2688}
FONTS = ["/maixapp/share/font/SourceHanSansCN-Regular.otf", "/maixapp/share/font/sourcehansans.otf"]


def log(*a):
    try:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(" ".join(str(x) for x in a) + "\n")
    except Exception:
        pass


def read_json(path, default=None):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def write_json(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def hit(x, y, r):
    return r[0] <= x < r[0] + r[2] and r[1] <= y < r[1] + r[3]


class Ui:
    def __init__(self):
        self.disp = display.Display()
        self.W, self.H = self.disp.width(), self.disp.height()
        self.ts = touchscreen.TouchScreen()
        self.was = False
        self.cn = False
        for path in FONTS:
            if os.path.exists(path):
                try:
                    image.load_font("cn", path, size=22)
                    image.set_default_font("cn")
                    self.cn = True
                    break
                except Exception:
                    log("font failed", path, traceback.format_exc())

    def tap(self):
        x, y, pressed = self.ts.read()
        t = pressed and not self.was
        self.was = pressed
        return (x, y) if t else None

    def text(self, img, x, y, s, color=image.COLOR_WHITE, scale=1.0):
        img.draw_string(x, y, s, color, scale)

    def button(self, img, r, label, color):
        img.draw_rect(r[0], r[1], r[2], r[3], image.COLOR_BLACK, -1)
        img.draw_rect(r[0], r[1], r[2], r[3], color, 3)
        self.text(img, r[0] + 12, r[1] + r[3] // 2 - 14, label, color, 1.2)


def valid_wb(g):
    try:
        return bool(g) and len(g) >= 3 and all(0.05 < float(v) < 20 for v in g)
    except Exception:
        return False


class Cam:
    def __init__(self):
        self.cam = camera.Camera(CAM_W, CAM_H)
        start = time.ticks_ms()
        while time.ticks_ms() - start < 1500:       # let the sensor start before forcing manual exposure
            self.cam.read()
        lock = read_json(LOCK, None) or dict(DEFAULT_LOCK)
        self.cam.exposure(int(lock["exposure"]))
        self.cam.gain(int(lock["gain"]))
        self.wb_locked = False
        if valid_wb(lock.get("wb_gain")):
            self.cam.set_wb_gain([float(v) for v in lock["wb_gain"]])
            self.wb_locked = True
        for _ in range(10):
            self.cam.read()
        log("camera", self.state())

    def read(self):
        return self.cam.read()

    def wb(self):
        try:
            return [round(float(v), 6) for v in self.cam.set_wb_gain()]
        except Exception:
            return None

    def state(self):
        return {"exposure_read": self.cam.exposure(), "gain_read": self.cam.gain(), "wb_gain": self.wb(),
                "wb_locked": self.wb_locked}

    def lock_wb(self):
        """Freeze the white balance the auto mode has settled on, and remember it for every later session."""
        if self.wb_locked:
            return
        start = time.ticks_ms()
        while time.ticks_ms() - start < 2000:
            self.cam.read()
        gains = self.wb()
        lock = read_json(LOCK, None) or dict(DEFAULT_LOCK)
        if not valid_wb(gains):
            # Some firmware reports [0,0,0,0] while auto white balance runs; locking that turns the picture green.
            # Keep auto white balance instead and remember not to retry this session.
            log("wb read invalid, keep auto", gains)
            self.wb_locked = True
            return
        if gains:
            self.cam.set_wb_gain(gains)
            lock["wb_gain"] = gains
            lock["wb_locked_at_ms"] = time.ticks_ms()
            os.makedirs(BASE, exist_ok=True)
            write_json(LOCK, lock)
            self.wb_locked = True
        for _ in range(5):
            self.cam.read()
        log("wb locked", gains)

    def snap(self, path):
        self.cam.read()                     # drop one buffered frame so the photo shows the current scene
        img = self.cam.read()
        img.save(path)
        return img


def preview(ui, img):
    return img if (ui.W, ui.H) == (CAM_W, CAM_H) else img.resize(ui.W, ui.H)


def home(ui, cam):
    b_light = (20, 70, ui.W - 40, 70)
    b_eval = (20, 160, ui.W - 40, 70)
    b_train = (20, 250, ui.W - 40, 70)
    b_exit = (ui.W - 120, ui.H - 60, 110, 50)
    plan_all = read_json(os.path.join(APP_DIR, "plan.json"), {})
    while not app.need_exit():
        img = preview(ui, cam.read())
        img.draw_rect(0, 0, ui.W, ui.H, image.COLOR_BLACK, -1)
        st = cam.state()
        ui.text(img, 20, 15, "清单拍照  曝光 %s 增益 %s  白平衡%s" % (
            st["exposure_read"], st["gain_read"], "已锁定" if st["wb_locked"] else "自动（进入会话时锁定）"),
            image.COLOR_YELLOW)
        for r, name, sess in ((b_eval, "评估集 eval_s03", "eval_s03"), (b_train, "训练集 train_s04", "train_s04")):
            done = len(done_set(sess))
            n = len(plan_all.get(sess, []))
            ui.button(img, r, "%s   已拍 %d / %d" % (name, done, n), image.COLOR_GREEN)
        ui.button(img, b_light, "灯光测试（每种打光拍一张）", image.COLOR_WHITE)
        ui.button(img, b_exit, "退出", image.COLOR_RED)
        ui.disp.show(img)
        t = ui.tap()
        if t:
            if hit(t[0], t[1], b_exit):
                return
            if hit(t[0], t[1], b_light):
                light_test(ui, cam)
            elif hit(t[0], t[1], b_eval):
                session(ui, cam, "eval_s03")
            elif hit(t[0], t[1], b_train):
                session(ui, cam, "train_s04")
        time.sleep_ms(20)


def done_set(name):
    d = os.path.join(BASE, name)
    if not os.path.isdir(d):
        return set()
    return {f for f in os.listdir(d) if f.startswith(name + "_") and f.endswith(".jpg")}


def light_test(ui, cam):
    out = os.path.join(BASE, "light_test")
    os.makedirs(out, exist_ok=True)
    meta_path = os.path.join(out, "light_test.json")
    meta = read_json(meta_path, {"photos": []})
    b_snap = (ui.W // 2 - 110, ui.H - 70, 220, 62)
    b_back = (ui.W - 110, 6, 104, 44)
    msg = "摆几块物块，换一种打光就拍一张"
    flash = 0
    while not app.need_exit():
        img = preview(ui, cam.read())
        t = ui.tap()
        if t and hit(t[0], t[1], b_back):
            return
        if t and hit(t[0], t[1], b_snap):
            n = len(meta["photos"]) + 1
            name = "light_%02d.jpg" % n
            try:
                cam.snap(os.path.join(out, name))
                meta["photos"].append(dict(file=name, ticks_ms=time.ticks_ms(), **cam.state()))
                write_json(meta_path, meta)
                msg = "已存 %s，换下一种打光" % name
                flash = 4
            except Exception as e:
                msg = "保存失败 %s" % e
                log(traceback.format_exc())
        if flash:
            img.draw_rect(0, 0, ui.W, ui.H, image.COLOR_WHITE, 8)
            flash -= 1
        ui.text(img, 8, 8, "灯光测试  已拍 %d 张" % len(meta["photos"]), image.COLOR_YELLOW)
        ui.text(img, 8, 40, msg, image.COLOR_YELLOW)
        ui.button(img, b_snap, "  拍照", image.COLOR_GREEN)
        ui.button(img, b_back, "返回", image.COLOR_RED)
        ui.disp.show(img)
        time.sleep_ms(10)


def session(ui, cam, name):
    plan = read_json(os.path.join(APP_DIR, "plan.json"), {})[name]
    out = os.path.join(BASE, name)
    os.makedirs(out, exist_ok=True)
    meta_path = os.path.join(out, "session.json")
    cam.lock_wb()
    st = cam.state()
    lock = read_json(LOCK, {})
    meta = read_json(meta_path, None) or {
        "session": name, "width": CAM_W, "height": CAM_H,
        "camera": {"exposure_set": lock.get("exposure"), "gain_set": lock.get("gain"),
                   "exposure_read": st["exposure_read"], "gain_read": st["gain_read"], "wb_gain": st["wb_gain"]},
        "requested": len(plan), "plan_source": "docs/拍摄清单/capture_plan_accept1.csv", "images": []}
    done = done_set(name)
    idx = next((i for i, p in enumerate(plan) if p["photo"] + ".jpg" not in done), len(plan) - 1)
    b_prev = (6, ui.H - 66, 110, 60)
    b_next = (122, ui.H - 66, 110, 60)
    b_snap = (ui.W - 230, ui.H - 66, 224, 60)
    b_back = (ui.W - 110, 6, 104, 44)
    msg = ""
    flash = 0
    while not app.need_exit():
        p = plan[idx]
        file = p["photo"] + ".jpg"
        img = preview(ui, cam.read())
        t = ui.tap()
        if t:
            if hit(t[0], t[1], b_back):
                return
            if hit(t[0], t[1], b_prev):
                idx = max(0, idx - 1)
                msg = ""
            elif hit(t[0], t[1], b_next):
                idx = min(len(plan) - 1, idx + 1)
                msg = ""
            elif hit(t[0], t[1], b_snap):
                try:
                    cam.snap(os.path.join(out, file))
                    meta["images"] = [r for r in meta["images"] if r["file"] != file]
                    meta["images"].append({"file": file, "ticks_ms": time.ticks_ms(), "scene": p["scene"],
                                           "blocks": p["blocks"], "exposure_read": cam.cam.exposure(),
                                           "gain_read": cam.cam.gain(), "wb_gain": cam.wb()})
                    meta["images"].sort(key=lambda r: r["file"])
                    write_json(meta_path, meta)
                    if hasattr(os, "sync"):
                        os.sync()
                    done.add(file)
                    msg = "已存 %s" % file
                    flash = 4
                    nxt = next((i for i in range(idx + 1, len(plan)) if plan[i]["photo"] + ".jpg" not in done), None)
                    if nxt is None:
                        msg = "已存 %s；这一组全部拍完" % file if len(done) >= len(plan) else msg
                    else:
                        idx = nxt
                except Exception as e:
                    msg = "保存失败 %s" % e
                    log(traceback.format_exc())
        p = plan[idx]
        shot = p["photo"] + ".jpg" in done
        if flash:
            img.draw_rect(0, 0, ui.W, ui.H, image.COLOR_WHITE, 8)
            flash -= 1
        panel_h = 34 + 26 * ((len(p["blocks"]) + 1) // 2 + 1)
        img.draw_rect(0, 0, ui.W, panel_h, image.COLOR_BLACK, -1)
        ui.text(img, 8, 6, "%s  第 %d / %d 张  已拍 %d  %s" % (
            name, idx + 1, len(plan), len(done), "【这张已拍，再拍会覆盖】" if shot else ""),
            image.COLOR_RED if shot else image.COLOR_YELLOW)
        ui.text(img, 8, 34, "场景：%s   共 %d 块" % (p["scene"], len(p["blocks"])), image.COLOR_WHITE)
        if not p["blocks"]:
            ui.text(img, 8, 60, "托盘清空，什么都不放", image.COLOR_GREEN)
        for k, b in enumerate(p["blocks"]):
            ui.text(img, 8 + (k % 2) * (ui.W // 2), 60 + 26 * (k // 2), "%d. %s" % (k + 1, b), image.COLOR_GREEN)
        if msg:
            ui.text(img, 250, ui.H - 100, msg, image.COLOR_YELLOW)
        ui.button(img, b_prev, "上一张", image.COLOR_WHITE)
        ui.button(img, b_next, "下一张", image.COLOR_WHITE)
        ui.button(img, b_snap, "  拍照", image.COLOR_GREEN)
        ui.button(img, b_back, "返回", image.COLOR_RED)
        ui.disp.show(img)
        time.sleep_ms(10)


def main():
    os.makedirs(BASE, exist_ok=True)
    ui = Ui()
    cam = Cam()
    log("start", "cn font" if ui.cn else "no cn font", ui.W, ui.H)
    home(ui, cam)
    log("exit")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log("fatal:\n" + traceback.format_exc())
