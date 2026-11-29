#!/usr/bin/env python3
"""Live demo: MaixCAM 2 keeps taking photos, this computer recognises the blocks in the newest one.

    python vision/scripts/live_demo.py                      # camera over SSH alias "maixcam"
    python vision/scripts/live_demo.py --folder DIR         # replay saved photos (no camera needed)

The camera script (vision/maixcam/live_stream.py) is copied to the device and started over SSH; it streams
JPEG frames through the SSH connection, so no extra port is opened. Only the newest frame is recognised:
frames that arrive while the model is busy are skipped, so the page never falls behind the tray.
Default model: the newest draft model (runs/experiments/draft_boot_vN_train), whose hash is checked against
its train_complete.json. Draft models are labeling aids trained on reviewed real photos, not accepted models.
Page: http://127.0.0.1:8780/  ("保存这张" stores the frame and its result under runs/live_demo/).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import struct
import subprocess
import sys
import threading
import time
from collections import deque
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
import webbrowser

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
NAMES = ["cylinder", "cube", "cuboid", "tri_prism", "pent_prism", "hex_prism", "cone", "tetrahedron", "sphere"]
CHINESE = ["圆柱体", "正方体", "长方体", "三棱柱", "五棱柱", "六棱柱", "圆锥体", "四面体", "球体"]
MAGIC = b"LVFR"
MAX_FRAME = 4 * 1024 * 1024
CAMERA_SCRIPT = ROOT / "vision" / "maixcam" / "live_stream.py"
REMOTE_SCRIPT = "/root/sorting/tools/live_stream.py"
TEMPLATE = ROOT / "vision" / "templates" / "live_demo.html"
SAVE_ROOT = ROOT / "runs" / "live_demo"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
HISTORY = 30


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def latest_draft_model(root: Path = ROOT) -> Path:
    """The best.pt of the highest-numbered draft_boot_vN_train run that has one."""
    found = []
    for run in (root / "runs" / "experiments").glob("draft_boot_v*_train"):
        match = re.fullmatch(r"draft_boot_v(\d+)_train", run.name)
        weights = run / "train" / "weights" / "best.pt"
        if match and weights.is_file():
            found.append((int(match.group(1)), weights))
    if not found:
        raise FileNotFoundError("No runs/experiments/draft_boot_vN_train/train/weights/best.pt; pass --model")
    return max(found)[1]


def verify_checkpoint(weights: Path) -> str:
    """SHA-256 of the checkpoint; when its run recorded one (train_complete.json), it must match."""
    digest = sha256_file(weights)
    record = weights.parent.parent.parent / "train_complete.json"
    if weights.name == "best.pt" and record.is_file():
        expected = json.loads(record.read_text(encoding="utf-8")).get("best_sha256")
        if expected and expected != digest:
            raise ValueError(f"{weights} has SHA-256 {digest}, but {record} recorded {expected}")
    return digest


class FrameParser:
    """Split the camera byte stream into JPEG frames (MAGIC + big-endian length + bytes). Bytes before a
    MAGIC (e.g. a library message printed to stdout) are skipped; a bad length or non-JPEG body resyncs."""

    def __init__(self, max_frame: int = MAX_FRAME):
        self.buffer = bytearray()
        self.max_frame = max_frame
        self.skipped = 0

    def feed(self, data: bytes) -> list[bytes]:
        self.buffer += data
        frames = []
        while True:
            start = self.buffer.find(MAGIC)
            if start < 0:
                keep = len(MAGIC) - 1          # a MAGIC may be split across reads
                self.skipped += max(0, len(self.buffer) - keep)
                del self.buffer[:max(0, len(self.buffer) - keep)]
                return frames
            if start:
                self.skipped += start
                del self.buffer[:start]
            if len(self.buffer) < 8:
                return frames
            (length,) = struct.unpack(">I", self.buffer[4:8])
            if not 2 < length <= self.max_frame:
                self.skipped += 1
                del self.buffer[:1]
                continue
            if len(self.buffer) < 8 + length:
                return frames
            body = bytes(self.buffer[8:8 + length])
            if body[:2] != b"\xff\xd8":
                self.skipped += 1
                del self.buffer[:1]
                continue
            del self.buffer[:8 + length]
            frames.append(body)


class LatestFrame:
    """Holds only the newest frame; the recogniser waits for one newer than it last took."""

    def __init__(self):
        self.cond = threading.Condition()
        self.seq = 0
        self.data = None
        self.received_at = 0.0
        self.arrivals = deque(maxlen=20)

    def put(self, data: bytes) -> None:
        with self.cond:
            self.seq += 1
            self.data = data
            self.received_at = time.time()
            self.arrivals.append(self.received_at)
            self.cond.notify_all()

    def wait_newer(self, seq: int, timeout: float = 0.5):
        with self.cond:
            if self.seq <= seq:
                self.cond.wait(timeout)
            if self.seq <= seq:
                return None
            return self.seq, self.data, self.received_at

    def rate(self) -> float:
        with self.cond:
            if len(self.arrivals) < 2:
                return 0.0
            span = self.arrivals[-1] - self.arrivals[0]
            return (len(self.arrivals) - 1) / span if span > 0 else 0.0


def detections_from_result(result) -> list[dict]:
    """Ultralytics segmentation result -> [{class, chinese, confidence, box, polygons}], most confident first."""
    if result.boxes is None or len(result.boxes) == 0:
        return []
    polygons = result.masks.xy if result.masks is not None else [None] * len(result.boxes)
    out = []
    for cls, conf, box, poly in zip(result.boxes.cls.tolist(), result.boxes.conf.tolist(),
                                    result.boxes.xyxy.tolist(), polygons, strict=True):
        cls = int(cls)
        points = [] if poly is None or len(poly) < 3 else [[round(float(x), 1), round(float(y), 1)] for x, y in poly]
        out.append({"class": NAMES[cls], "chinese": CHINESE[cls], "confidence": round(float(conf), 3),
                    "box": [round(float(v), 1) for v in box], "polygon": points})
    out.sort(key=lambda d: -d["confidence"])
    return out


def summarize(detections: list[dict]) -> list[dict]:
    counts = {}
    for d in detections:
        counts[d["class"]] = counts.get(d["class"], 0) + 1
    return [{"class": n, "chinese": CHINESE[i], "count": counts[n]} for i, n in enumerate(NAMES) if n in counts]


class Recogniser:
    def __init__(self, weights: Path, confidence: float, imgsz: int):
        import torch
        from ultralytics import YOLO
        torch.set_num_threads(max(1, min(8, (os.cpu_count() or 4) - 1)))
        self.sha256 = verify_checkpoint(weights)
        self.model = YOLO(str(weights))
        if list(self.model.names.values()) != NAMES:
            raise ValueError(f"Checkpoint classes {list(self.model.names.values())} do not match {NAMES}")
        self.weights, self.confidence, self.imgsz = weights, confidence, imgsz
        self(Image.new("RGB", (640, 480)))    # warm up so the first real frame is not slow

    def __call__(self, image: Image.Image) -> list[dict]:
        bgr = np.asarray(image.convert("RGB"))[..., ::-1].copy()
        result = self.model.predict(source=bgr, conf=self.confidence, imgsz=self.imgsz, retina_masks=True,
                                    device="cpu", verbose=False)[0]
        return detections_from_result(result)


class Demo:
    def __init__(self, recogniser, source_name: str, model_label: str):
        self.recogniser = recogniser
        self.frames = LatestFrame()
        self.lock = threading.Lock()
        self.result = None                    # newest result, dict incl. "jpeg"
        self.history = {}                     # seq -> result, the last HISTORY results (page may lag or pause)
        self.source = {"name": source_name, "state": "starting", "messages": deque(maxlen=8)}
        self.model_label = model_label
        self.stop = threading.Event()
        self.skipped = 0
        self.recognised = 0

    def note(self, text: str, state: str | None = None) -> None:
        with self.lock:
            self.source["messages"].append(f"{datetime.now():%H:%M:%S} {text.strip()}"[:300])
            if state:
                self.source["state"] = state

    def recognise_forever(self) -> None:
        seen = 0
        while not self.stop.is_set():
            item = self.frames.wait_newer(seen)
            if item is None:
                continue
            seq, data, received_at = item
            self.skipped += max(0, seq - seen - 1) if seen else 0
            seen = seq
            try:
                image = Image.open(io.BytesIO(data))
                image.load()
                began = time.perf_counter()
                detections = self.recogniser(image)
                took = time.perf_counter() - began
            except Exception as exc:  # a corrupt frame must not stop the demo
                self.note(f"无法识别第 {seq} 张：{exc}")
                continue
            self.recognised += 1
            with self.lock:
                self.result = {"seq": seq, "jpeg": data, "width": image.width, "height": image.height,
                               "detections": detections, "summary": summarize(detections),
                               "inference_ms": round(took * 1000), "received_at": received_at,
                               "shown_at": time.time()}
                self.history[seq] = self.result
                for old in sorted(self.history)[:-HISTORY]:
                    del self.history[old]

    def get(self, seq: int | None) -> dict | None:
        with self.lock:
            return self.result if seq is None else self.history.get(seq)

    def state(self) -> dict:
        with self.lock:
            result = None if self.result is None else {k: v for k, v in self.result.items() if k != "jpeg"}
            source = {**self.source, "messages": list(self.source["messages"])}
        return {"result": result, "source": source, "camera_fps": round(self.frames.rate(), 2),
                "frames_received": self.frames.seq, "frames_recognised": self.recognised,
                "frames_skipped": self.skipped, "model": self.model_label, "now": time.time()}

    def save(self, seq: int | None = None) -> dict:
        """Store one recognised frame (the one on the page, or the newest) and its result."""
        result = self.get(seq)
        if result is None:
            raise ValueError("还没有识别结果" if seq is None else "这张已经太旧，不在缓存里了，请保存新的一张")
        folder = SAVE_ROOT / datetime.now().strftime("%Y-%m-%d")
        folder.mkdir(parents=True, exist_ok=True)
        stem = datetime.now().strftime("live_%H%M%S_%f")[:-3]
        (folder / f"{stem}.jpg").write_bytes(result["jpeg"])
        record = {k: v for k, v in result.items() if k != "jpeg"}
        record.update(image=f"{stem}.jpg", image_sha256=hashlib.sha256(result["jpeg"]).hexdigest(),
                      model=self.model_label, source=self.source["name"])
        with open(folder / f"{stem}.json", "w", encoding="utf-8", newline="\n") as f:
            json.dump(record, f, ensure_ascii=False, indent=1)
        return {"saved": (folder / f"{stem}.jpg").relative_to(ROOT).as_posix()}


def camera_source(demo: Demo, host: str, exposure: int, gain: int, interval: float, upload: bool) -> None:
    """Copy the camera script, start it over SSH and feed its frames; reconnect after a drop."""
    ssh = ["ssh", "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=5", "-o", "ServerAliveCountMax=3"]
    while not demo.stop.is_set():
        if upload:
            demo.note(f"复制相机脚本到 {host}", "connecting")
            copy = subprocess.run(["scp", "-q", "-o", "ConnectTimeout=10", str(CAMERA_SCRIPT), f"{host}:{REMOTE_SCRIPT}"],
                                  capture_output=True, text=True)
            if copy.returncode != 0:
                demo.note(f"连不上相机（{(copy.stderr or '').strip()[-160:]}），5 秒后重试", "disconnected")
                demo.stop.wait(5)
                continue
        demo.note("启动相机拍照", "connecting")
        proc = subprocess.Popen(ssh + [host, f"python3 {REMOTE_SCRIPT} {exposure} {gain} {interval}"],
                                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

        def read_errors():
            for line in proc.stderr:
                text = line.decode("utf-8", "replace").strip()
                if text and "post-quantum" not in text and "store now" not in text and "pq.html" not in text:
                    demo.note(text, "streaming" if text.startswith("camera locked") else None)

        threading.Thread(target=read_errors, daemon=True).start()
        parser = FrameParser()
        try:
            while not demo.stop.is_set():
                chunk = proc.stdout.read1(65536)
                if not chunk:
                    break
                for frame in parser.feed(chunk):
                    demo.frames.put(frame)
                    if demo.source["state"] != "streaming":
                        demo.note("开始接收照片", "streaming")
        finally:
            proc.kill()
            proc.wait()
        if not demo.stop.is_set():
            demo.note(f"相机连接断开（退出码 {proc.returncode}），5 秒后重连", "disconnected")
            demo.stop.wait(5)


def folder_source(demo: Demo, folder: Path, interval: float) -> None:
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if not files:
        demo.note(f"{folder} 里没有图片", "disconnected")
        return
    demo.note(f"回放 {len(files)} 张图片，每张 {interval} 秒", "streaming")
    while not demo.stop.is_set():
        for path in files:
            if demo.stop.is_set():
                return
            demo.frames.put(path.read_bytes())
            demo.stop.wait(interval)


def seq_param(query: str) -> int | None:
    value = parse_qs(query).get("seq", [None])[0]
    if value is None:
        return None
    if not value.isdigit():
        raise ValueError("seq must be a number")
    return int(value)


class Handler(BaseHTTPRequestHandler):
    demo: Demo
    page: bytes

    def log_message(self, *args):
        pass

    def reply(self, code: int, body: bytes, kind: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
            pass

    def do_GET(self):
        url = urlsplit(self.path)
        if url.path == "/":
            self.reply(200, self.page, "text/html; charset=utf-8")
        elif url.path == "/api/state":
            self.reply(200, json.dumps(self.demo.state(), ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8")
        elif url.path == "/frame.jpg":
            try:
                result = self.demo.get(seq_param(url.query))
            except ValueError:
                result = None
            if result is None:
                self.reply(404, b"no such frame", "text/plain")
            else:
                self.reply(200, result["jpeg"], "image/jpeg")
        else:
            self.reply(404, b"not found", "text/plain")

    def do_POST(self):
        url = urlsplit(self.path)
        if url.path != "/api/save":
            self.reply(404, b"not found", "text/plain")
            return
        try:
            body, code = self.demo.save(seq_param(url.query)), 200
        except ValueError as exc:
            body, code = {"error": str(exc)}, 409
        self.reply(code, json.dumps(body, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")


def main() -> None:
    for stream in (sys.stdout, sys.stderr):   # Chinese text must not crash a cp1252/GBK console
        stream.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, help="segmentation checkpoint (default: newest draft model)")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--host", default="maixcam", help="SSH alias of the camera")
    parser.add_argument("--exposure", type=int, default=9994)
    parser.add_argument("--gain", type=int, default=2688)
    parser.add_argument("--interval", type=float, default=0.3, help="seconds between photos")
    parser.add_argument("--no-upload", action="store_true", help="do not copy the camera script first")
    parser.add_argument("--folder", type=Path, help="replay photos from a folder instead of the camera")
    parser.add_argument("--port", type=int, default=8780)
    parser.add_argument("--open", action="store_true", help="open the page in the default browser")
    args = parser.parse_args()
    if not 0.05 <= args.interval <= 60:
        parser.error("--interval must be between 0.05 and 60 seconds")

    weights = (args.model or latest_draft_model()).resolve()
    print(f"loading {weights}", flush=True)
    recogniser = Recogniser(weights, args.conf, args.imgsz)
    try:
        shown = weights.relative_to(ROOT).as_posix()
    except ValueError:
        shown = str(weights)
    label = {"checkpoint": shown, "sha256": recogniser.sha256, "confidence": args.conf, "imgsz": args.imgsz,
             "draft": "draft_boot_v" in shown}
    source_name = f"folder {args.folder}" if args.folder else f"camera {args.host}"
    demo = Demo(recogniser, source_name, label)
    threading.Thread(target=demo.recognise_forever, daemon=True).start()
    if args.folder:
        target = threading.Thread(target=folder_source, args=(demo, args.folder, args.interval), daemon=True)
    else:
        target = threading.Thread(target=camera_source, daemon=True,
                                  args=(demo, args.host, args.exposure, args.gain, args.interval, not args.no_upload))
    target.start()

    Handler.demo = demo
    Handler.page = TEMPLATE.read_bytes()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    server.daemon_threads = True
    print(f"live demo: http://127.0.0.1:{args.port}/  (Ctrl+C to stop)", flush=True)
    if args.open:
        webbrowser.open(f"http://127.0.0.1:{args.port}/")
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        demo.stop.set()
        server.server_close()
        print("stopped", flush=True)


if __name__ == "__main__":
    sys.exit(main())
