"""Run on MaixCAM 2 over SSH: stream photos to the computer for the live demo (vision/scripts/live_demo.py).

Usage: python3 live_stream.py EXPOSURE GAIN INTERVAL_SECONDS
Each photo is written to stdout as b"LVFR" + 4-byte big-endian length + JPEG bytes; messages go to stderr.
Exposure and gain are locked like session_capture.py, so frames match the training photos.
The photo is encoded with Image.save() exactly as the training photos were. The script stops by itself when
the computer closes the connection (the next write fails). The device screen belongs to the launcher, so this
script does not use the display; do not open the camera app on the device while it runs.
"""
import os
import struct
import sys

from maix import camera, time

MAGIC = b"LVFR"
exposure, gain, interval = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])
scratch = "/dev/shm" if os.path.isdir("/dev/shm") else "/tmp"
path = os.path.join(scratch, "sorting_live.jpg")
out = sys.stdout.buffer


def log(text):
    sys.stderr.write(text + "\n")
    sys.stderr.flush()


cam = camera.Camera(640, 480)
start = time.ticks_ms()
while time.ticks_ms() - start < 1500:      # let the sensor start before forcing manual exposure
    cam.read()
cam.exposure(exposure)
cam.gain(gain)
for _ in range(10):                         # let the new exposure take effect
    cam.read()
log(f"camera locked: exposure {cam.exposure()} gain {cam.gain()} interval {interval}s")

sent = 0
try:
    while True:
        begin = time.ticks_ms()
        cam.read()                          # drop one buffered frame so the photo shows the current scene
        cam.read().save(path)
        with open(path, "rb") as f:
            data = f.read()
        out.write(MAGIC + struct.pack(">I", len(data)) + data)
        out.flush()
        sent += 1
        if sent % 50 == 0:
            log(f"sent {sent} photos")
        wait = interval - (time.ticks_ms() - begin) / 1000
        if wait > 0:
            time.sleep_ms(int(wait * 1000))
except (BrokenPipeError, OSError):
    pass
finally:
    try:
        os.remove(path)
    except OSError:
        pass
log(f"stopped after {sent} photos")
