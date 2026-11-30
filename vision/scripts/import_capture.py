"""Pull plan_capture photos from MaixCAM 2 into dataset/raw_sessions and write the session manifest (D-39).

    python vision/scripts/import_capture.py --host maixcam            # every session found on the camera
    python vision/scripts/import_capture.py --host maixcam --dry-run

Copies /root/sorting/capture/<session>/ (eval_s03, train_s04, light_test) with scp into
dataset/raw_sessions/<session>/ and writes dataset/raw_sessions/<session>.manifest.json: one row per photo with
its SHA-256, plus the camera lock and the capture plan entry. A photo retaken on the camera replaces the local
copy and is marked "retaken" in the manifest. Safe to run repeatedly; it exits quietly when the camera is offline.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "dataset" / "raw_sessions"
REMOTE = "/root/sorting/capture"
SESSIONS = {"eval_s03": "tray_small_v1", "train_s04": "tray_small_v1", "light_test": "light_test"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pull(host: str, session: str, dest: Path, timeout: int) -> bool:
    probe = subprocess.run(["ssh", "-o", f"ConnectTimeout={timeout}", "-o", "BatchMode=yes", host,
                            f"test -d {REMOTE}/{session}"], capture_output=True)
    if probe.returncode != 0:
        return False
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run(["scp", "-q", "-p", "-o", f"ConnectTimeout={timeout}", "-r", f"{host}:{REMOTE}/{session}/.",
                    str(dest)], check=True)
    return True


def merge(session: str, staged: Path, raw: Path = RAW) -> dict:
    """Move staged photos into raw/<session>/ and rewrite the manifest; returns a summary."""
    out = raw / session
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = raw / f"{session}.manifest.json"
    old = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    rows = {r["file"]: r for r in old.get("images", [])}
    meta_name = "light_test.json" if session == "light_test" else "session.json"
    meta = {}
    if (staged / meta_name).exists():
        meta = json.loads((staged / meta_name).read_text(encoding="utf-8"))
        shutil.copy2(staged / meta_name, out / meta_name)
    info = {r["file"]: r for r in meta.get("images", meta.get("photos", []))}
    added = retaken = 0
    for photo in sorted(staged.glob("*.jpg")):
        digest = sha256(photo)
        row = rows.get(photo.name)
        if row and row["sha256"] == digest:
            continue
        shutil.copy2(photo, out / photo.name)
        new = {"file": photo.name, "sha256": digest, **{k: v for k, v in info.get(photo.name, {}).items() if k != "file"}}
        if row:
            new["retaken"] = True
            retaken += 1
        else:
            added += 1
        rows[photo.name] = new
    manifest = {"session": session, "group": SESSIONS.get(session, session), "width": meta.get("width", 640),
                "height": meta.get("height", 480), "camera": meta.get("camera"), "source": f"{REMOTE}/{session}",
                "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "images": [rows[k] for k in sorted(rows)]}
    tmp = manifest_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    tmp.replace(manifest_path)
    return {"session": session, "photos": len(rows), "added": added, "retaken": retaken}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="maixcam")
    p.add_argument("--timeout", type=int, default=8)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    for session in SESSIONS:
        with tempfile.TemporaryDirectory() as tmp:
            try:
                ok = pull(args.host, session, Path(tmp), args.timeout)
            except subprocess.CalledProcessError as e:
                print(json.dumps({"session": session, "error": f"scp failed: {e}"}, ensure_ascii=False))
                continue
            if not ok:
                print(json.dumps({"session": session, "status": "not on camera or camera offline"}, ensure_ascii=False))
                continue
            if args.dry_run:
                print(json.dumps({"session": session, "on_camera": len(list(Path(tmp).glob('*.jpg')))}))
                continue
            print(json.dumps(merge(session, Path(tmp)), ensure_ascii=False))


if __name__ == "__main__":
    main()
