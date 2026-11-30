"""Run a long job on the borrowed Windows GPU machine so that it survives an SSH disconnect.

Windows OpenSSH puts every process of a session in a job object that is closed (and its processes killed)
when the connection drops; Start-Process does not escape it. This launcher starts the job with
CREATE_BREAKAWAY_FROM_JOB | DETACHED_PROCESS, writes everything to a log file and records the job in
JOBS_DIR/<name>/job.json, so a later SSH session can check or stop it.

    python vision/scripts/detached_job.py start --name render_v1 -- python.exe script.py args...
    python vision/scripts/detached_job.py status --name render_v1 [--tail 5]
    python vision/scripts/detached_job.py stop --name render_v1

A job directory is never reused while its process is alive. Only processes started by this tool (by the
recorded PID and its children) are stopped.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
JOBS_DIR = ROOT / "jobs"
CREATE_BREAKAWAY_FROM_JOB = 0x01000000
DETACHED_PROCESS = 0x00000008
CREATE_NEW_PROCESS_GROUP = 0x00000200


def alive(pid: int) -> bool:
    if os.name != "nt":
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False
    # tasklist is denied to the restricted account on the GPU machine; query the process handle directly.
    import ctypes
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.OpenProcess(0x1000, False, pid)   # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return False
    try:
        code = ctypes.c_ulong()
        if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
            return False
        return code.value == 259                          # STILL_ACTIVE
    finally:
        kernel32.CloseHandle(handle)


def start(name: str, command: list[str], env: dict[str, str]) -> dict:
    job_dir = JOBS_DIR / name
    meta_path = job_dir / "job.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if alive(meta["pid"]):
            raise RuntimeError(f"Job {name} is still running (pid {meta['pid']})")
    job_dir.mkdir(parents=True, exist_ok=True)
    log_path = job_dir / "job.log"
    child_env = {**os.environ, **env}
    flags = CREATE_BREAKAWAY_FROM_JOB | DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
    with log_path.open("ab") as log:
        log.write(f"\n=== start {datetime.now(timezone.utc).isoformat()} {command}\n".encode("utf-8"))
        log.flush()
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                   cwd=str(ROOT), env=child_env, creationflags=flags, close_fds=True)
    meta = {"name": name, "pid": process.pid, "command": command, "env": env, "cwd": str(ROOT),
            "log": str(log_path), "started_at": datetime.now(timezone.utc).isoformat(), "detached": os.name == "nt"}
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    return meta


def status(name: str, tail: int = 5) -> dict:
    meta = json.loads((JOBS_DIR / name / "job.json").read_text(encoding="utf-8"))
    lines = Path(meta["log"]).read_text(encoding="utf-8", errors="replace").splitlines()
    return {"name": name, "pid": meta["pid"], "running": alive(meta["pid"]), "started_at": meta["started_at"],
            "tail": lines[-tail:]}


def stop(name: str) -> dict:
    meta = json.loads((JOBS_DIR / name / "job.json").read_text(encoding="utf-8"))
    if not alive(meta["pid"]):
        return {"name": name, "pid": meta["pid"], "stopped": False, "reason": "not running"}
    # taskkill prints in the console code page (GBK on Chinese Windows), not UTF-8.
    result = subprocess.run(["taskkill", "/PID", str(meta["pid"]), "/T", "/F"], capture_output=True)
    output = (result.stdout or b"").decode("utf-8", errors="replace").strip()
    return {"name": name, "pid": meta["pid"], "stopped": result.returncode == 0, "output": output}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="action", required=True)
    s = commands.add_parser("start")
    s.add_argument("--name", required=True)
    s.add_argument("--env", action="append", default=[], help="KEY=VALUE for the job, repeatable")
    s.add_argument("command", nargs=argparse.REMAINDER)
    q = commands.add_parser("status")
    q.add_argument("--name", required=True)
    q.add_argument("--tail", type=int, default=5)
    k = commands.add_parser("stop")
    k.add_argument("--name", required=True)
    args = parser.parse_args()
    if args.action == "start":
        command = args.command[1:] if args.command[:1] == ["--"] else args.command
        if not command:
            parser.error("give the command after --")
        env = dict(item.split("=", 1) for item in args.env)
        result = start(args.name, command, env)
    elif args.action == "status":
        result = status(args.name, args.tail)
    else:
        result = stop(args.name)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # job logs contain progress-bar glyphs
    print(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
