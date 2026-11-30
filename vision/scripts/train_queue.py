"""Train whenever the borrowed GPU laptop is plugged in (D-38).

The owner uses the machine at scattered times, so nobody schedules training by hand. A queue of experiment
configs lives in runs/queue/queue.json. Each `tick` makes one decision:

- the laptop is on battery, or runs/queue/PAUSE exists  -> stop our running job (it resumes later);
- our job is running                                     -> nothing to do;
- our job ended                                          -> mark it done (report.json written) or count a failure;
- the laptop is on mains power, no PAUSE, the GPU is free -> start the next pending config.
  "Free" means median utilisation below 40 % and at least 2.5 GB of GPU memory left.

Jobs run through run_experiment.py with --resume-partial, so a job stopped mid-training continues from its
last.pt (Ultralytics saves it every epoch, so at most one epoch is lost). Jobs are launched with
detached_job.py, so they survive the SSH session that registered them.

    python vision/scripts/train_queue.py add --config vision/configs/experiments/<name>.json
    python vision/scripts/train_queue.py status
    python vision/scripts/train_queue.py tick          # what the scheduled task runs every few minutes
    python vision/scripts/train_queue.py daemon        # same decision every --interval seconds, for testing
    python vision/scripts/train_queue.py retry --name <name>

vision/scripts/register_train_queue.ps1 registers the Windows scheduled task that runs `tick`.
Only processes started by this queue are ever stopped; another program using the GPU just makes it wait.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parents[1]
sys.path.insert(0, str(SCRIPTS))
import detached_job  # noqa: E402

MAX_FAILURES = 3
LOCK_STALE_SECONDS = 600
STALL_SECONDS = 1800          # a running job that writes nothing for 30 min is hung (an epoch here takes seconds)


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


# ----------------------------------------------------------------------------- machine state


def on_mains_power() -> bool:
    """True on AC power or when the state is unknown (desktops report no battery)."""
    if os.name == "nt":
        import ctypes

        class Status(ctypes.Structure):
            _fields_ = [("ACLineStatus", ctypes.c_ubyte), ("BatteryFlag", ctypes.c_ubyte),
                        ("BatteryLifePercent", ctypes.c_ubyte), ("SystemStatusFlag", ctypes.c_ubyte),
                        ("BatteryLifeTime", ctypes.c_ulong), ("BatteryFullLifeTime", ctypes.c_ulong)]

        status = Status()
        if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)):
            return True
        return status.ACLineStatus != 0          # 1 online, 0 offline, 255 unknown
    supplies = [p for p in Path("/sys/class/power_supply").glob("*") if (p / "online").exists()]
    return not supplies or any((p / "online").read_text().strip() == "1" for p in supplies)


BUSY_UTILIZATION = 40         # % GPU utilisation (median of a few samples) that means the owner is using it
MIN_FREE_MIB = 2500           # memory a YOLO11n-seg 640 batch-8 run needs with some margin


def parse_gpu(lines: list[str]) -> tuple[list[int], int]:
    """Parse `utilization.gpu,memory.used,memory.total` samples -> (utilisations, smallest free MiB)."""
    utilisations, free = [], None
    for line in lines:
        parts = [x.strip() for x in line.split(",")]
        if len(parts) != 3 or not all(x.isdigit() for x in parts):
            continue
        util, used, total = map(int, parts)
        utilisations.append(util)
        free = total - used if free is None else min(free, total - used)
    return utilisations, (free if free is not None else 0)


def gpu_busy(samples: int = 5) -> bool:
    """True when the owner is visibly using the GPU or too little memory is left for training.

    On a WDDM laptop every desktop program (dwm, browsers, chat apps) is listed as a GPU process, so the
    presence of processes says nothing; utilisation and free memory do.
    """
    lines = []
    for i in range(samples):
        try:
            result = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
                                     "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.TimeoutExpired):
            return False
        if result.returncode != 0:
            return False
        lines += result.stdout.strip().splitlines()[:1]
        if i + 1 < samples:
            time.sleep(1)
    utilisations, free = parse_gpu(lines)
    if not utilisations:
        return False
    median = sorted(utilisations)[len(utilisations) // 2]
    return median >= BUSY_UTILIZATION or free < MIN_FREE_MIB


MIN_HOST_FREE_MIB = 3000      # physical memory left; below this Windows runs out of commit and workers hang


def host_memory_low() -> bool:
    if os.name != "nt":
        return False
    import ctypes

    class MemoryStatus(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

    status = MemoryStatus()
    status.dwLength = ctypes.sizeof(MemoryStatus)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return False
    return status.ullAvailPhys / 2 ** 20 < MIN_HOST_FREE_MIB or status.ullAvailPageFile / 2 ** 20 < MIN_HOST_FREE_MIB


class Machine:
    """Everything tick() asks the outside world; tests replace it."""

    def __init__(self, root: Path):
        self.root = root

    def mains(self) -> bool:
        return on_mains_power()

    def gpu_busy(self) -> bool:
        return gpu_busy()

    def memory_low(self) -> bool:
        return host_memory_low()

    def paused(self) -> bool:
        return (self.root / "runs/queue/PAUSE").exists()

    def job_env(self) -> dict:
        """Base environment plus runs/queue/env.json, e.g. YOLO_CONFIG_DIR and TEMP on the training disk."""
        env = {"PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1"}
        extra = self.root / "runs/queue/env.json"
        if extra.exists():
            env.update({k: str(v) for k, v in json.loads(extra.read_text(encoding="utf-8")).items()})
        return env

    def start(self, job: str, config: str) -> dict:
        command = [sys.executable, str(SCRIPTS / "run_experiment.py"), "run", "--config", config, "--resume-partial"]
        return detached_job.start(job, command, self.job_env())

    def last_activity(self, job: str, config: str) -> float:
        """Newest modification time among the job log and the experiment's output files."""
        cfg = json.loads((self.root / config).read_text(encoding="utf-8"))
        paths = [detached_job.JOBS_DIR / job / "job.log", *(self.root / cfg["output"]).rglob("*")]
        return max((p.stat().st_mtime for p in paths if p.exists()), default=0.0)

    def running(self, job: str) -> bool:
        meta = detached_job.JOBS_DIR / job / "job.json"
        return meta.exists() and detached_job.alive(json.loads(meta.read_text(encoding="utf-8"))["pid"])

    def stop(self, job: str) -> dict:
        return detached_job.stop(job)

    def finished(self, config: str) -> bool:
        cfg = json.loads((self.root / config).read_text(encoding="utf-8"))
        return (self.root / cfg["output"] / "report.json").exists()


# ----------------------------------------------------------------------------- queue state


def queue_path(root: Path) -> Path:
    return root / "runs/queue/queue.json"


def load(root: Path) -> list[dict]:
    path = queue_path(root)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def save(root: Path, queue: list[dict]) -> None:
    path = queue_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(queue, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def event(entry: dict, what: str, **extra) -> None:
    entry.setdefault("history", []).append({"at": now(), "event": what, **extra})


def add(root: Path, config: str, name: str | None = None) -> dict:
    config_path = (root / config).resolve()
    if not config_path.is_file():
        raise FileNotFoundError(config)
    config = config_path.relative_to(root.resolve()).as_posix()
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    if "output" not in cfg:
        raise ValueError("experiment config has no output directory")
    name = name or cfg.get("name") or config_path.stem
    queue = load(root)
    if any(e["name"] == name for e in queue):
        raise ValueError(f"{name} is already queued")
    entry = {"name": name, "config": config, "state": "pending", "failures": 0}
    event(entry, "queued")
    queue.append(entry)
    save(root, queue)
    return entry


def cancel(root: Path, name: str) -> dict:
    """Take a job out of the queue for good (a replaced config); stop it first if it runs."""
    queue = load(root)
    entry = next(e for e in queue if e["name"] == name)
    entry["state"] = "cancelled"
    event(entry, "cancelled")
    save(root, queue)
    return entry


def retry(root: Path, name: str) -> dict:
    queue = load(root)
    entry = next(e for e in queue if e["name"] == name)
    entry.update(state="pending", failures=0)
    event(entry, "retry")
    save(root, queue)
    return entry


def job_name(entry: dict) -> str:
    return "queue_" + entry["name"]


# ----------------------------------------------------------------------------- decision


def tick(root: Path, machine: Machine) -> dict:
    queue = load(root)
    running = [e for e in queue if e["state"] == "running"]
    mains, paused = machine.mains(), machine.paused()
    decision = {"at": now(), "mains": mains, "paused": paused, "action": "idle"}
    for entry in running:
        if machine.running(job_name(entry)):
            if not mains or paused:
                machine.stop(job_name(entry))
                entry["state"] = "pending"
                event(entry, "stopped", reason="on_battery" if not mains else "pause_file")
                decision.update(action="stopped", job=entry["name"])
            elif time.time() - machine.last_activity(job_name(entry), entry["config"]) > STALL_SECONDS:
                machine.stop(job_name(entry))
                entry["failures"] += 1
                entry["state"] = "failed" if entry["failures"] >= MAX_FAILURES else "pending"
                event(entry, "stalled", failures=entry["failures"])
                decision.update(action="stalled", job=entry["name"], state=entry["state"])
            else:
                decision.update(action="running", job=entry["name"])
            continue
        if machine.finished(entry["config"]):
            entry["state"] = "done"
            event(entry, "done")
            decision.update(action="done", job=entry["name"])
        else:
            entry["failures"] += 1
            entry["state"] = "failed" if entry["failures"] >= MAX_FAILURES else "pending"
            event(entry, "exited_without_report", failures=entry["failures"])
            decision.update(action="exited", job=entry["name"], state=entry["state"])
    if not any(e["state"] == "running" for e in queue) and mains and not paused:
        pending = [e for e in queue if e["state"] == "pending"]
        if pending and machine.gpu_busy():
            decision.update(action="gpu_busy")
        elif pending and machine.memory_low():
            decision.update(action="host_memory_low")
        elif pending:
            entry = pending[0]
            machine.start(job_name(entry), entry["config"])
            entry["state"] = "running"
            event(entry, "started")
            decision.update(action="started", job=entry["name"])
    save(root, queue)
    log = root / "runs/queue/ticks.log"
    with log.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(decision, ensure_ascii=False) + "\n")
    return decision


def locked_tick(root: Path, machine: Machine) -> dict:
    lock = root / "runs/queue/tick.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    if lock.exists() and time.time() - lock.stat().st_mtime > LOCK_STALE_SECONDS:
        lock.unlink()
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return {"at": now(), "action": "skipped_locked"}
    try:
        os.write(fd, str(os.getpid()).encode())
        return tick(root, machine)
    finally:
        os.close(fd)
        lock.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="action", required=True)
    a = commands.add_parser("add")
    a.add_argument("--config", required=True)
    a.add_argument("--name")
    r = commands.add_parser("retry")
    r.add_argument("--name", required=True)
    c = commands.add_parser("cancel")
    c.add_argument("--name", required=True)
    commands.add_parser("status")
    commands.add_parser("tick")
    d = commands.add_parser("daemon")
    d.add_argument("--interval", type=int, default=60)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    machine = Machine(ROOT)
    if args.action == "add":
        result = add(ROOT, args.config, args.name)
    elif args.action == "retry":
        result = retry(ROOT, args.name)
    elif args.action == "cancel":
        job = "queue_" + args.name
        if machine.running(job):
            machine.stop(job)
        result = cancel(ROOT, args.name)
    elif args.action == "status":
        result = {"mains": machine.mains(), "paused": machine.paused(),
                  "queue": [{k: e[k] for k in ("name", "state", "failures")} | {"last": e["history"][-1]}
                            for e in load(ROOT)]}
    elif args.action == "tick":
        result = locked_tick(ROOT, machine)
    else:
        while True:
            print(json.dumps(locked_tick(ROOT, machine), ensure_ascii=False), flush=True)
            time.sleep(args.interval)
    print(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
