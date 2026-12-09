"""[claude] Shared local-3090 GPU queue, copied verbatim (functions up to run_queued) from
icml27-compositional-retrieval@28f63c56a190e983a9b4cffd0278f4e1a1b8b27f codex/retrieval3090/resources.py ([codex]).
Only change: the queue-state owner literal is "[claude]". Callers must pass lock_dir and cwd.
"""
from __future__ import annotations

import argparse
import ast
import csv
from datetime import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import stat
import struct
import subprocess
import time
from zoneinfo import ZoneInfo


REPO = Path(__file__).resolve().parents[2]
RUNS_ROOT = REPO / "dl/retrieval3090/runs"
EMBEDDINGS = tuple(f"{model}_{part}" for model in ("core_embed", "cs_clip")
                   for part in ("image", "full", "condition"))
CROSS_PARTS = ("cross_top50", "cross_rank51to200")
BLOCK = 1024 * 1024


def now():
    return datetime.now(ZoneInfo("Asia/Taipei")).isoformat()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(BLOCK), b""):
            digest.update(block)
    return digest.hexdigest()


def owned_regular(path, *, root=None):
    """Reject links, foreign files and traversal through symlink directories."""
    path = Path(path).absolute()
    if root is not None:
        root = Path(root).absolute()
        if not path.is_relative_to(root):
            raise ValueError("Path is outside the permitted cache directory")
        current = root
        for part in path.relative_to(root).parts[:-1]:
            current /= part
            info = current.lstat()
            if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid():
                raise ValueError(f"Unsafe or foreign cache directory: {current}")
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_nlink != 1:
        raise ValueError(f"Refusing a symlink, foreign file or multiply linked file: {path}")
    return info


def atomic_json(path, value):
    path = Path(path)
    if path.exists() or path.is_symlink():
        owned_regular(path)
    temporary = path.with_name(path.name + f".pending-{os.getpid()}")
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    try:
        with os.fdopen(descriptor, "w") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


class FileLock:
    def __init__(self, path, *, create=True):
        self.path, self.create, self.fd = Path(path), create, None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        flags = os.O_RDWR | os.O_NOFOLLOW | (os.O_CREAT if self.create else 0)
        self.fd = os.open(self.path, flags, 0o600)
        info = os.fstat(self.fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_nlink != 1:
            os.close(self.fd)
            self.fd = None
            raise ValueError("Unsafe advisory lock file")
        try:
            fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BaseException:
            os.close(self.fd)
            self.fd = None
            raise
        return self

    def __exit__(self, *_):
        if self.fd is not None:
            fcntl.flock(self.fd, fcntl.LOCK_UN)
            os.close(self.fd)
            self.fd = None


def parse_gpus(output):
    rows = []
    for row in csv.reader(output.splitlines()):
        if not row or all(not value.strip() for value in row):
            continue
        if len(row) != 4:
            raise ValueError("Unexpected nvidia-smi GPU columns")
        index, uuid, free, utilization = (value.strip() for value in row)
        record = {"index": int(index), "uuid": uuid, "free_mib": int(free), "utilization_percent": int(utilization)}
        if not re.fullmatch(r"GPU-[A-Za-z0-9-]+", uuid) or record["index"] < 0 or record["free_mib"] < 0:
            raise ValueError("Invalid GPU identity or memory report")
        if not 0 <= record["utilization_percent"] <= 100:
            raise ValueError("Invalid GPU utilization report")
        rows.append(record)
    if len({row["uuid"] for row in rows}) != len(rows) or len({row["index"] for row in rows}) != len(rows):
        raise ValueError("Duplicate GPU identities")
    return rows


def query_gpus():
    result = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,memory.free,utilization.gpu",
                             "--format=csv,noheader,nounits"],
                            check=True, capture_output=True, text=True, timeout=15)
    return parse_gpus(result.stdout)


def eligible_gpus(rows, *, gpus=None, min_free_mib=14336, max_utilization=20):
    return sorted((row for row in rows if (gpus is None or row["index"] in gpus)
                   and row["free_mib"] >= min_free_mib and row["utilization_percent"] <= max_utilization),
                  key=lambda row: (-row["free_mib"], row["utilization_percent"], row["index"]))


class QueueInterrupted(Exception):
    def __init__(self, signum):
        self.signum = signum


def stop_child(child):
    if child is None or child.poll() is not None:
        return
    try:
        os.killpg(child.pid, signal.SIGTERM)
        child.wait(timeout=10)
    except subprocess.TimeoutExpired:
        os.killpg(child.pid, signal.SIGKILL)
        child.wait()
    except ProcessLookupError:
        pass


def run_queued(command, queue_path, *, gpus=None, min_free_mib=14336, max_utilization=20,
               confirmation_seconds=5, retry_seconds=30, cwd=None, lock_dir=None,
               query=query_gpus, sleep=time.sleep, popen=subprocess.Popen, install_signals=True):
    if not command or any(not isinstance(arg, str) or "\0" in arg for arg in command):
        raise ValueError("A nonempty child argument vector is required")
    if min_free_mib <= 0 or not 0 <= max_utilization <= 100 or confirmation_seconds <= 0 or retry_seconds <= 0:
        raise ValueError("Invalid GPU queue thresholds or polling intervals")
    queue_path = Path(queue_path).absolute()
    if queue_path.is_symlink():
        raise ValueError("Queue state must not be a symlink")
    queue_path.parent.mkdir(parents=True, exist_ok=True)
    lock_dir = Path(lock_dir) if lock_dir else RUNS_ROOT / ".gpu-locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    cwd = str(Path(cwd or REPO).resolve())
    state = {"schema": 1, "owner": "[claude]", "queue_pid": os.getpid(), "child_pid": None,
             "command": list(command), "cwd": cwd, "created_at": now(), "status": "waiting",
             "selected_gpu": None, "min_free_mib": min_free_mib, "max_utilization_percent": max_utilization,
             "confirmation_seconds": confirmation_seconds, "retry_seconds": retry_seconds,
             "allowed_gpu_indices": sorted(gpus) if gpus is not None else None,
             "lock_scope": "Advisory local locks among cooperating jobs; other GPU users remain outside this lock"}
    previous, child, gpu_lock = {}, None, None

    def update(**details):
        state.update(details, updated_at=now())
        atomic_json(queue_path, state)

    def interrupted(signum, _frame):
        raise QueueInterrupted(signum)

    with FileLock(queue_path.with_name(queue_path.name + ".lock")):
        if install_signals:
            for signum in (signal.SIGINT, signal.SIGTERM):
                previous[signum] = signal.signal(signum, interrupted)
        try:
            update()
            prior_available = set()
            while True:
                try:
                    snapshot = query()
                    available = eligible_gpus(snapshot, gpus=gpus, min_free_mib=min_free_mib,
                                              max_utilization=max_utilization)
                    update(status="waiting", gpu_snapshot=snapshot, last_query_error=None,
                           consecutive_candidate_uuids=sorted(prior_available))
                except (OSError, ValueError, subprocess.SubprocessError) as error:
                    prior_available = set()
                    update(status="waiting", last_query_error=f"{type(error).__name__}: {error}")
                    sleep(retry_seconds)
                    continue
                for gpu in available:
                    if gpu["uuid"] not in prior_available:
                        continue
                    candidate_lock = FileLock(lock_dir / f"{gpu['uuid']}.lock")
                    try:
                        candidate_lock.__enter__()
                    except BlockingIOError:
                        continue
                    # Check again after taking the advisory lock before launching.
                    try:
                        current = eligible_gpus(query(), gpus=gpus, min_free_mib=min_free_mib,
                                                max_utilization=max_utilization)
                    except (OSError, ValueError, subprocess.SubprocessError) as error:
                        candidate_lock.__exit__(None, None, None)
                        update(last_query_error=f"{type(error).__name__}: {error}")
                        available = []
                        prior_available = set()
                        break
                    except BaseException:
                        candidate_lock.__exit__(None, None, None)
                        raise
                    selected = next((row for row in current if row["uuid"] == gpu["uuid"]), None)
                    if selected is None:
                        candidate_lock.__exit__(None, None, None)
                        available = [row for row in available if row["uuid"] != gpu["uuid"]]
                        continue
                    gpu_lock = candidate_lock
                    environment = os.environ.copy()
                    environment["CUDA_VISIBLE_DEVICES"] = selected["uuid"]
                    environment["TZ"] = "Asia/Taipei"
                    child = popen(list(command), cwd=cwd, env=environment, shell=False, start_new_session=True)
                    update(status="running", child_pid=child.pid, selected_gpu=selected, started_at=now())
                    returncode = child.wait()
                    update(status="completed" if returncode == 0 else "failed", returncode=returncode, finished_at=now())
                    return returncode
                current_available = {row["uuid"] for row in available}
                # Once confirmed but every lock is busy, wait the normal no-card interval.
                delay = confirmation_seconds if current_available - prior_available else retry_seconds
                prior_available = current_available
                update(next_check_seconds=delay)
                sleep(delay)
        except (QueueInterrupted, KeyboardInterrupt) as error:
            stop_child(child)
            signum = error.signum if isinstance(error, QueueInterrupted) else signal.SIGINT
            update(status="cancelled", finished_at=now(), returncode=128 + signum)
            return 128 + signum
        except BaseException as error:
            stop_child(child)
            update(status="failed", finished_at=now(), error=f"{type(error).__name__}: {error}")
            raise
        finally:
            if gpu_lock is not None:
                gpu_lock.__exit__(None, None, None)
            for signum, handler in previous.items():
                signal.signal(signum, handler)

