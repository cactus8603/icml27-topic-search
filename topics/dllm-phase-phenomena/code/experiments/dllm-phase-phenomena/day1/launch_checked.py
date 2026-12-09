"""[claude] launch.py with the primary run wrapped by run_checked.py (plumbing only; no experiment change).

Queue the day-1 jobs on the shared local 3090s, one backbone at a time (LLaDA, then
Dream), through the shared lock queue (gpu_queue.run_queued). Run detached:

  setsid nohup <env>/bin/python launch.py --models llada,dream > <out_root>/launch.log 2>&1 &

`--min-free-mib` = measured smoke peak + 2048 (PREREG). The queue sets CUDA_VISIBLE_DEVICES.
"""
import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from gpu_queue import run_queued  # noqa: E402

CFG = json.loads((HERE / "config.json").read_text())
LOCK_DIR = "/ssd4/cactus8603/icml/dl/retrieval3090/runs/.gpu-locks"
ENV_PY = "/ssd4/cactus8603/icml/envs/dllm-phase-phenomena/bin/python"
SMOKE_ROOT = "/ssd4/cactus8603/icml/dl/dllm-phase-phenomena/smoke"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="llada,dream")
    ap.add_argument("--min-free-mib", type=int, required=True)
    ap.add_argument("--max-utilization", type=int, default=20)
    args = ap.parse_args()
    out = Path(CFG["out_root"])
    Path(SMOKE_ROOT).mkdir(parents=True, exist_ok=True)
    (out / "queue").mkdir(parents=True, exist_ok=True)
    os.environ.update({"HF_HOME": "/ssd4/cactus8603/icml/hf_home",
                       "TMPDIR": "/ssd4/cactus8603/icml/hf_home/tmp",
                       "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                       "PYTHONUNBUFFERED": "1", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"})
    for m in args.models.split(","):
        log = out / f"run_{m}.log"
        smoke = SMOKE_ROOT
        run = HERE / "run_day1.py"
        check = HERE / "check_smoke.py"
        # In the same GPU lease: smoke on GSM8K train (8 items, separate output root), then the
        # primary run only if every smoke arm finished with status "ok".
        cmd = ["/bin/sh", "-c",
               f'"{ENV_PY}" "{run}" --model {m} --split train --n 8 --out-root "{smoke}" '
               f'>> "{smoke}/smoke_{m}.log" 2>&1 && "{ENV_PY}" "{check}" "{smoke}/{m}" '
               f'>> "{log}" 2>&1 && exec "{ENV_PY}" "{HERE / "run_checked.py"}" --model {m} >> "{log}" 2>&1']
        rc = run_queued(cmd, out / "queue" / f"{m}.json", min_free_mib=args.min_free_mib,
                        max_utilization=args.max_utilization, cwd=str(HERE), lock_dir=LOCK_DIR)
        print(json.dumps({"model": m, "returncode": rc}), flush=True)


if __name__ == "__main__":
    main()
