"""[claude] Queue the day-1 jobs on the shared local 3090s, one backbone at a time (LLaDA, then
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="llada,dream")
    ap.add_argument("--min-free-mib", type=int, required=True)
    ap.add_argument("--max-utilization", type=int, default=20)
    args = ap.parse_args()
    out = Path(CFG["out_root"])
    (out / "queue").mkdir(parents=True, exist_ok=True)
    os.environ.update({"HF_HOME": "/ssd4/cactus8603/icml/hf_home",
                       "TMPDIR": "/ssd4/cactus8603/icml/hf_home/tmp",
                       "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                       "PYTHONUNBUFFERED": "1", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"})
    for m in args.models.split(","):
        log = out / f"run_{m}.log"
        cmd = ["/bin/sh", "-c",
               f'exec "{ENV_PY}" "{HERE / "run_day1.py"}" --model {m} >> "{log}" 2>&1']
        rc = run_queued(cmd, out / "queue" / f"{m}.json", min_free_mib=args.min_free_mib,
                        max_utilization=args.max_utilization, cwd=str(HERE), lock_dir=LOCK_DIR)
        print(json.dumps({"model": m, "returncode": rc}), flush=True)


if __name__ == "__main__":
    main()
