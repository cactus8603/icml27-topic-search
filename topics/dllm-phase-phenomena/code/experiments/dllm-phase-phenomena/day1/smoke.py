"""[claude] Pre-freeze smoke through the shared queue: GSM8K *train* first 8 items, every arm, both
backbones in one GPU lease. Reports only timing, memory and gate status (no scores are read)."""
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from gpu_queue import run_queued  # noqa: E402
from launch import ENV_PY, LOCK_DIR  # noqa: E402

OUT = Path("/ssd4/cactus8603/icml/dl/dllm-phase-phenomena/smoke")


def main():
    min_free = int(sys.argv[1]) if len(sys.argv) > 1 else 22528
    OUT.mkdir(parents=True, exist_ok=True)
    os.environ.update({"HF_HOME": "/ssd4/cactus8603/icml/hf_home",
                       "TMPDIR": "/ssd4/cactus8603/icml/hf_home/tmp",
                       "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                       "PYTHONUNBUFFERED": "1", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"})
    run = HERE / "run_day1.py"
    script = "; ".join(
        f'"{ENV_PY}" "{run}" --model {m} --split train --n 8 --out-root "{OUT}" >> "{OUT}/smoke_{m}.log" 2>&1'
        for m in ("llada", "dream"))
    rc = run_queued(["/bin/sh", "-c", script], OUT / "queue_smoke.json", min_free_mib=min_free,
                    cwd=str(HERE), lock_dir=LOCK_DIR)
    print(json.dumps({"returncode": rc}), flush=True)


if __name__ == "__main__":
    main()
