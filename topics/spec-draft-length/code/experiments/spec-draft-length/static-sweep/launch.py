"""Run run_sweep.py through the shared local-3090 GPU lock queue (COORDINATION.md section 2.7-2.8).

Uses run_queued from icml27-compositional-retrieval@b9525b3 codex/retrieval3090/resources.py
(imported by path, unmodified). run_queued picks the GPU and sets CUDA_VISIBLE_DEVICES itself.
"""
import argparse, importlib.util, sys
from pathlib import Path

RESOURCES = "/ssd4/cactus8603/icml27-repos/icml27-compositional-retrieval/codex/retrieval3090/resources.py"
LOCK_DIR = "/ssd4/cactus8603/icml/dl/retrieval3090/runs/.gpu-locks"

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-free-mib", type=int, required=True)
    ap.add_argument("sweep_args", nargs=argparse.REMAINDER, help="args after -- go to run_sweep.py")
    a = ap.parse_args()
    spec = importlib.util.spec_from_file_location("resources3090", RESOURCES)
    res = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(res)
    here = Path(__file__).resolve().parent
    extra = a.sweep_args[1:] if a.sweep_args[:1] == ["--"] else a.sweep_args
    cmd = [sys.executable, "-I", str(here / "run_sweep.py"), "--out", a.out] + extra
    Path(a.out).mkdir(parents=True, exist_ok=True)
    rc = res.run_queued(cmd, Path(a.out) / "queue_state.json", min_free_mib=a.min_free_mib,
                        max_utilization=20, cwd=str(here), lock_dir=LOCK_DIR)
    sys.exit(rc)
