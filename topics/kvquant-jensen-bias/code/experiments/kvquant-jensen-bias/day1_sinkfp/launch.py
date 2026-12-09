"""[claude] Queue the day-1 runs through the shared local-3090 lock queue, one model at a time.

SINK-FP ADDENDUM COPY of the frozen day1/ file (icml27-topic-search@1bf653b); see day1/PREREG_ADDENDUM_sinkfp.md.

Uses run_queued from icml27-compositional-retrieval/codex/retrieval3090/resources.py (imported by path,
unmodified; its state records owner "[codex]" because that is hard-coded upstream).

python launch.py --tag day1_sinkfp --min-free-mib N [--smoke | --with-smoke] [--models qwen,mistral] [--phases ...]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "config.json").read_text())
RESOURCES = "/ssd4/cactus8603/icml27-repos/icml27-compositional-retrieval/codex/retrieval3090/resources.py"
LOCK_DIR = "/ssd4/cactus8603/icml/dl/retrieval3090/runs/.gpu-locks"
PY = "/ssd4/cactus8603/icml/envs/kvquant-jensen-bias/bin/python"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="day1_sinkfp")
    ap.add_argument("--min-free-mib", type=int, required=True)
    ap.add_argument("--smoke", action="store_true", help="smoke only")
    ap.add_argument("--with-smoke", action="store_true", help="smoke check, then the primary run, in one queued job")
    ap.add_argument("--models", default=",".join(CFG["model_order"]))
    ap.add_argument("--phases", default="diag,ppl,niah,gsm8k")
    args = ap.parse_args()
    spec = importlib.util.spec_from_file_location("resources3090", RESOURCES)
    res = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(res)
    os.environ.setdefault("HF_HOME", "/ssd4/cactus8603/icml/hf_home")
    os.environ.setdefault("TMPDIR", "/ssd4/cactus8603/icml/hf_home/tmp")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["PYTHONUNBUFFERED"] = "1"
    qdir = Path(CFG["out_root"]) / (("smoke-" if args.smoke else "") + args.tag)
    qdir.mkdir(parents=True, exist_ok=True)
    for mk in args.models.split(","):
        cmd = [PY, str(HERE / "run_day1.py"), "--model", mk, "--tag", args.tag, "--phases", args.phases]
        if args.smoke:
            cmd.append("--smoke")
        elif args.with_smoke:
            smoke = " ".join(cmd + ["--smoke"])
            cmd = ["bash", "-c", f"set -e; {smoke}; {' '.join(cmd)}"]
        rc = res.run_queued(cmd, qdir / f"queue-{mk}.json", min_free_mib=args.min_free_mib, max_utilization=20,
                            cwd=str(HERE), lock_dir=LOCK_DIR)
        print(f"{mk} returncode={rc}", flush=True)
        if rc != 0:
            sys.exit(rc)


if __name__ == "__main__":
    main()
