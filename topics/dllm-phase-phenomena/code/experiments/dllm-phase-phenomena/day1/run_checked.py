"""[claude] Launch-time wrapper around the frozen run_day1.py (plumbing only; no experiment change).

run_day1.py records an arm that raised (e.g. CUDA OOM) as status "error: ..." in
<out_root>/<model>/arm_log.jsonl and still exits 0. This wrapper runs run_day1.py unchanged with the
same arguments, then scans only the arm_log lines appended by this run; if any arm has a status
starting with "error" it prints those lines (status/seconds/peak only, no scores) and exits 1, so the
queue state becomes 'failed'. run_day1.py is resumable per item, so re-running continues the arm.

python run_checked.py <run_day1.py args>
"""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "config.json").read_text())


def arg(name, default):
    a = sys.argv[1:]
    return a[a.index(name) + 1] if name in a else default


def main():
    log = Path(arg("--out-root", CFG["out_root"])) / arg("--model", "") / "arm_log.jsonl"
    before = len(log.read_text().splitlines()) if log.exists() else 0
    rc = subprocess.call([sys.executable, str(HERE / "run_day1.py")] + sys.argv[1:])
    lines = log.read_text().splitlines()[before:] if log.exists() else []
    bad = [l for l in lines if l.strip() and str(json.loads(l).get("status", "")).startswith("error")]
    for l in bad:
        print("[run_checked] ARM ERROR:", l, flush=True)
    if rc != 0:
        sys.exit(rc)
    if bad:
        sys.exit(1)


if __name__ == "__main__":
    main()
