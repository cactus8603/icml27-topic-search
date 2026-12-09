"""[claude] Exit 0 iff every arm in <smoke_root>/<model>/arm_log.jsonl has status "ok" (and all
pre-registered arms are present). Prints only statuses, seconds and peak memory (no scores)."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "config.json").read_text())
root = Path(sys.argv[1])
rows = [json.loads(l) for l in (root / "arm_log.jsonl").read_text().splitlines() if l.strip()]
last = {r["arm"]: r for r in rows}
print(json.dumps({"smoke_check": {a: last.get(a) for a in CFG["arms"]}}), flush=True)
ok = all(a in last and last[a]["status"] == "ok" for a in CFG["arms"])
print("SMOKE_OK" if ok else "SMOKE_FAILED", flush=True)
sys.exit(0 if ok else 1)
