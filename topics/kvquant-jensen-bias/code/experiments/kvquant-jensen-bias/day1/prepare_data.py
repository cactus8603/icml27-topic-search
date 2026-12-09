"""[claude] Download pinned datasets/models (CPU only). Writes data/receipts.json with sizes and sha256."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "config.json").read_text())
OUT = Path(CFG["out_root"]) / "data"


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    receipts = {}
    for key, d in CFG["datasets"].items():
        p = hf_hub_download(d["repo"], d["file"], repo_type="dataset", revision=d["revision"],
                            local_dir=OUT / key)
        receipts[key] = {"path": p, "bytes": os.path.getsize(p), "sha256": sha256(p), **d}
        print(key, receipts[key]["bytes"], flush=True)
    if "--models" in sys.argv:
        for key, m in CFG["models"].items():
            p = snapshot_download(m["repo"], revision=m["revision"], allow_patterns=m["allow_patterns"])
            size = sum(f.stat().st_size for f in Path(p).rglob("*") if f.is_file())
            receipts["model:" + key] = {"path": p, "bytes": size, **m}
            print(key, size, flush=True)
    (OUT / "receipts.json").write_text(json.dumps(receipts, indent=2))


if __name__ == "__main__":
    main()
