"""[claude] Frozen GSM8K test item order: rows sorted by SHA256(f"{seed}:{doc_id}"), doc_id = 0-based
parquet row. The first `n_items` of this order are the primary items (nested prefixes for smaller
arms). CPU only; writes items_gsm8k.json next to this file."""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "config.json").read_text())


def main():
    import pyarrow.parquet as pq
    spec = CFG["data"]["test"]
    path = Path(CFG["data_root"]) / spec["file"]
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == spec["sha256"], digest
    n_rows = pq.read_metadata(path).num_rows
    seed = CFG["item_seed"]
    order = sorted(range(n_rows), key=lambda i: hashlib.sha256(f"{seed}:{i}".encode()).hexdigest())
    out = {"seed": seed, "parquet_sha256": digest, "n_rows": n_rows,
           "doc_ids": order[:CFG["n_items"]]}
    (HERE / CFG["items_file"]).write_text(json.dumps(out) + "\n")
    print(n_rows, out["doc_ids"][:10])


if __name__ == "__main__":
    sys.exit(main())
