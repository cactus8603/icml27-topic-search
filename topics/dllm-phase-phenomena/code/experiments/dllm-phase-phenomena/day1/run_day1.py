"""[claude] dllm-phase-phenomena day-1 driver: one backbone, a list of decoding arms, GSM8K items.

Every arm writes, per item, one line of `items.jsonl` (ids, text, grade, NFE, timing) and one
trajectory file `traj/<doc_id>.pt`. Arms are resumable (items already in `items.jsonl` are skipped).
This script never prints accuracy or any other aggregate of the primary metrics; progress lines
show only counts, seconds and memory.

Arms (config.json "arms"):
  A     threshold sampler tau=0.9, block 32, batch 1 (C4 `generate`, CCTC mode "off", no CVEE)
  R     reference full decoding, block 32, one token per step (C4 `generate`, both gates off)
  B8    arm A's sampler on left-padded batches of 8 (our batched port; equivalence-gated)
  E     arm A with fp32 scaled-dot-product attention
  Arep  arm A repeated on the first `repeat_n` items (run-to-run determinism check)
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "config.json").read_text())
sys.path.insert(0, CFG["c4_root"])
sys.path.insert(0, str(HERE))

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch  # noqa: E402

from c4.cctc import CCTCConfig  # noqa: E402
from c4.decode import generate  # noqa: E402
from c4.cvee import decode_ids  # noqa: E402
from c4.grading import extract_answer, grade  # noqa: E402
from c4.tasks import COT_TEMPLATE, build_chat_prompt, _GSM8K_GT_RE  # noqa: E402

from decoding import (StepRecorder, batched_threshold_generate, fp32_attention,  # noqa: E402
                      model_forward, left_pad)


def deterministic_setup():
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_items(split, n, offset=0):
    """Items in the frozen order. split 'test' = the pre-registered selection; 'train' = smoke."""
    import pandas as pd
    spec = CFG["data"][split]
    path = Path(CFG["data_root"]) / spec["file"]
    digest = sha256_file(path)
    if digest != spec["sha256"]:
        raise SystemExit(f"data sha256 mismatch for {path}: {digest}")
    df = pd.read_parquet(path)
    if split == "test":
        order = json.loads((HERE / CFG["items_file"]).read_text())["doc_ids"]
    else:
        order = list(range(len(df)))
    out = []
    for doc_id in order[offset:offset + n]:
        row = df.iloc[doc_id]
        m = _GSM8K_GT_RE.search(row["answer"])
        out.append({"doc_id": int(doc_id),
                    "prompt_text": COT_TEMPLATE.format(question=row["question"]),
                    "gt": m.group(1).replace(",", "") if m else None})
    return out


def load_model(name):
    from transformers import AutoModel, AutoTokenizer
    spec = CFG["models"][name]
    tok = AutoTokenizer.from_pretrained(spec["hf_id"], revision=spec["revision"],
                                        trust_remote_code=True)
    model = AutoModel.from_pretrained(spec["hf_id"], revision=spec["revision"],
                                      trust_remote_code=True,
                                      torch_dtype=torch.bfloat16).to("cuda").eval()
    return model, tok


def done_ids(path):
    if not path.exists():
        return set()
    return {json.loads(l)["doc_id"] for l in path.read_text().splitlines() if l.strip()}


def append(path, rec):
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")
        f.flush()
        os.fsync(f.fileno())


def prompt_ids(tok, item):
    return torch.tensor(tok(build_chat_prompt(tok, item["prompt_text"]))["input_ids"],
                        dtype=torch.long)


def record_line(arm, item, gen_ids, tok, nfe, wall, extra=None):
    text = decode_ids(tok, gen_ids.numpy())
    rec = {"arm": arm, "doc_id": item["doc_id"], "gt": item["gt"],
           "pred": extract_answer("gsm8k", text), "correct": bool(grade("gsm8k", text, item["gt"])),
           "nfe": nfe, "wall_s": wall, "gen_ids": gen_ids.tolist(), "text": text}
    if extra:
        rec.update(extra)
    return rec


def run_single(arm, model, tok, name, items, outdir, *, block_length, tau, fp32attn=False):
    """Batch-1 arms through C4's own `generate`."""
    spec = CFG["models"][name]
    L = CFG["gen_length"]
    jl = outdir / "items.jsonl"
    (outdir / "traj").mkdir(parents=True, exist_ok=True)
    seen = done_ids(jl)
    cctc = None if tau is None else CCTCConfig(tau=tau, mode="off", final_block=True)
    ctx = fp32_attention() if fp32attn else _null()
    with ctx as calls:
        for k, item in enumerate(items):
            if item["doc_id"] in seen:
                continue
            prompt = prompt_ids(tok, item).to("cuda").unsqueeze(0)
            rec = StepRecorder(spec["mask_id"])
            torch.cuda.synchronize()
            t0 = time.time()
            res = generate(model, tok, prompt, gen_length=L, steps=CFG["steps"],
                           block_length=block_length, mask_id=spec["mask_id"],
                           logit_shift=(name == "dream"), cctc=cctc, cvee=None,
                           traj_recorder=rec)
            torch.cuda.synchronize()
            wall = time.time() - t0
            st = rec.stacked()
            # final buffer = last filled state; rebuild from the recorder's last step + commits
            final = _final_ids(model, tok, prompt, res, st, spec["mask_id"])
            torch.save({**st, "final": final.to(torch.int32), "prompt_len": prompt.shape[1],
                        "block_length": block_length},
                       outdir / "traj" / f"{item['doc_id']}.pt")
            line = record_line(arm, item, final, tok, res.steps, wall,
                               {"block_steps": list(res.block_steps),
                                "prompt_len": int(prompt.shape[1])})
            if decode_ids(tok, final.numpy()) != res.text:
                raise RuntimeError("final-buffer reconstruction disagrees with C4 text")
            if fp32attn and calls["n"] == 0:
                raise RuntimeError("fp32 attention patch never called: model bypasses F.sdpa")
            append(jl, line)
            if (k + 1) % 10 == 0:
                print(f"[{name}/{arm}] {k + 1}/{len(items)} last={wall:.1f}s "
                      f"peak={torch.cuda.max_memory_allocated() / 2**20:.0f}MiB", flush=True)


class _null:
    def __enter__(self):
        return {"n": 1}

    def __exit__(self, *a):
        return False


def _final_ids(model, tok, prompt, res, st, mask_id):
    """Final generation ids: last step's pre-commit state with its commits applied.

    C4's generate does not return ids, only text. Committed tokens are never changed, so the final
    buffer equals, per position, the x0 recorded at the step where the position was last masked."""
    masked = st["masked"]  # (T, L) bool, before commit
    x0 = st["x0"]
    T, L = masked.shape
    final = torch.full((L,), mask_id, dtype=torch.int64)
    for t in range(T):
        nxt = masked[t + 1] if t + 1 < T else torch.zeros(L, dtype=torch.bool)
        newly = masked[t] & ~nxt
        final[newly] = x0[t][newly].long()
    if (final == mask_id).any():
        # positions never committed: can only happen if decoding stopped early (it does not here)
        raise RuntimeError("uncommitted positions in final buffer")
    # positions unmasked from the start do not exist in the generation region
    return final


def run_batched(arm, model, tok, name, items, outdir, ref_dir, *, block_length, tau, batch):
    spec = CFG["models"][name]
    L = CFG["gen_length"]
    jl = outdir / "items.jsonl"
    (outdir / "traj").mkdir(parents=True, exist_ok=True)
    pad_id = spec["pad_id"]
    # Equivalence gate: our batched port at batch size 1 must reproduce arm A token for token.
    gate_path = outdir / "equivalence_gate.json"
    if not gate_path.exists():
        ref = {json.loads(l)["doc_id"]: json.loads(l)["gen_ids"]
               for l in (ref_dir / "items.jsonl").read_text().splitlines() if l.strip()}
        checked, mism = [], 0
        for item in items[:CFG["equivalence_n"]]:
            if item["doc_id"] not in ref:
                continue
            ids, nfe, _, _ = batched_threshold_generate(
                model, name, [prompt_ids(tok, item)], pad_id=pad_id, mask_id=spec["mask_id"],
                gen_length=L, steps=CFG["steps"], block_length=block_length, tau=tau,
                record=False)
            same = ids[0].tolist() == ref[item["doc_id"]]
            mism += (not same)
            checked.append({"doc_id": item["doc_id"], "identical": same})
        gate = {"checked": checked, "mismatches": mism, "pass": mism == 0 and len(checked) > 0}
        gate_path.write_text(json.dumps(gate, indent=1))
        if not gate["pass"]:
            raise RuntimeError(f"batched-port equivalence gate failed: {gate}")
    seen = done_ids(jl)
    diag_path = outdir / "diag_padding.jsonl"
    for b0 in range(0, len(items), batch):
        chunk = items[b0:b0 + batch]
        if all(it["doc_id"] in seen for it in chunk):
            continue
        prompts = [prompt_ids(tok, it) for it in chunk]
        diag_rows = []

        def diag_fn(x, attn, logits, pads, P):
            # Decompose the step-1 logit difference over block 0 of the generation region:
            # (alone, no pad) vs (alone, same left pad + mask) vs (this row inside the batch).
            for r, it in enumerate(chunk):
                pl = int(prompts[r].numel())
                xa = torch.full((1, pl + L), spec["mask_id"], dtype=torch.long, device="cuda")
                xa[0, :pl] = prompts[r].to("cuda")
                la = model_forward(model, xa, None, name)[0, pl:pl + block_length].float()
                # same pad count as in the batch
                pad = pads[r]
                xpp = torch.full((1, pad + pl + L), spec["mask_id"], dtype=torch.long,
                                 device="cuda")
                app = torch.ones_like(xpp)
                xpp[0, :pad] = pad_id
                app[0, :pad] = 0
                xpp[0, pad:pad + pl] = prompts[r].to("cuda")
                lp = model_forward(model, xpp, app if pad else None, name)[
                    0, pad + pl:pad + pl + block_length].float()
                lb = logits[r, P:P + block_length].float()
                diag_rows.append({
                    "doc_id": it["doc_id"], "pad": pad,
                    "maxabs_alone_vs_padded": float((la - lp).abs().max()),
                    "maxabs_padded_vs_batch": float((lp - lb).abs().max()),
                    "maxabs_alone_vs_batch": float((la - lb).abs().max()),
                    "argmax_diff_alone_vs_padded": int((la.argmax(-1) != lp.argmax(-1)).sum()),
                    "argmax_diff_padded_vs_batch": int((lp.argmax(-1) != lb.argmax(-1)).sum()),
                    "argmax_diff_alone_vs_batch": int((la.argmax(-1) != lb.argmax(-1)).sum())})

        torch.cuda.synchronize()
        t0 = time.time()
        ids, nfe, recs, pads = batched_threshold_generate(
            model, name, prompts, pad_id=pad_id, mask_id=spec["mask_id"], gen_length=L,
            steps=CFG["steps"], block_length=block_length, tau=tau, record=True, diag_fn=diag_fn)
        torch.cuda.synchronize()
        wall = time.time() - t0
        for r, it in enumerate(chunk):
            torch.save({**recs[r], "final": ids[r].to(torch.int32),
                        "prompt_len": int(prompts[r].numel()), "block_length": block_length,
                        "pad": pads[r], "batch_index": b0 // batch},
                       outdir / "traj" / f"{it['doc_id']}.pt")
            append(jl, record_line(arm, it, ids[r], tok, nfe[r], wall / len(chunk),
                                   {"pad": pads[r], "batch_index": b0 // batch,
                                    "batch_wall_s": wall, "prompt_len": int(prompts[r].numel())}))
        for d in diag_rows:
            append(diag_path, d)
        print(f"[{name}/{arm}] batch {b0 // batch + 1}/{(len(items) + batch - 1) // batch} "
              f"wall={wall:.1f}s peak={torch.cuda.max_memory_allocated() / 2**20:.0f}MiB",
              flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(CFG["models"]))
    ap.add_argument("--arms", default=",".join(CFG["arms"]))
    ap.add_argument("--split", default="test", choices=["test", "train"])
    ap.add_argument("--n", type=int, default=None, help="override item count (smoke only)")
    ap.add_argument("--out-root", default=CFG["out_root"])
    args = ap.parse_args()
    deterministic_setup()
    n_main = args.n if args.n is not None else CFG["n_items"]
    items = load_items(args.split, n_main)
    root = Path(args.out_root) / args.model
    root.mkdir(parents=True, exist_ok=True)
    t_load = time.time()
    model, tok = load_model(args.model)
    meta = {"model": args.model, "revision": CFG["models"][args.model]["revision"],
            "torch": torch.__version__, "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name(0), "load_s": time.time() - t_load,
            "split": args.split, "n_items": len(items),
            "cvd": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "deterministic": torch.are_deterministic_algorithms_enabled()}
    (root / f"run_meta_{int(time.time())}.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta), flush=True)
    for arm in args.arms.split(","):
        spec = CFG["arms"][arm]
        outdir = root / arm
        outdir.mkdir(parents=True, exist_ok=True)
        n_arm = min(len(items), spec.get("n", len(items)))
        arm_items = items[:n_arm]
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        print(f"[{args.model}/{arm}] start n={n_arm}", flush=True)
        try:
            if spec["kind"] == "single":
                run_single(arm, model, tok, args.model, arm_items, outdir,
                           block_length=spec["block_length"], tau=spec["tau"],
                           fp32attn=spec.get("fp32_attention", False))
            else:
                run_batched(arm, model, tok, args.model, arm_items, outdir,
                            root / spec["equivalence_ref"], block_length=spec["block_length"],
                            tau=spec["tau"], batch=spec["batch"])
            status = "ok"
        except RuntimeError as e:  # an automatic gate failed: record, skip this arm, continue
            status = f"gate_failed: {e}"
            print(f"[{args.model}/{arm}] {status}", flush=True)
        except Exception as e:  # any other failure: record with traceback, continue
            import traceback
            traceback.print_exc()
            status = f"error: {type(e).__name__}: {e}"
            print(f"[{args.model}/{arm}] {status}", flush=True)
            torch.cuda.empty_cache()
        info = {"arm": arm, "status": status, "seconds": time.time() - t0,
                "peak_mib": torch.cuda.max_memory_allocated() / 2**20}
        with open(root / "arm_log.jsonl", "a") as f:
            f.write(json.dumps(info) + "\n")
        print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
