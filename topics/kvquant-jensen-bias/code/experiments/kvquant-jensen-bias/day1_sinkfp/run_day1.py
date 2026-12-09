"""[claude] Day-1 measurement runner for kvquant-jensen-bias (one model per invocation, batch size 1).

SINK-FP ADDENDUM COPY of the frozen day1/ file (icml27-topic-search@1bf653b); see day1/PREREG_ADDENDUM_sinkfp.md.

Phases (in order): dev_tune -> diag -> ppl -> niah -> gsm8k. Each phase appends per-item rows to
<out>/<model>/<phase>.jsonl and skips rows already present (resumable). This script never prints
aggregate metrics; per-item rows are written to disk only.

Usage: python run_day1.py --model qwen [--smoke] [--phases dev_tune,diag,ppl,niah,gsm8k]
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import kvsim  # noqa: E402
from kvsim import STATE, QCfg, parse_cfg  # noqa: E402

CFG = json.loads((HERE / "config.json").read_text())
DATA = Path(CFG["out_root"]) / "data"
SEED = CFG["seed"]
DEV = os.environ.get("KVQ_DEVICE", "cuda")
TINY = os.environ.get("KVQ_TINY_MODEL")  # plumbing tests only: path to a tiny random model


def log(msg):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), msg, flush=True)


def ds_path(key):
    d = CFG["datasets"][key]
    return DATA / key / d["file"]


# ---------------------------------------------------------------- data
def wikitext_text(split_key):
    df = pd.read_parquet(ds_path(split_key))
    return "".join(df["text"].tolist())


def c4_text(min_chars):
    docs = []
    with gzip.open(ds_path("c4_valid0"), "rt") as f:
        for line in f:
            docs.append(json.loads(line)["text"])
    rng = random.Random(SEED)
    rng.shuffle(docs)
    out, n = [], 0
    for d in docs:
        out.append(d)
        n += len(d)
        if n >= min_chars:
            break
    return "\n\n".join(out)


def windows(tok, text, window, n, seed_offset):
    ids = tok(text, add_special_tokens=False)["input_ids"]
    total = len(ids) // window
    idx = list(range(total))
    random.Random(SEED + seed_offset).shuffle(idx)
    idx = sorted(idx[:n])
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
    # Each window: optional BOS + (window - len(bos)) tokens so the sequence length is exactly `window`.
    w = window - len(bos)
    return [(i, bos + ids[i * window: i * window + w]) for i in idx]


# ---------------------------------------------------------------- model
def load(model_key):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    kvsim.register()
    m = CFG["models"][model_key]
    tok = AutoTokenizer.from_pretrained(m["repo"], revision=m["revision"])
    if TINY:
        model = AutoModelForCausalLM.from_pretrained(TINY, torch_dtype=torch.float32, attn_implementation="kvsim")
    else:
        model = AutoModelForCausalLM.from_pretrained(m["repo"], revision=m["revision"], torch_dtype=torch.bfloat16,
                                                     attn_implementation="kvsim", device_map={"": 0})
    model.eval()
    return tok, model


@torch.no_grad()
def window_nll(model, ids):
    """Sum NLL and token count for one window under the current STATE (stores reset)."""
    STATE.stores = {}
    x = torch.tensor([ids], device=DEV)
    h = model.model(input_ids=x, use_cache=False).last_hidden_state[0]
    tot, cnt = 0.0, 0
    for a in range(0, h.shape[0] - 1, 1024):
        b = min(h.shape[0] - 1, a + 1024)
        logits = model.lm_head(h[a:b]).float()
        tot += torch.nn.functional.cross_entropy(logits, x[0, a + 1:b + 1], reduction="sum").item()
        cnt += b - a
    return tot, cnt


class Rows:
    def __init__(self, path):
        self.path = Path(path)
        self.done = set()
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                if line.strip():
                    self.done.add(json.loads(line)["key"])

    def has(self, key):
        return key in self.done

    def add(self, row):
        with self.path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        self.done.add(row["key"])


def tuned_values(out):
    p = out / "dev_tune.json"
    return json.loads(p.read_text()) if p.exists() else None


# ---------------------------------------------------------------- phases
def phase_dev_tune(tok, model, out, smoke):
    c = CFG["dev_tune"]
    rows = Rows(out / "dev_tune.jsonl")
    wins = windows(tok, wikitext_text("wikitext2_train"), c["window"], 1 if smoke else c["n_windows"], 1)
    base = c["base"]
    cands = [("offset", v) for v in c["offset_grid"]] + [("temp", v) for v in c["temp_grid"]]
    for wi, ids in wins:
        for kind, v in cands:
            key = f"{kind}={v}|w{wi}"
            if rows.has(key):
                continue
            cfg = parse_cfg(base)
            setattr(cfg, kind, v)
            STATE.reset(cfg, "sim")
            nll, n = window_nll(model, ids)
            rows.add({"key": key, "kind": kind, "value": v, "window": wi, "nll_sum": nll, "n_tok": n})
    # Select argmin of pooled dev NLL per kind (dev split only; this file is a tuning artifact, not a primary result).
    agg = {}
    for line in (out / "dev_tune.jsonl").read_text().splitlines():
        r = json.loads(line)
        k = (r["kind"], r["value"])
        s, n = agg.get(k, (0.0, 0))
        agg[k] = (s + r["nll_sum"], n + r["n_tok"])
    best = {}
    for kind in ("offset", "temp"):
        best[kind] = {base: min((v for (k, v) in agg if k == kind), key=lambda v: agg[(kind, v)][0] / agg[(kind, v)][1])}
    (out / "dev_tune.json").write_text(json.dumps(best, indent=2))
    log("dev_tune selected values written")


def phase_diag(tok, model, out, smoke):
    c = CFG["diag"]
    rows = Rows(out / "diag.jsonl")
    wins = windows(tok, wikitext_text("wikitext2_valid"), c["window"], 1 if smoke else c["n_windows"], 2)
    STATE.diag_cfgs = [parse_cfg(n) for n in c["cfgs"]]
    for wi, ids in wins:
        key = f"w{wi}"
        if rows.has(key):
            continue
        STATE.reset(QCfg(), "diag")
        STATE.diag_out = []
        window_nll(model, ids)
        rows.add({"key": key, "window": wi, "records": STATE.diag_out})
    STATE.diag_out = []


def phase_ppl(tok, model, out, smoke):
    c = CFG["ppl"]
    tuned = tuned_values(out)
    rows = Rows(out / "ppl.jsonl")
    nw, nc = (1, 1) if smoke else (c["n_windows_wikitext"], c["n_windows_c4"])
    sets = [("wikitext2", windows(tok, wikitext_text("wikitext2_test"), c["window"], nw, 3)),
            ("c4", windows(tok, c4_text(nc * c["window"] * 6), c["window"], nc, 4))]
    for name in c["conditions"]:
        if tuned is None and ("+offset" in name or "+temp" in name):
            continue
        cfg = parse_cfg(name, tuned)
        for ds, wins in sets:
            for wi, ids in wins:
                key = f"{name}|{ds}|w{wi}"
                if rows.has(key):
                    continue
                STATE.reset(cfg, "sim")
                t0 = time.time()
                nll, n = window_nll(model, ids)
                rows.add({"key": key, "cond": name, "dataset": ds, "window": wi, "nll_sum": nll, "n_tok": n,
                          "sec": time.time() - t0})
        log(f"ppl condition done: {name}")


# ---- NIAH (RULER-style multi-key, synthetic, seeded)
WORDS = ("amber basil cedar delta ember falcon garnet harbor indigo juniper kestrel lantern meadow nectar onyx "
         "pebble quartz raven saffron timber umber violet willow xenon yarrow zephyr anchor beacon cobalt drift").split()


def niah_items(tok, n, ctx_tokens, n_needles):
    rng = random.Random(SEED + 5)
    hay_ids = tok(wikitext_text("wikitext2_train"), add_special_tokens=False)["input_ids"]
    items = []
    for i in range(n):
        keys = rng.sample(WORDS, n_needles)
        keys = [f"{k}-{rng.randint(100, 999)}" for k in keys]
        vals = [str(rng.randint(1000000, 9999999)) for _ in keys]
        target = rng.randrange(n_needles)
        start = rng.randrange(0, len(hay_ids) - ctx_tokens - 1)
        hay = hay_ids[start:start + ctx_tokens]
        depths = sorted(rng.uniform(0.05, 0.95) for _ in keys)
        order = list(range(n_needles))
        rng.shuffle(order)
        pieces, last = [], 0
        for d, j in zip(depths, order):
            pos = int(d * len(hay))
            pieces.append(tok.decode(hay[last:pos]))
            pieces.append(f" One of the special magic numbers for {keys[j]} is: {vals[j]}. ")
            last = pos
        pieces.append(tok.decode(hay[last:]))
        context = "".join(pieces)
        question = (f"What is the special magic number for {keys[target]} mentioned in the provided text? "
                    f"Answer with the number only.")
        items.append({"id": i, "context": context, "question": question, "answer": vals[target],
                      "depth": depths[order.index(target)]})
    return items


def chat_split(tok, context, question):
    """Return (ctx_ids, tail_ids): the chat-formatted prompt split right after the context text."""
    marker = "⁣QSPLIT⁣"
    msgs = [{"role": "user", "content": "Below is a long text. Read it carefully.\n\n" + context + marker +
             "\n\n" + question}]
    s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    a, b = s.split(marker)
    ctx = tok(a, add_special_tokens=False)["input_ids"]
    tail = tok(b, add_special_tokens=False)["input_ids"]
    return ctx, tail


@torch.no_grad()
def prefill_fast(model, ids):
    from transformers import DynamicCache
    STATE.reset(QCfg(), "fast")
    cache = DynamicCache()
    x = torch.tensor([ids], device=DEV)
    model(input_ids=x, past_key_values=cache, use_cache=True, logits_to_keep=1)
    return cache


@torch.no_grad()
def continue_greedy(model, cache, ctx_len, tail_ids, cfg, max_new, stop_fn=None, eos_ids=()):
    """Crop cache to ctx_len, process tail under cfg (sim), then greedy-decode up to max_new tokens."""
    cache.crop(ctx_len)
    STATE.reset(cfg, "sim")
    x = torch.tensor([tail_ids], device=DEV)
    logits = model(input_ids=x, past_key_values=cache, use_cache=True, logits_to_keep=1).logits[0, -1]
    gen = []
    for _ in range(max_new):
        nxt = int(logits.argmax())
        if nxt in eos_ids:
            break
        gen.append(nxt)
        if stop_fn is not None and stop_fn(gen):
            break
        logits = model(input_ids=torch.tensor([[nxt]], device=DEV), past_key_values=cache,
                       use_cache=True).logits[0, -1]
    return gen


def eos_set(tok, model):
    e = model.generation_config.eos_token_id
    e = e if isinstance(e, list) else [e]
    return set(x for x in e + [tok.eos_token_id] if x is not None)


def phase_niah(tok, model, out, smoke):
    c = CFG["niah"]
    tuned = tuned_values(out)
    rows = Rows(out / "niah.jsonl")
    items = niah_items(tok, 2 if smoke else c["n_items"], 2000 if smoke else c["context_tokens"], c["n_needles"])
    conds = [n for n in c["conditions"] if tuned is not None or not ("+offset" in n or "+temp" in n)]
    eos = eos_set(tok, model)
    for it in items:
        todo = [n for n in conds if not rows.has(f"{n}|{it['id']}")]
        if not todo:
            continue
        ctx, tail = chat_split(tok, it["context"], it["question"])
        cache = prefill_fast(model, ctx)
        for name in todo:
            t0 = time.time()
            gen = continue_greedy(model, cache, len(ctx), tail, parse_cfg(name, tuned), c["max_new_tokens"],
                                  eos_ids=eos)
            text = tok.decode(gen, skip_special_tokens=True)
            rows.add({"key": f"{name}|{it['id']}", "cond": name, "item": it["id"], "answer": it["answer"],
                      "depth": it["depth"], "ctx_tokens": len(ctx), "output": text,
                      "correct": int(it["answer"] in re.findall(r"\d+", text)), "sec": time.time() - t0})
        del cache
        if DEV == "cuda":
            torch.cuda.empty_cache()


# ---- GSM8K (8-shot CoT, plain completion; shots from train with a fixed seed)
def gsm_answer(s):
    m = re.search(r"####\s*([-\d,\.]+)", s)
    if m:
        v = m.group(1)
    else:
        nums = re.findall(r"-?\d[\d,]*\.?\d*", s)
        if not nums:
            return None
        v = nums[-1]
    v = v.replace(",", "").rstrip(".")
    try:
        return float(v)
    except ValueError:
        return None


def phase_gsm8k(tok, model, out, smoke):
    c = CFG["gsm8k"]
    tuned = tuned_values(out)
    rows = Rows(out / "gsm8k.jsonl")
    train = pd.read_parquet(ds_path("gsm8k_train"))
    test = pd.read_parquet(ds_path("gsm8k_test"))
    rng = np.random.RandomState(SEED + 6)
    shots = train.iloc[rng.choice(len(train), c["n_shots"], replace=False)]
    items = test.iloc[np.sort(np.random.RandomState(SEED + 7).choice(len(test), 3 if smoke else c["n_items"],
                                                                      replace=False))]
    prefix = "".join(f"Question: {r.question}\nAnswer: {r.answer}\n\n" for r in shots.itertuples())
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
    pre_ids = bos + tok(prefix, add_special_tokens=False)["input_ids"]
    cache = prefill_fast(model, pre_ids)
    conds = [n for n in c["conditions"] if tuned is not None or not ("+offset" in n or "+temp" in n)]
    eos = eos_set(tok, model)

    def stop(gen):
        if len(gen) % 8:
            return False
        t = tok.decode(gen[-24:])
        return "\nQuestion:" in t or "\n\n\n" in t

    for r in items.itertuples():
        q_ids = tok(f"Question: {r.question}\nAnswer:", add_special_tokens=False)["input_ids"]
        gold = gsm_answer(r.answer)
        for name in conds:
            key = f"{name}|{r.Index}"
            if rows.has(key):
                continue
            t0 = time.time()
            gen = continue_greedy(model, cache, len(pre_ids), q_ids, parse_cfg(name, tuned), c["max_new_tokens"],
                                  stop_fn=stop, eos_ids=eos)
            text = tok.decode(gen, skip_special_tokens=True).split("\nQuestion:")[0]
            pred = gsm_answer(text)
            rows.add({"key": key, "cond": name, "item": int(r.Index), "gold": gold, "pred": pred,
                      "correct": int(pred is not None and gold is not None and abs(pred - gold) < 1e-6),
                      "n_gen": len(gen), "sec": time.time() - t0, "output": text})


@torch.no_grad()
def smoke_check(tok, model, out):
    """Code-correctness check (not a result): fp through the sim path must match the sdpa path."""
    ids = windows(tok, wikitext_text("wikitext2_valid"), 1024, 1, 99)[0][1]
    STATE.reset(QCfg(), "fast")
    a, n = window_nll(model, ids)
    STATE.reset(QCfg(), "sim")
    b, _ = window_nll(model, ids)
    # decode path: prefill fast then continue in sim with fp cfg must equal one-shot fast logits
    cache = prefill_fast(model, ids[:900])
    STATE.reset(QCfg(), "sim")
    l1 = model(input_ids=torch.tensor([ids[900:1000]], device=DEV), past_key_values=cache, use_cache=True,
               logits_to_keep=1).logits[0, -1].float()
    STATE.reset(QCfg(), "fast")
    l2 = model(input_ids=torch.tensor([ids[:1000]], device=DEV), use_cache=False, logits_to_keep=1).logits[0, -1].float()
    rec = {"nll_fast": a / n, "nll_sim_fp": b / n, "decode_logit_maxdiff": float((l1 - l2).abs().max()),
           "logit_scale": float(l2.abs().max())}
    (out / "smoke_check.json").write_text(json.dumps(rec, indent=2))
    ok = abs(rec["nll_fast"] - rec["nll_sim_fp"]) < 0.01 and rec["decode_logit_maxdiff"] < 0.05 * max(1.0, rec["logit_scale"])
    log(f"smoke_check ok={ok} {rec}")
    if not ok:
        raise SystemExit(3)


PHASES = {"dev_tune": phase_dev_tune, "diag": phase_diag, "ppl": phase_ppl, "niah": phase_niah, "gsm8k": phase_gsm8k}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(CFG["models"]))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--phases", default="diag,ppl,niah,gsm8k")
    ap.add_argument("--tag", default="day1_sinkfp")
    args = ap.parse_args()
    torch.manual_seed(SEED)
    out = Path(CFG["out_root"]) / (("smoke-" if args.smoke else "") + args.tag) / args.model
    out.mkdir(parents=True, exist_ok=True)
    tok, model = load(args.model)
    log(f"loaded {args.model}; out={out}")
    if args.smoke:
        smoke_check(tok, model, out)
    for ph in args.phases.split(","):
        t0 = time.time()
        cuda = DEV == "cuda"
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        PHASES[ph](tok, model, out, args.smoke)
        peak = torch.cuda.max_memory_allocated() / 2 ** 20 if cuda else -1.0
        with (out / "progress.jsonl").open("a") as f:
            f.write(json.dumps({"phase": ph, "sec": time.time() - t0, "peak_alloc_mib": peak,
                                "time": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")
        log(f"phase {ph} done in {time.time() - t0:.0f}s peak_alloc={peak:.0f}MiB")


if __name__ == "__main__":
    main()
