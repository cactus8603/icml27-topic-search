"""[claude] Mechanical day-1 verdict for kvquant-jensen-bias. Run ONLY after independent code review.

SINK-FP ADDENDUM COPY of the frozen day1/ file (icml27-topic-search@1bf653b); see day1/PREREG_ADDENDUM_sinkfp.md.
The verdict printed here is the SUPPLEMENTARY sink-FP verdict; it is reported alongside, never instead of, day1/.

python analyze.py [--tag day1_sinkfp]  ->  <out_root>/<tag>/aggregate.json  (+ prints the verdict lines)
Rules are read from thresholds.json (frozen in PREREG.md).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "config.json").read_text())
TH = json.loads((HERE / "thresholds.json").read_text())


def read(p):
    p = Path(p)
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def endpoint_tables(d):
    """Return {endpoint: {cond: {unit_id: (num, den)}}}; metric = sum(num)/sum(den), higher is better."""
    t = {"ppl": {}, "niah": {}, "gsm8k": {}}
    for r in read(d / "ppl.jsonl"):
        t["ppl"].setdefault(r["cond"], {})[f'{r["dataset"]}|{r["window"]}'] = (-r["nll_sum"], r["n_tok"])
    for ep in ("niah", "gsm8k"):
        for r in read(d / f"{ep}.jsonl"):
            t[ep].setdefault(r["cond"], {})[r["item"]] = (100.0 * r["correct"], 1)
    return t


def metric(tab, cond, units):
    v = np.array([tab[cond][u] for u in units], dtype=float)
    return v[:, 0].sum() / v[:, 1].sum()


def closure_stats(tab, trip, ep, rng, nboot):
    need = [trip["int2"], trip["int4"], trip["corr"], "fp"]
    if any(c not in tab for c in need):
        return None
    units = sorted(set.intersection(*[set(tab[c]) for c in need]), key=str)
    if not units:
        return None
    m = {c: metric(tab, c, units) for c in need}
    gap4 = m[trip["int4"]] - m[trip["int2"]]
    gapfp = m["fp"] - m[trip["int2"]]
    res = {"n_units": len(units), "metric": m, "gap_int4_minus_int2": gap4, "gap_fp_minus_int2": gapfp,
           "closure_int4": (m[trip["corr"]] - m[trip["int2"]]) / gap4 if gap4 != 0 else None,
           "closure_fp": (m[trip["corr"]] - m[trip["int2"]]) / gapfp if gapfp != 0 else None}
    boots = []
    arr = {c: np.array([tab[c][u] for u in units], dtype=float) for c in need}
    for _ in range(nboot):
        idx = rng.integers(0, len(units), len(units))
        mm = {c: arr[c][idx, 0].sum() / arr[c][idx, 1].sum() for c in need}
        g = mm[trip["int4"]] - mm[trip["int2"]]
        if g != 0:
            boots.append((mm[trip["corr"]] - mm[trip["int2"]]) / g)
    if boots:
        res["closure_int4_ci95"] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    eps = TH["headroom_fp_gap"]["ppl_nats" if ep == "ppl" else "acc_points"]
    eps4 = TH["min_int4_gap_for_closure"]["ppl_nats" if ep == "ppl" else "acc_points"]
    res["headroom"] = bool(gapfp >= eps)
    res["eligible"] = bool(gapfp >= eps and gap4 >= eps4)
    return res


def phenomenon(d, cfg_name):
    rows = read(d / "diag.jsonl")
    per = {}
    for r in rows:
        for rec in r["records"]:
            if rec["cfg"] != cfg_name:
                continue
            for h, (dm, lo, lp) in enumerate(zip(rec["dmass_q"], rec["logZ_obs"], rec["logZ_pred"])):
                per.setdefault((rec["layer"], h), []).append((dm, lo, lp))
    if not per:
        return None
    a = np.array([np.mean(v, axis=0) for v in per.values()])
    frac = float((a[:, 0] > 0).mean())
    rho = float(spearmanr(a[:, 1], a[:, 2]).correlation)
    th = TH["phenomenon"]
    return {"n_layer_heads": len(per), "frac_heads_positive_dmass": frac, "spearman_logZ": rho,
            "pass": bool(frac >= th["min_frac_heads_positive_dmass"] and rho >= th["min_spearman_logZ_obs_vs_pred"]),
            "inconsistent": bool(frac < th["inconsistent_if_frac_positive_below"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="day1_sinkfp")
    args = ap.parse_args()
    root = Path(CFG["out_root"]) / args.tag
    rng = np.random.default_rng(TH["bootstrap"]["seed"])
    agg = {"models": {}}
    for mk in CFG["model_order"]:
        d = root / mk
        tabs = endpoint_tables(d)
        mres = {"primary": {}, "secondary": {}, "phenomenon": phenomenon(d, TH["phenomenon"]["diag_cfg"])}
        for ep in TH["endpoints"]:
            mres["primary"][ep] = closure_stats(tabs[ep], TH["primary"], ep, rng, TH["bootstrap"]["n"])
            for trip in TH["secondary_triplets"]:
                mres["secondary"][f"{ep}|{trip['int2']}"] = closure_stats(tabs[ep], trip, ep, rng, TH["bootstrap"]["n"])
            # descriptive: all condition metrics on common units
            if tabs[ep]:
                units = sorted(set.intersection(*[set(v) for v in tabs[ep].values()]), key=str)
                mres.setdefault("all_conditions", {})[ep] = {c: metric(tabs[ep], c, units) for c in tabs[ep]} if units else {}
        elig = [mres["primary"][ep]["closure_int4"] for ep in TH["endpoints"]
                if mres["primary"][ep] and mres["primary"][ep]["eligible"]]
        mres["signal_closure"] = float(np.median(elig)) if elig else None
        mres["has_headroom"] = bool(elig)
        agg["models"][mk] = mres
    ms = list(agg["models"].values())
    sig = TH["signal"]
    if not any(m["has_headroom"] for m in ms):
        verdict = "KILL (no headroom: INT2 within threshold of fp16 on every endpoint)"
    elif any(m["phenomenon"] is None or m["phenomenon"]["inconsistent"] for m in ms):
        verdict = "KILL (bias sign inconsistent)"
    elif max((m["signal_closure"] or -1e9) for m in ms) < sig["kill_if_max_model_closure_below"]:
        verdict = "KILL (closure below kill threshold on every model)"
    elif all(m["phenomenon"]["pass"] and m["signal_closure"] is not None and
             m["signal_closure"] >= sig["go_min_closure_each_model"] for m in ms):
        verdict = "GO"
    else:
        verdict = "GRAY (between thresholds; user decides)"
    agg["verdict"] = verdict
    agg["role"] = "SUPPLEMENTARY sink-FP addendum (PREREG_ADDENDUM_sinkfp.md); main verdict is day1/aggregate.json"
    (root / "aggregate.json").write_text(json.dumps(agg, indent=2, default=float))
    print("supplementary sink-FP verdict:", verdict)


if __name__ == "__main__":
    main()
