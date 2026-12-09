"""[claude] Pre-registered analysis for the dllm-phase-phenomena day-1 measurement (PREREG.md).

Run ONLY after the independent code review (COORDINATION section 2.4 / 3). Writes
<out_root>/verdict_day1.json and prints it. Mechanical: thresholds come from config.json.

P1 (block-phase weak spots), per backbone, arm A (threshold tau=0.9, block 32) against arm R
(reference full decoding, block 32), on the content region (positions before R's first end token):
  * first-divergence block b*: first block whose content tokens differ between A and R;
  * origin step t*: earliest A step in b* that commits a content position whose token differs from
    R's final token; origin commits = those mismatching commits at t*;
  * at-risk commits: A's content commits in blocks < b* and in b* at steps <= t*
    (all content commits if the item never diverges);
  * phase bin = (position mod B) // (B / bins); hazard_q = origins_q / at_risk_q (pooled);
  * primary statistic: max_q hazard / min_q hazard (bins fixed on the point estimate), item
    bootstrap 95% CI of that same pair's ratio; also the pre-specified Q4/Q1 (tail/head) ratio.
P2 (batch / precision invariance), per backbone: A vs B8 and A vs E on the same items;
  accuracy difference (points) and answer-flip rate (extracted answer differs); Arep vs A gives the
  run-to-run baseline under the deterministic settings.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "config.json").read_text())
AN = CFG["analysis"]
CONNECTIVES = {"so", "but", "therefore", "thus", "then", "wait", "because", "since", "now",
               "first", "next", "finally", "and", "hence", "however", "if", "after", "total"}


def load_arm(root, arm):
    jl = root / arm / "items.jsonl"
    if not jl.exists():
        return None
    rows = {}
    for line in jl.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            rows[r["doc_id"]] = r
    return rows


def load_traj(root, arm, doc_id):
    return torch.load(root / arm / "traj" / f"{doc_id}.pt")


def commits_of(tr):
    """List of (step_index, position, token, conf, width) for every commit in a trajectory."""
    masked, x0, conf = tr["masked"], tr["x0"], tr["conf"].float()
    T, L = masked.shape
    out = []
    for t in range(T):
        nxt = masked[t + 1] if t + 1 < T else torch.zeros(L, dtype=torch.bool)
        pos = torch.nonzero(masked[t] & ~nxt).flatten().tolist()
        for p in pos:
            out.append((t, p, int(x0[t, p]), float(conf[t, p]), len(pos)))
    return out


def content_len(final_ids, end_ids):
    for i, v in enumerate(final_ids):
        if v in end_ids:
            return i
    return len(final_ids)


def token_category(tok, tid):
    s = tok.decode([tid]) if tok is not None else ""
    t = s.strip().lower()
    if t == "" or re.fullmatch(r"[\s\W_]*", t) and not re.search(r"[0-9+\-*/=$%]", t):
        return "format"
    if re.fullmatch(r"[\s$]*[-+*/=x×÷%$.,0-9]+[\s.,]*", t) or re.search(r"[0-9]", t):
        return "numeric_op"
    if t.strip(".,:;") in CONNECTIVES:
        return "connective"
    return "other"


def p1_item(trA, finR, end_ids, B, bins, tok, tau):
    """At-risk commits and origin commits for one item. Returns list of dicts."""
    finA = trA["final"].tolist()
    C = content_len(finR, end_ids)
    diff = [p for p in range(C) if finA[p] != finR[p]]
    bstar = (min(diff) // B) if diff else None
    cm = commits_of(trA)
    tstar = None
    if bstar is not None:
        cand = [t for (t, p, v, c, w) in cm if p < C and p // B == bstar and v != finR[p]]
        tstar = min(cand) if cand else None
        if tstar is None:  # mismatch only via positions never committed in content: count none
            bstar = None
    rows = []
    for (t, p, v, c, w) in cm:
        if p >= C:
            continue
        blk = p // B
        if bstar is not None and (blk > bstar or (blk == bstar and t > tstar)):
            continue
        origin = bstar is not None and blk == bstar and t == tstar and v != finR[p]
        rows.append({"phase": (p % B) // (B // bins), "origin": origin, "forced": c < tau,
                     "width": w, "cat": token_category(tok, v)})
    return rows, bstar is not None


def hazards(rows, bins):
    ev, risk = np.zeros(bins), np.zeros(bins)
    for r in rows:
        risk[r["phase"]] += 1
        ev[r["phase"]] += r["origin"]
    return ev, risk


def p1(root, model, tok):
    spec = CFG["models"][model]
    A, R = load_arm(root, "A"), load_arm(root, "R")
    if A is None or R is None:
        return {"status": "missing_arm"}
    ids = sorted(set(A) & set(R))
    bins, B, tau = AN["phase_bins"], CFG["arms"]["A"]["block_length"], AN["tau"]
    per_item, diverged = {}, 0
    for d in ids:
        trA = load_traj(root, "A", d)
        rows, div = p1_item(trA, R[d]["gen_ids"], set(spec["end_ids"]), B, bins, tok, tau)
        per_item[d] = rows
        diverged += div
    allrows = [r for d in ids for r in per_item[d]]
    ev, risk = hazards(allrows, bins)
    h = np.where(risk > 0, ev / np.maximum(risk, 1), np.nan)
    hi, lo = int(np.nanargmax(h)), int(np.nanargmin(h))
    ratio = float(h[hi] / h[lo]) if h[lo] > 0 else float("inf")
    tail_head = float(h[bins - 1] / h[0]) if h[0] > 0 else float("inf")
    rng = np.random.default_rng(AN["bootstrap_seed"])
    boots, boots_th = [], []
    per = [hazards(per_item[d], bins) for d in ids]
    E = np.array([p[0] for p in per])
    Rk = np.array([p[1] for p in per])
    for _ in range(AN["bootstrap"]):
        s = rng.integers(0, len(ids), len(ids))
        e, r = E[s].sum(0), Rk[s].sum(0)
        hh = e / np.maximum(r, 1)
        boots.append(hh[hi] / hh[lo] if hh[lo] > 0 else np.inf)
        boots_th.append(hh[bins - 1] / hh[0] if hh[0] > 0 else np.inf)
    ci = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    ci_th = [float(np.percentile(boots_th, 2.5)), float(np.percentile(boots_th, 97.5))]
    n_events = int(ev.sum())
    # secondary: forced / forced+tail / width / category shares among at-risk vs origins
    def share(pred):
        a = [r for r in allrows if pred(r)]
        return {"commit_share": len(a) / max(len(allrows), 1),
                "origin_share": sum(r["origin"] for r in a) / max(n_events, 1)}
    cats = Counter(r["cat"] for r in allrows)
    cat_tab = {c: share(lambda r, c=c: r["cat"] == c) for c in cats}
    for c in cat_tab:
        s = cat_tab[c]
        s["ratio"] = s["origin_share"] / s["commit_share"] if s["commit_share"] else None
    accA = np.mean([A[d]["correct"] for d in ids])
    accR = np.mean([R[d]["correct"] for d in ids])
    lost = [d for d in ids if R[d]["correct"] and not A[d]["correct"]]
    if n_events < AN["p1_min_events"]:
        verdict = "inconclusive_few_events"
    elif ratio >= AN["p1_go_ratio"] and ci[0] >= AN["p1_go_ci_low"]:
        verdict = "go"
    elif ratio < AN["p1_kill_ratio"]:
        verdict = "kill"
    else:
        verdict = "inconclusive"
    return {"n_items": len(ids), "n_diverged": diverged, "n_events": n_events,
            "events_by_bin": ev.tolist(), "at_risk_by_bin": risk.tolist(),
            "hazard_by_bin": [None if np.isnan(x) else float(x) for x in h],
            "worst_bin": hi, "best_bin": lo, "ratio_worst_best": ratio, "ci95": ci,
            "ratio_tail_head": tail_head, "ci95_tail_head": ci_th, "verdict": verdict,
            "secondary": {"forced": share(lambda r: r["forced"]),
                          "forced_or_tail": share(lambda r: r["forced"] or r["phase"] == bins - 1),
                          "forced_and_tail": share(lambda r: r["forced"] and r["phase"] == bins - 1),
                          "width_1": share(lambda r: r["width"] == 1),
                          "width_2_3": share(lambda r: 2 <= r["width"] <= 3),
                          "width_4plus": share(lambda r: r["width"] >= 4),
                          "token_category": cat_tab},
            "headroom": {"acc_A": float(accA), "acc_R": float(accR),
                         "n_R_right_A_wrong": len(lost),
                         "n_A_right_R_wrong": sum(1 for d in ids
                                                  if A[d]["correct"] and not R[d]["correct"]),
                         "nfe_A": float(np.mean([A[d]["nfe"] for d in ids])),
                         "nfe_R": float(np.mean([R[d]["nfe"] for d in ids]))}}


def compare(X, Y):
    ids = sorted(set(X) & set(Y))
    if not ids:
        return None
    flips = sum(X[d]["pred"] != Y[d]["pred"] for d in ids)
    cflips = sum(X[d]["correct"] != Y[d]["correct"] for d in ids)
    tok_diff = sum(X[d]["gen_ids"] != Y[d]["gen_ids"] for d in ids)
    accx = 100 * np.mean([X[d]["correct"] for d in ids])
    accy = 100 * np.mean([Y[d]["correct"] for d in ids])
    return {"n": len(ids), "acc_x": float(accx), "acc_y": float(accy),
            "acc_diff_pts": float(accy - accx), "answer_flip_rate": flips / len(ids),
            "correct_flip_rate": cflips / len(ids), "token_seq_diff_rate": tok_diff / len(ids),
            "ids_flipped": [d for d in ids if X[d]["pred"] != Y[d]["pred"]]}


def first_divergence_margin(root, armX, armY, doc_id, tau):
    """|conf_X - tau| at the first step where the two trajectories commit different sets/tokens."""
    a, b = load_traj(root, armX, doc_id), load_traj(root, armY, doc_id)
    T = min(a["masked"].shape[0], b["masked"].shape[0])
    for t in range(T):
        na = a["masked"][t + 1] if t + 1 < a["masked"].shape[0] else torch.zeros_like(a["masked"][t])
        nb = b["masked"][t + 1] if t + 1 < b["masked"].shape[0] else torch.zeros_like(b["masked"][t])
        ca, cb = a["masked"][t] & ~na, b["masked"][t] & ~nb
        tok_diff = (ca & cb) & (a["x0"][t] != b["x0"][t])
        dpos = torch.nonzero((ca != cb) | tok_diff).flatten()
        if len(dpos):
            m = (a["conf"][t, dpos].float() - tau).abs()
            return float(m.min())
    return None


def p2(root, model):
    A = load_arm(root, "A")
    out = {}
    rep = load_arm(root, "Arep")
    out["Arep_vs_A"] = compare(A, rep) if (A and rep) else None
    base_flip = out["Arep_vs_A"]["answer_flip_rate"] if out["Arep_vs_A"] else 0.0
    for arm in ("B8", "E"):
        Y = load_arm(root, arm)
        c = compare(A, Y) if (A and Y) else None
        if c is None:
            out[arm] = {"status": "missing_arm"}
            continue
        near = []
        for d in c["ids_flipped"]:
            m = first_divergence_margin(root, "A", arm, d, AN["tau"])
            if m is not None:
                near.append(m)
        c["first_div_near_tau_frac"] = (float(np.mean([m < AN["near_tau"] for m in near]))
                                        if near else None)
        if c["n"] < CFG["n_items"]:
            v = "inconclusive_incomplete"
        elif abs(c["acc_diff_pts"]) >= AN["p2_go_acc_pts"] or \
                c["answer_flip_rate"] - base_flip >= AN["p2_go_flip"]:
            v = "go"
        elif abs(c["acc_diff_pts"]) < AN["p2_kill_acc_pts"] and \
                c["answer_flip_rate"] < AN["p2_kill_flip"]:
            v = "kill"
        else:
            v = "inconclusive"
        c["verdict"] = v
        if arm == "B8":
            diag = root / "B8" / "diag_padding.jsonl"
            if diag.exists():
                rows = [json.loads(l) for l in diag.read_text().splitlines() if l.strip()]
                pads = {r["doc_id"]: r["pad"] for r in rows}
                c["diag"] = {k: {"median": float(np.median([r[k] for r in rows])),
                                 "max": float(np.max([r[k] for r in rows]))}
                             for k in rows[0] if k not in ("doc_id", "pad")}
                fl = set(c["ids_flipped"])
                for name, sel in (("pad0", lambda d: pads.get(d) == 0),
                                  ("pad_pos", lambda d: (pads.get(d) or 0) > 0)):
                    ds = [d for d in pads if sel(d)]
                    c[f"flip_rate_{name}"] = (sum(d in fl for d in ds) / len(ds)) if ds else None
        out[arm] = c
    verdicts = [out[a].get("verdict") for a in ("B8", "E")]
    out["verdict"] = ("go" if "go" in verdicts else
                      "kill" if all(v == "kill" for v in verdicts) else "inconclusive")
    return out


def main():
    root_all = Path(sys.argv[1] if len(sys.argv) > 1 else CFG["out_root"])
    from transformers import AutoTokenizer
    res = {}
    for model in CFG["models"]:
        root = root_all / model
        if not root.exists():
            res[model] = {"status": "missing"}
            continue
        spec = CFG["models"][model]
        tok = AutoTokenizer.from_pretrained(spec["hf_id"], revision=spec["revision"],
                                            trust_remote_code=True)
        res[model] = {"P1": p1(root, model, tok), "P2": p2(root, model)}
    overall = {}
    for ph in ("P1", "P2"):
        vs = [res.get(m, {}).get(ph, {}).get("verdict") for m in CFG["models"]]
        overall[ph] = "go_both" if all(v == "go" for v in vs) else "not_both"
    res["overall"] = {"per_phenomenon": overall,
                      "GO": any(v == "go_both" for v in overall.values())}
    (root_all / "verdict_day1.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
