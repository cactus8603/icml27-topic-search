"""Pre-registered analysis for the spec-draft-length static sweep (see PREREG.md).

Reads events.jsonl from run_sweep.py and writes summary.json + summary.md (mechanical verdict).
Speed unit: generated tokens / generation ms (llama.cpp 'predicted' timings), pooled over the items
of a task (sum tokens / sum ms), then averaged over repeats.
"""
import argparse, json, math
from collections import defaultdict
from statistics import mean, median

TH = {
    "default_loss": 0.15,        # P1: default slower than per-cell best static by >= 15%
    "p1_min_tasks": 2,           # ... in >= 2 of 3 task types
    "p1_min_families": 2,        # ... for >= 2 families (Q4_K_M targets)
    "global_k_tol": 0.05,        # KILL if one global k within 5% of per-cell best in every cell
    "p2_min_cells": 2,           # P2: global k misses by > 5% in >= 2 cells
    "noise_mult": 2.0,           # a loss/regret counts only if > noise_mult * cell rep spread
    "noise_unreliable": 0.10,    # median rep spread above this -> timing flagged unreliable
    "headroom": 0.10,            # H: cross-fitted per-item k beats per-cell k by >= 10% ...
    "h_min_tasks": 2,            # ... in >= 2 task types (any setting)
    "busy_util": 20,             # contamination: other process on the card or idle util > 20%
}
TASKS = ("prose", "code", "math")


def load(path):
    reqs, done = [], {}
    for line in open(path):
        e = json.loads(line)
        if e["kind"] == "req":
            reqs.append(e)
        elif e["kind"] == "cond_done":
            done[(e["setting"], e["rep"], e["cond"])] = e
    reqs = [r for r in reqs if (r["setting"], r["rep"], r["cond"]) in done]
    return reqs, done


def contaminated(d, reqs_of_run):
    """Other users' compute on the card while our server is down: median idle utilization > busy_util
    in the before- or after-snapshot. (Other processes merely holding memory are always present on
    this shared machine and are recorded but not used as the flag.)"""
    for snap in (d["before"], d["after"]):
        u = []
        for g in snap.get("gpu", []):
            try:
                u.append(int(g.get("utilization.gpu")))
            except (TypeError, ValueError):
                pass
        if u and median(u) > TH["busy_util"]:
            return True
    return False


def agg(rows):
    n = sum(r["predicted_n"] for r in rows)
    ms = sum(r["predicted_ms"] for r in rows)
    acc = sum(r["draft_n_accepted"] or 0 for r in rows)
    dn = sum(r["draft_n"] or 0 for r in rows)
    passes = n - acc
    return {"tps": 1000.0 * n / ms, "tokens": n, "acc_len": n / passes if passes else float("nan"),
            "target_passes_per_token": passes / n if n else float("nan"),
            "draft_accept_rate": acc / dn if dn else None}


def analyze(cfg, reqs, done, exclude_contaminated=False):
    by_run = defaultdict(list)
    for r in reqs:
        by_run[(r["setting"], r["rep"], r["cond"])].append(r)
    flags = {k: contaminated(done[k], v) for k, v in by_run.items()}
    if exclude_contaminated:
        by_run = {k: v for k, v in by_run.items() if not flags[k]}
    cell = defaultdict(dict)  # (setting, task) -> cond -> {rep: agg}
    for (s, rep, c), rows in by_run.items():
        for t in TASKS:
            rt = [r for r in rows if r["task"] == t]
            if rt:
                cell[(s, t)].setdefault(c, {})[rep] = agg(rt)
    statics = cfg["static_conditions"]
    out_cells, spreads = {}, []
    for (s, t), cs in sorted(cell.items()):
        speed = {c: mean(v["tps"] for v in reps.values()) for c, reps in cs.items()}
        spread = {}
        for c, reps in cs.items():
            if len(reps) >= 2:
                v = [x["tps"] for x in reps.values()]
                spread[c] = (max(v) - min(v)) / mean(v)
                spreads.append(spread[c])
        avail = [c for c in statics if c in speed]
        if not avail:
            continue
        best = max(avail, key=lambda c: speed[c])
        regret = {c: 1 - speed[c] / speed[best] for c in speed}
        out_cells[f"{s}|{t}"] = {
            "setting": s, "task": t, "family": cfg["settings"][s]["family"], "format": cfg["settings"][s]["format"],
            "speed": speed, "rep_spread": spread, "best_static": best, "regret_vs_best_static": regret,
            "acc_len": {c: mean(v["acc_len"] for v in reps.values()) for c, reps in cs.items()},
            "target_passes_per_token": {c: mean(v["target_passes_per_token"] for v in reps.values())
                                        for c, reps in cs.items()},
            "speedup_vs_none": {c: speed[c] / speed["none"] for c in speed} if "none" in speed else None,
        }

    def counts(cellrec, cond, th):
        reg = cellrec["regret_vs_best_static"].get(cond)
        if reg is None:
            return False
        noise = max(cellrec["rep_spread"].get(cond, 0.0), cellrec["rep_spread"].get(cellrec["best_static"], 0.0))
        return reg >= th and reg > TH["noise_mult"] * noise

    # P1: default loss on quantized (Q4_K_M) targets; also reported for Q8_0.
    p1 = {}
    for fmt in ("Q4_K_M", "Q8_0"):
        fam_tasks = defaultdict(list)
        for k, cr in out_cells.items():
            if cr["format"] == fmt and counts(cr, cfg["default_condition"], TH["default_loss"]):
                fam_tasks[cr["family"]].append(cr["task"])
        fams = [f for f, ts in fam_tasks.items() if len(set(ts)) >= TH["p1_min_tasks"]]
        p1[fmt] = {"families_meeting": fams, "tasks_by_family": dict(fam_tasks),
                   "holds": len(fams) >= TH["p1_min_families"]}
    # P2 / KILL: best single global static k (minimax regret over all cells).
    gk = {}
    for c in statics:
        regs = [cr["regret_vs_best_static"].get(c) for cr in out_cells.values()]
        if all(r is not None for r in regs) and regs:
            gk[c] = max(regs)
    kstar = min(gk, key=gk.get) if gk else None
    miss = [k for k, cr in out_cells.items() if kstar and counts(cr, kstar, TH["global_k_tol"])] if kstar else []
    kill = kstar is not None and gk[kstar] < TH["global_k_tol"]
    p2 = len(miss) >= TH["p2_min_cells"]
    med_spread = median(spreads) if spreads else None
    verdict = "KILL" if kill else ("GO" if (p1["Q4_K_M"]["holds"] and p2) else "GRAY")
    # Adaptive (p_min) conditions vs per-cell best static.
    adaptive = {k: {c: cr["regret_vs_best_static"].get(c) for c in cfg["adaptive_conditions"]}
                for k, cr in out_cells.items()}
    # Headroom proxy H: cross-fitted per-item best static k vs per-cell best static k.
    h = headroom(cfg, by_run)
    h_tasks = sorted({t for (s, t), g in h.items() if g is not None and g >= TH["headroom"]})
    return {
        "thresholds": TH, "n_runs": len(by_run), "contaminated_runs": sum(flags.values()),
        "exclude_contaminated": exclude_contaminated,
        "median_rep_spread": med_spread,
        "timing_unreliable": med_spread is not None and med_spread > TH["noise_unreliable"],
        "provisional": (sum(flags.values()) > len(flags) / 2) or
                       (med_spread is not None and med_spread > TH["noise_unreliable"]),
        "cells": out_cells, "P1_default_loss": p1, "global_k": {"minimax_regret": gk, "kstar": kstar,
                                                               "cells_missing_by_tol": miss},
        "P2_best_k_varies": p2, "KILL_single_global_k": kill, "verdict": verdict,
        "adaptive_regret": adaptive,
        "H_headroom_per_item_vs_per_cell": {f"{s}|{t}": g for (s, t), g in h.items()},
        "H_tasks_meeting": h_tasks, "H_holds": len(h_tasks) >= TH["h_min_tasks"],
    }


def headroom(cfg, by_run):
    statics = cfg["static_conditions"]
    item = defaultdict(dict)  # (s,t) -> (rep, cond) -> {id: (n, ms)}
    for (s, rep, c), rows in by_run.items():
        if c not in statics:
            continue
        for r in rows:
            item[(s, r["task"])].setdefault((rep, c), {})[r["id"]] = (r["predicted_n"], r["predicted_ms"])
    out = {}
    for (s, t), d in item.items():
        reps = sorted({rep for rep, _ in d})
        if len(reps) < 2:
            out[(s, t)] = None
            continue
        gains = []
        for fit, ev in ((reps[0], reps[1]), (reps[1], reps[0])):
            ks = [c for c in statics if (fit, c) in d and (ev, c) in d]
            ids = sorted(set.intersection(*[set(d[(fit, c)]) & set(d[(ev, c)]) for c in ks]))
            if not ids:
                continue
            # per-cell k chosen on fit rep, evaluated on eval rep
            cell_k = max(ks, key=lambda c: sum(d[(fit, c)][i][0] for i in ids) / sum(d[(fit, c)][i][1] for i in ids))
            cell_tps = sum(d[(ev, cell_k)][i][0] for i in ids) / sum(d[(ev, cell_k)][i][1] for i in ids)
            pick = {i: max(ks, key=lambda c: d[(fit, c)][i][0] / d[(fit, c)][i][1]) for i in ids}
            item_tps = sum(d[(ev, pick[i])][i][0] for i in ids) / sum(d[(ev, pick[i])][i][1] for i in ids)
            gains.append(item_tps / cell_tps - 1)
        out[(s, t)] = mean(gains) if gains else None
    return out


def lossless(reqs):
    ref = {(r["setting"], r["rep"], r["id"]): r["text_sha256"] for r in reqs if r["cond"] == "none"}
    m = defaultdict(lambda: [0, 0])
    for r in reqs:
        k = (r["setting"], r["rep"], r["id"])
        if r["cond"] != "none" and k in ref:
            m[(r["setting"], r["cond"])][0] += r["text_sha256"] == ref[k]
            m[(r["setting"], r["cond"])][1] += 1
    return {f"{s}|{c}": v[0] / v[1] for (s, c), v in sorted(m.items())}


def fmt(x):
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.3f}"


def to_md(res, sens, ll):
    L = [f"# spec-draft-length static sweep — mechanical summary", "",
         f"verdict: **{res['verdict']}**{' (provisional)' if res['provisional'] else ''} (P1 Q4_K_M holds={res['P1_default_loss']['Q4_K_M']['holds']}, "
         f"P2={res['P2_best_k_varies']}, KILL={res['KILL_single_global_k']}, H={res['H_holds']})",
         f"timing unreliable flag: {res['timing_unreliable']} (median rep spread {fmt(res['median_rep_spread'])}); "
         f"contaminated runs {res['contaminated_runs']}/{res['n_runs']}",
         f"sensitivity (exclude contaminated runs): verdict {sens['verdict']}", "",
         "| setting | task | best k | default regret | legacy regret | best adaptive regret | k* regret | H | acc_len@best |",
         "|---|---|---|---|---|---|---|---|---|"]
    ks = res["global_k"]["kstar"]
    for k, cr in res["cells"].items():
        ad = [v for v in res["adaptive_regret"][k].values() if v is not None]
        L.append(f"| {cr['setting']} | {cr['task']} | {cr['best_static']} | "
                 f"{fmt(cr['regret_vs_best_static'].get('k3'))} | {fmt(cr['regret_vs_best_static'].get('pmin75_n16'))} | "
                 f"{fmt(min(ad) if ad else None)} | {fmt(cr['regret_vs_best_static'].get(ks))} | "
                 f"{fmt(res['H_headroom_per_item_vs_per_cell'].get(k))} | {fmt(cr['acc_len'].get(cr['best_static']))} |")
    L += ["", "lossless (fraction of items identical to no-spec output):", "```", json.dumps(ll, indent=1), "```"]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--events", required=True)
    ap.add_argument("--out", required=True, help="output prefix, e.g. .../results/summary")
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    reqs, done = load(a.events)
    res = analyze(cfg, reqs, done)
    sens = analyze(cfg, reqs, done, exclude_contaminated=True)
    ll = lossless(reqs)
    json.dump({"primary": res, "sensitivity_exclude_contaminated": sens, "lossless": ll},
              open(a.out + ".json", "w"), indent=1)
    open(a.out + ".md", "w").write(to_md(res, sens, ll))
    print("wrote", a.out + ".json", a.out + ".md")
