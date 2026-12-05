"""Claims at evaluation vs claims at expansion (Section "Coordination", appendix table "claim
modes"): whole-set throughput per mode at recall 0.95 / 0.99 / 0.995, claim-table lookups and
evaluations at matched settings, and the batch-1 / batch-10 p50 per mode. Summarises (no GPU):

  --front   whole-set sweeps, one per mode: bench/swann_sweep.py --claim evaluation|expansion
            (4-bit SynQ, G_swann.npy, L 10..64, V 1..128, eps grid, depth 32/64/128); rows carry
            probes_per_q (claim-table lookups), dist_per_q, exp_per_q, refused_per_q
  --lowb    small-batch runs, one per mode: bench/swann_lowbatch.py --claim ... --batches 1 10
V = 1 is one branch per query, the same code in both modes: its rows count for both.
Also reads the combined files of the released measurements (results/claim_modes/<c>_front.json,
<c>_lowb.json: mode "swann" = evaluation, "claimexp" = expansion).

usage: python bench/claim_modes.py --front results/cm_<c>_eval.json results/cm_<c>_exp.json \\
           --lowb results/cmlb_<c>_eval.json results/cmlb_<c>_exp.json --out results/claim_modes_<c>.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

MODES = ("evaluation", "expansion")
ALIAS = {"swann": "evaluation", "claimexp": "expansion"}
KN = ("L", "V", "eps", "depth", "B")
ST = ("recall_tie", "dist_per_q", "exp_per_q", "probes_per_q", "refused_per_q")


def load(paths):
    out = []
    for p in paths or []:
        j = json.loads(Path(p).read_text())
        for r in j["rows"]:
            m = r.get("claim") or ALIAS.get(r.get("mode"), j.get("claim", "evaluation"))
            out.append(dict(r, claim=m))
    return out


def ratio(x, y):
    return x / y if (x is not None and y) else None


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--front", nargs="*")
    ap.add_argument("--lowb", nargs="*")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    res = dict(protocol=__doc__, front=a.front, lowb=a.lowb)
    rows = load(a.front)
    if rows:
        v1 = [r for r in rows if r["V"] == 1]
        W = {}
        for m in MODES:
            pool = [r for r in rows if r["claim"] == m and r["V"] > 1] + v1
            W[m] = {}
            for T in (0.95, 0.99, 0.995):
                d = {}
                for lab, pp in (("all_V", pool), ("V_gt_1", [r for r in pool if r["V"] > 1])):
                    ok = [r for r in pp if r["recall_tie"] >= T]
                    b = max(ok, key=lambda r: r["qps_total"]) if ok else None
                    d[lab] = dict(qps=b["qps_total"], setting={k: b[k] for k in KN if k in b},
                                  **{k: b.get(k) for k in ST}) if b else None
                W[m][str(T)] = d
            W[m]["recall_ceiling"] = max((r["recall_tie"] for r in pool), default=None)
        W["ratio_expansion_over_evaluation"] = {
            str(T): {lab: ratio((W["expansion"][str(T)][lab] or {}).get("qps"),
                                (W["evaluation"][str(T)][lab] or {}).get("qps")) for lab in ("all_V", "V_gt_1")}
            for T in (0.95, 0.99, 0.995)}
        key = lambda r: (r["L"], r["V"], r["eps"], r.get("depth"))
        ev = {key(r): r for r in rows if r["claim"] == "evaluation" and r["V"] > 1}
        ex = {key(r): r for r in rows if r["claim"] == "expansion" and r["V"] > 1}
        both = sorted(set(ev) & set(ex))
        if both:
            med = lambda f: float(np.median([f(k) for k in both]))
            W["matched_settings"] = dict(
                n=len(both),
                median_probes_per_q=dict(evaluation=med(lambda k: ev[k]["probes_per_q"]),
                                         expansion=med(lambda k: ex[k]["probes_per_q"])),
                median_dist_ratio=med(lambda k: ex[k]["dist_per_q"] / ev[k]["dist_per_q"]),
                median_qps_ratio=med(lambda k: ex[k]["qps_total"] / ev[k]["qps_total"]),
                median_recall_diff=med(lambda k: ex[k]["recall_tie"] - ev[k]["recall_tie"]))
        res["whole_set"] = W
    rows = load(a.lowb)
    if rows:
        B = {}
        for m in MODES:
            B[m] = {}
            for Q in sorted({r["batch"] for r in rows}):
                for T in sorted({r["target"] for r in rows}):
                    rr = [r for r in rows if r["claim"] == m and r["batch"] == Q and r["target"] == T]
                    b = min(rr, key=lambda r: r["lat_p50_ms"]) if rr else None
                    B[m][f"b{Q}@{T}"] = dict(p50_ms=b["lat_p50_ms"], p95_ms=b["lat_p95_ms"],
                                             setting={k: b[k] for k in KN if k in b}) if b else None
        B["p50_ratio_expansion_over_evaluation"] = {
            k: ratio((B["expansion"].get(k) or {}).get("p50_ms"), (B["evaluation"][k] or {}).get("p50_ms"))
            for k in B["evaluation"]}
        res["low_batch"] = B
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    for part in ("whole_set", "low_batch"):
        if part in res:
            r = res[part]
            print(part, json.dumps(r.get("ratio_expansion_over_evaluation") or r.get("p50_ratio_expansion_over_evaluation")))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
