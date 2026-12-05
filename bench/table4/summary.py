"""Table 4 (MS MARCO-OpenAI) and its DBPedia-OpenAI twin from the raw measurements in
results/table4/<corpus>/: p50 latency with each method tuned per batch size and recall target.

Inputs (every *.json of the directory except *_grid*.json, grouped by the file name's prefix):
  swann*.json    swann_tune.py: one winner per (batch, target, claim mode); SWANN's entry is the
                 faster of the two modes (a V = 1 winner is one branch and mode-independent)
  cagra*.json    cagra_tune.py (tuned over the C++ grid) and/or fixed-setting C++ runs; CAGRA's
                 entry is the fastest C++ row
  jasper*.json, rabitq*.json   fixed.py; the fastest row
  jasper_grid.json   Jasper's whole-set frontier: a target above its maximum recall is unreachable
Per method the entry is the lowest host_best p50 among its rows whose recall over the timed
queries meets the target (a row below it is kept as a candidate and flagged). Recorded per entry:
setting, whole-set recall, recall of the timed queries, host_best p50 / p95 / p99, host_first p50,
device time (pre-queued) p50, L2-flushed p50, and SWANN / baseline p50 ratios.

The printed table rounds as the paper does, against SWANN: SWANN's p50 up, the baselines' down
(two decimals below 10 ms, one above); recall to three decimals.

usage: python bench/table4/summary.py results/table4/msmarco-oai3072 [more corpus dirs]
       -> <dir>/../table4_<corpus>.json, and the table printed as markdown
"""
import json
import math
import sys
from pathlib import Path

TARGETS = (0.95, 0.99, 0.995)
BATCHES = (1, 10)
KN = ("V", "L", "eps", "B", "depth", "algo", "itopk", "width", "team", "maxit", "arm", "beam_width", "bits",
      "mode", "probes")
METHODS = ("swann", "cagra", "jasper", "rabitq")
NAMES = {"swann": "SWANN", "cagra": "CAGRA", "jasper": "Jasper", "rabitq": "IVF-RaBitQ"}


def p(r, k, q="p50"):
    v = r.get(k)
    return v.get(q) if isinstance(v, dict) else None


def entry(r, src):
    return dict(source=src, variant=r.get("variant") or r.get("mode_slot"), role=r.get("role"),
                setting={k: r[k] for k in KN if k in r},
                recall_full=r.get("recall_full", r.get("table4_recall")), recall_timed=r.get("recall_timed"),
                host_best_p50=p(r, "host_best"), host_best_p95=p(r, "host_best", "p95"),
                host_best_p99=p(r, "host_best", "p99"), host_first_p50=p(r, "host_first"),
                gpu_busy_p50=p(r, "prequeued_best"), ev_best_p50=p(r, "ev_best"),
                flushed_host_p50=p(r, "flushed_host"), blocked_frac=r.get("prequeued_blocked_frac"),
                kernel_sum_ms=((r.get("profiler") or {}).get("kern_us") or 0) / 1e3 or None)


def best(entries, T):
    ok = [e for e in entries if e["host_best_p50"] is not None and (e["recall_timed"] or 0) >= T]
    return min(ok, key=lambda e: e["host_best_p50"]) if ok else None


def summarize(d):
    d = Path(d)
    files = {m: sorted(f for f in d.glob(f"{m}*.json") if "_grid" not in f.name) for m in METHODS}
    raw = {m: [(f.name, json.loads(f.read_text())) for f in fs] for m, fs in files.items()}
    corpus = next((j.get("corpus") for fs in raw.values() for _, j in fs if j.get("corpus")), d.name)
    jg = d / "jasper_grid.json"
    jfront = json.loads(jg.read_text()).get("frontier", []) if jg.exists() else []
    jmax = max((f.get("recall_tie", f.get("recall")) for f in jfront), default=None)
    out = dict(corpus=corpus, protocol=__doc__, files={m: [n for n, _ in v] for m, v in raw.items()}, summary={})
    for Q in BATCHES:
        for T in TARGETS:
            blk = dict(batch=Q, target=T)
            rows = {m: [(n, r) for n, j in raw[m] for r in j.get("rows", [])
                        if r.get("batch") == Q and r.get("target") == T and not r.get("error")
                        and not r.get("capture_error") and r.get("role", "winner") == "winner"]
                    for m in METHODS}
            # SWANN: one winner per claim mode
            per_mode = {}
            for n, r in rows["swann"]:
                e = entry(r, n)
                e["setting"]["claim"] = r.get("mode_slot") if r.get("mode") != "V1" else "V=1 (mode-independent)"
                per_mode[r.get("mode_slot")] = e
            sw = best(list(per_mode.values()), T)
            blk["swann"] = sw
            blk["swann_per_mode"] = per_mode
            ev, ex = per_mode.get("evaluation"), per_mode.get("expansion")
            if ev and ex and ev["host_best_p50"] and ex["host_best_p50"]:
                blk["expansion_over_evaluation_p50"] = ex["host_best_p50"] / ev["host_best_p50"]
            base = {}
            for m in ("cagra", "jasper", "rabitq"):
                ents = [entry(r, n) for n, r in rows[m]]
                for e in ents:
                    e["meets_target_timed"] = (e["recall_timed"] or 0) >= T
                b = best(ents, T)
                if b is None and ents:
                    b = dict(min(ents, key=lambda e: e["host_best_p50"] or 9e9),
                             caveat="recall over the timed queries below target; no qualifying row")
                if b is None:
                    why = (f"unreachable: whole-set recall frontier max {jmax:.4f} < {T}"
                           if m == "jasper" and jmax is not None and jmax < T else "no row")
                    b = dict(error=why)
                base[m] = dict(b, candidates=ents) if ents else b
            blk["baselines"] = base
            blk["ratio_swann_over_baseline_p50"] = {
                m: (sw["host_best_p50"] / b["host_best_p50"]) if sw and b.get("host_best_p50") else None
                for m, b in base.items()}
            out["summary"][f"{Q}_{T}"] = blk
    dst = d.parent / f"table4_{corpus}.json"
    dst.write_text(json.dumps(out, indent=1))
    print(f"\n### {corpus}  (p50 ms, host time best of 5 per batch; recall of the timed queries)\n")
    print("| target | method | setting | recall (b=1) | p50 (b=1) | recall (b=10) | p50 (b=10) |")
    print("|---|---|---|---|---|---|---|")
    f = lambda x, n=3: "--" if x is None else f"{x:.{n}f}"

    def ms(x, up):
        if x is None:
            return "--"
        n = 2 if x < 10 else 1
        r = (math.ceil if up else math.floor)(round(x * 10 ** n, 6)) / 10 ** n
        return f"{r:.{n}f}"
    for T in TARGETS:
        for m in METHODS:
            cells, sets = [], []
            for Q in BATCHES:
                b = out["summary"][f"{Q}_{T}"]
                e = b["swann"] if m == "swann" else b["baselines"][m]
                e = e or {}
                cells += [f(e.get("recall_timed")), ms(e.get("host_best_p50"), m == "swann")]
                sets.append(" ".join(f"{k}={v}" for k, v in (e.get("setting") or {}).items()) or "--")
            print(f"| {T} | {NAMES[m]} | {' / '.join(sets)} | " + " | ".join(cells) + " |")
    print("wrote", dst)
    return out


if __name__ == "__main__":
    for a in sys.argv[1:]:
        summarize(a)
