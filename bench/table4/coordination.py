"""Table "coord" (Table 5) and appendix Table "coordlowb" (Table 9): the coordination variants at
batches of 1 and 10 with graph, seeds, 4-bit scoring and the fp16 rerank fixed.

Variants: claim mode x shared bound tau (swann.engine.COORDINATION):
  none        no shared table: branches independent, private visited tables (a node may be
              evaluated and expanded by several branches)
  share       the table shares distances only: a node another branch scored is not scored again,
              but it is queued and may be expanded by several branches
  evaluation  claims at evaluation (the whole-set mode)
  expansion   claims at expansion (Table 3's SWANN)
each with tau on and off (`|tauoff`). Everything else is SWANN's Table-3 setting for the (batch,
target) cell: V, eps, B and rerank depth of the claims-at-expansion winner in --table3
(results/table4/<c>/swann.json, rows role "winner", mode_slot "expansion"); only L is tuned per
variant, over --L.

Parts (--part):
  time  1 whole-set recall of every (variant, L) at each cell's V / eps (swann_lowbatch.whole);
        2 per cell, tuning.py's protocol over the variants' L candidates (probe, finalists, winner
          = lowest host p50 with recall of the timed queries >= target, every timing pass);
        3 "fixed": every variant at the Table-3 L itself (recall of the timed queries, host p50)
  dups  untimed, on the trace build (SWANN_TRACE, swann.engine.Trace): for every winner and fixed
        row, the whole query set in chunks: distance evaluations per query (seed + neighbour
        evaluations, = counters[1]), distinct nodes evaluated, duplicate evaluations (= evaluations
        - distinct), expansions, duplicate expansions, failed claim probes. Adds "dups" to --out.

usage: python bench/table4/coordination.py --part time --data $DATA/msmarco-oai3072 \\
           --table3 results/table4/msmarco-oai3072/swann.json --out results/coordination/coord_msmarco-oai3072.json
       python bench/table4/coordination.py --part dups --data $DATA/msmarco-oai3072 \\
           --table3 results/table4/msmarco-oai3072/swann.json --out results/coordination/coord_msmarco-oai3072.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from common4 import Output, mode_label, recall_timed, variant   # noqa: F401  (sets sys.path)
import latlib as LL                                                # noqa: E402
from tuning import tune                                            # noqa: E402
from common import Dataset                                         # noqa: E402
from swann import engine as E                                      # noqa: E402
from swann_sweep import Searcher                                   # noqa: E402
from swann_lowbatch import whole                                   # noqa: E402

KEY = ("V", "L", "eps", "B", "depth")


def table3_settings(path, batches, targets):
    """{(Q, T): setting} of SWANN's claims-at-expansion winners."""
    j = json.loads(Path(path).read_text())
    out = {}
    for r in j["rows"]:
        if r.get("role") == "winner" and r.get("mode_slot", r.get("mode")) == "expansion" \
                and r["batch"] in batches and r["target"] in targets:
            out[(r["batch"], r["target"])] = {k: r[k] for k in KEY}
    return out


def count_dups(sr, s, claim, bound, chunk=64):
    """Untimed, trace build: per-query work and duplicates of one setting over the query set."""
    sr.claim, sr.bound = claim, bound
    tot = dict(evals=0.0, distinct=0.0, expansions=0.0, distinct_expanded=0.0, probe_fail=0.0,
               ctr_evals=0.0)
    cap = 1 << 22
    for a in range(0, sr.nq, chunk):
        Qs = sr.Q[a:a + chunk].contiguous()
        while True:
            with E.Trace(cap) as tr:
                _, st = sr.run(Qs, s["V"], s["L"], s["eps"], s["B"], s["depth"])
            if not tr.overflowed:
                break
            cap *= 2
        ev = tr.events()
        e = ev[np.isin(ev["kind"], (0, 1))]
        x = ev[ev["kind"] == 4]
        tot["evals"] += len(e)
        tot["distinct"] += len(np.unique(e["q"].astype(np.int64) << 32 | e["v"]))
        tot["expansions"] += len(x)
        tot["distinct_expanded"] += len(np.unique(x["q"].astype(np.int64) << 32 | x["v"]))
        tot["probe_fail"] += int((ev["kind"] == 6).sum())
        tot["ctr_evals"] += float(st.dist_evals.sum().item())
        del st
    E.reset_cache_workspace()
    n = sr.nq
    return dict(dist_per_q=tot["evals"] / n, distinct_per_q=tot["distinct"] / n,
                dup_evals_per_q=(tot["evals"] - tot["distinct"]) / n,
                exp_per_q=tot["expansions"] / n,
                dup_exp_per_q=(tot["expansions"] - tot["distinct_expanded"]) / n,
                probe_fail_per_q=tot["probe_fail"] / n,
                counters_agree=bool(tot["ctr_evals"] == tot["evals"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--part", required=True, choices=["time", "dups"])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--graph", default="G_swann.npy")
    ap.add_argument("--table3", type=Path, required=True, help="SWANN's Table-3 tuning output (swann.json)")
    ap.add_argument("--claims", nargs="+", default=list(E.COORDINATION))
    ap.add_argument("--L", type=int, nargs="+", default=[10, 12, 14, 16, 20, 24, 32, 40, 48, 64, 96, 128])
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 10])
    ap.add_argument("--targets", type=float, nargs="+", default=[0.95, 0.99])
    ap.add_argument("--scoring", default="mma", choices=["mma", "dp4a", "float", "fp16mma"])
    ap.add_argument("--P", type=int, default=4096)
    ap.add_argument("--lat-nq", type=int, default=500)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--probe-nq", type=int, default=64)
    ap.add_argument("--finalists", type=int, default=3)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    ds = Dataset(a.data)
    cells = table3_settings(a.table3, a.batches, a.targets)
    variants = [(c, b) for c in a.claims for b in (True, False)]

    if a.part == "dups":
        E.use_trace_build(True)
        sr = Searcher(ds, a.graph, "4bit", a.scoring, a.P, 10)    # sets the scoring on the trace build
        res = json.loads(a.out.read_text())
        todo = {}
        for r in res["rows"] + res["fixed"]:
            if "L" in r:
                todo[(r["mode"], r["V"], r["L"], r["eps"], r["B"], r["depth"])] = None
        dups = []
        for (mode, V, L, eps, B, depth) in todo:
            claim, bound = variant(mode)
            d = count_dups(sr, dict(V=V, L=L, eps=eps, B=B, depth=depth), claim, bound)
            dups.append(dict(mode=mode, V=V, L=L, eps=eps, B=B, depth=depth, **d))
            print("dups", mode, V, L, eps, {k: round(v, 1) for k, v in d.items() if isinstance(v, float)},
                  flush=True)
        res["dups"] = dups
        res["dups_protocol"] = "trace build (SWANN_TRACE), untimed; " + count_dups.__doc__
        a.out.write_text(json.dumps(res, indent=1))
        print("wrote", a.out)
        return

    sr = Searcher(ds, a.graph, "4bit", a.scoring, a.P, 10)
    out = Output(a.out, corpus=ds.name, method="swann", graph=a.graph, P=a.P, scoring=a.scoring,
                 table3=str(a.table3), cells={f"{q}|{t}": s for (q, t), s in cells.items()},
                 variants=[mode_label(c, b) for c, b in variants], L_grid=a.L, batches=a.batches,
                 targets=a.targets, lat_nq=a.lat_nq, reps=a.reps, probe_nq=a.probe_nq,
                 finalists=a.finalists, protocol=__doc__, selection=__import__("tuning").__doc__,
                 passes=LL.__doc__)
    out.data.update(table={}, fixed=[])

    def release():
        E.reset_cache_workspace()
        torch.cuda.empty_cache()

    # 1 whole-set recall per (variant, V, L, eps)
    tab = {}
    for (Q, T), s in sorted(cells.items()):
        for c, b in variants:
            for L in sorted(set(a.L) | {s["L"]}):
                k = (mode_label(c, b), s["V"], L, s["eps"], s["B"], s["depth"])
                if k in tab:
                    continue
                sr.claim, sr.bound = c, b
                tab[k] = whole(sr, s["V"], L, s["eps"], s["B"], s["depth"])
                print("table", k, round(tab[k]["recall_tie"], 4), round(tab[k]["dist_per_q"], 1), flush=True)
    out.data["table"] = {"|".join(map(str, k)): v for k, v in tab.items()}
    out.dump()

    def call_for(s, Q):
        claim, bound = variant(s["mode"])

        def call(Qs):
            sr.claim, sr.bound = claim, bound
            return sr.run(Qs, s["V"], s["L"], s["eps"], s["B"], s["depth"])[0]
        return call

    # 2 L tuned per variant, per cell
    for (Q, T), s in sorted(cells.items()):
        cands = [dict(mode=mode_label(c, b), **dict(s, L=L),
                      recall_full=tab[(mode_label(c, b), s["V"], L, s["eps"], s["B"], s["depth"])]["recall_tie"])
                 for c, b in variants for L in a.L]
        tune(cands, key=lambda x: (x["mode"],) + tuple(x[k] for k in KEY), call_for=call_for,
             ids_for=lambda o: o.cpu().numpy(),
             make_batches=lambda q, n: LL.make_batches(sr.Q, sr.nq, q, n), measure=LL.measure,
             recall_of=lambda ids, idx: recall_timed(ds.Qc, sr.Xc, sr.kth, ds.ip, ids, idx),
             batches=[Q], targets=[T], probe_nq=a.probe_nq, lat_nq=a.lat_nq, reps=a.reps,
             finalists=a.finalists, release=release, label=f"coord Q={Q} T={T}",
             log=lambda m: print(m, flush=True), dump=out.dump, out=out.data)

    # 3 every variant at the Table-3 L (no tuning)
    for (Q, T), s in sorted(cells.items()):
        fb, fidx = LL.make_batches(sr.Q, sr.nq, Q, a.lat_nq)
        for c, b in variants:
            x = dict(s, mode=mode_label(c, b))
            call = call_for(x, Q)
            rc = recall_timed(ds.Qc, sr.Xc, sr.kth, ds.ip, [call(q).cpu().numpy() for q in fb], fidx)
            m = LL.measure(call, fb, reps=a.reps, passes=("host",))
            release()
            out.data["fixed"].append(dict(batch=Q, target=T, **x, recall_timed=rc, host_best=m["host_best"],
                                          work=tab[(x["mode"],) + tuple(s[k] for k in ("V", "L", "eps", "B", "depth"))]))
            print("fixed", Q, T, x["mode"], round(rc, 4), round(m["host_best"]["p50"], 3), flush=True)
            out.dump()
    out.dump(final=True)


if __name__ == "__main__":
    main()
