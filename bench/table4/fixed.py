"""Jasper and IVF-RaBitQ rows of Table 4: each baseline at its setting tuned per batch size and
target, timed with every pass of latlib.py over the same timed queries as SWANN and CAGRA.

  jasper   Jasper's Python API (g.search / g.search_rabitq; outputs allocated per call) on its own
           graph (squared-L2 build, R = 64, alpha 1.2; cached by `jasper.py lowbatch` as
           <data>/jasper_l2_R64_a1.2.jasper), arms fp16 / rabitq-4. Settings: the fastest row per
           (batch, target) of `bench/baselines/jasper.py lowbatch --source jasper` (--settings).
  rabitq   cuVS IVF-RaBitQ through its C++ API (bench/baselines/csrc/cuvs_rabitq.cu; cuVS has no
           Python binding for it): own raft handle, outputs allocated per call, stream sync inside
           the call. Settings: the fastest row per (batch, target) of `bench/baselines/rabitq.py
           lowbatch` (--settings): bits, LUT / Bitwise mode, n_probes over 4096 lists.

usage:
  python bench/table4/fixed.py jasper --data $DATA/<c> --settings results/table4/<c>/jasper_grid.json \\
      --out results/table4/<c>/jasper.json
  CUVS_HOME=... python bench/table4/fixed.py rabitq --data $DATA/<c> \\
      --settings results/table4/<c>/rabitq_grid.json --out results/table4/<c>/rabitq.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from common4 import Output, recall_timed
import latlib as LL                                          # noqa: E402
from _util import Data                                       # noqa: E402


def pick_rows(rows, batches, targets):
    """Fastest (lowest lat_p50_ms) row per (batch, target): the setting the method is timed at."""
    best = {}
    for r in rows:
        if r.get("batch") in batches and r.get("target") in targets and "lat_p50_ms" in r:
            k = (r["batch"], r["target"])
            if k not in best or r["lat_p50_ms"] < best[k]["lat_p50_ms"]:
                best[k] = r
    return [best[k] for k in sorted(best)]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("method", choices=["jasper", "rabitq"])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--settings", type=Path, required=True, help="the method's lowbatch output")
    ap.add_argument("--jasper-graph", type=Path, default=None,
                    help="Jasper graph file (default <data>/jasper_l2_R<R>_a<alpha>.jasper)")
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 10])
    ap.add_argument("--targets", type=float, nargs="+", default=[0.95, 0.99, 0.995])
    ap.add_argument("--lat-nq", type=int, default=500)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--prof-n", type=int, default=100)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    ds = Data(a.data)
    kth = ds.kth(10)
    lowb = json.loads(a.settings.read_text())
    picked = pick_rows(lowb["rows"], a.batches, a.targets)
    out = Output(a.out, corpus=ds.name, method=a.method, settings=str(a.settings), batches=a.batches,
                 targets=a.targets, lat_nq=a.lat_nq, reps=a.reps, protocol=__doc__, passes=LL.__doc__)
    rows = out.data.setdefault("rows", [])

    def run(s, call, Qall):
        bs, idx = LL.make_batches(Qall, ds.nq, s["batch"], a.lat_nq)
        ids = [call(Qs).long().cpu().numpy() for Qs in bs]
        rc = recall_timed(ds.Qc, ds.Xc, kth, ds.ip, ids, idx)
        m = LL.measure(call, bs, reps=a.reps, prof_n=a.prof_n)
        rows.append(dict(s, variant=a.method, mode_slot=a.method, role="winner", recall_timed=rc, **m))
        print(json.dumps({k: (v["p50"] if isinstance(v, dict) and "p50" in v else v)
                          for k, v in rows[-1].items() if k != "profiler"}), flush=True)
        out.dump()

    if a.method == "jasper":
        import jasper                                 # Jasper's Python package (bench/baselines/jasper.py)
        R, alpha = lowb.get("R", 64), lowb.get("alpha", 1.2)
        gp = a.jasper_graph or ds.root / f"jasper_l2_R{R}_a{alpha}.jasper"
        g = jasper.Graph.load(str(gp), ds.d, n_neighbors=R, distance=lowb.get("distance", "l2"))
        Qh = torch.from_numpy(ds.Qc).cuda().half().contiguous()
        out.info.update(api="Jasper Python API (outputs allocated per call)", graph_file=str(gp))
        built = None
        for r in sorted(picked, key=lambda r: r["arm"]):
            if r["arm"].startswith("rabitq") and built != r["arm"]:
                g.build_rabitq(bits=int(r["arm"].split("-")[1])); torch.cuda.synchronize(); built = r["arm"]
            s = dict(batch=r["batch"], target=r["target"], arm=r["arm"], beam_width=r["beam_width"],
                     recall_full=r.get("recall", r.get("recall_tie")), grid_p50_ms=r["lat_p50_ms"])
            f = g.search if s["arm"] == "fp16" else g.search_rabitq
            run(s, lambda Qs, f=f, s=s: f(Qs, k=10, beam_width=s["beam_width"])[0], Qh)
        g.free()
    else:
        from _cuvs_cpp import rabitq_ext
        mx = rabitq_ext()
        X = torch.from_numpy(ds.X()).cuda().contiguous()
        Q = torch.from_numpy(ds.Qc).cuda().contiguous()
        lists = lowb.get("lists", 4096)
        out.info.update(api="cuVS IVF-RaBitQ C++ API (raft handle per index, outputs allocated per call, "
                            "stream sync inside the call)", lists=lists)
        for bits in sorted({r["bits"] for r in picked}):
            idxr = mx.build(X, lists, bits, 20, ds.ip); torch.cuda.synchronize()
            for r in [r for r in picked if r["bits"] == bits]:
                s = dict(batch=r["batch"], target=r["target"], bits=bits, mode=r["mode"], probes=r["probes"],
                         recall_full=r.get("recall", r.get("recall_tie")), grid_p50_ms=r["lat_p50_ms"])
                run(s, lambda Qs, s=s, idxr=idxr: mx.search(idxr, Qs, 10, s["probes"], s["mode"])[0], Q)
            del idxr
            torch.cuda.empty_cache()
    out.dump(final=True)


if __name__ == "__main__":
    main()
