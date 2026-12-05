"""CAGRA rows of Table 4: cuVS CAGRA in fp16 on its own graph, through the C++ API
(bench/baselines/csrc/cagra_lat.cu: cuvs::neighbors::cagra::search() called directly, as in cuVS
Bench; reused handle on a dedicated stream, pooled 1 GiB workspace, outputs preallocated per batch
size, no synchronisation inside the call), tuned per batch size and target in the selection
protocol of tuning.py over the whole-set recall table of `cagra_cpp.py grid` (algo x itopk x width
x team_size; --grid), with the timing passes of latlib.py.

usage:
  CUVS_HOME=... python bench/table4/cagra_tune.py --data $DATA/msmarco-oai3072 \\
      --grid results/table4/msmarco-oai3072/cagra_grid.json --out results/table4/msmarco-oai3072/cagra.json
"""
import argparse
import json
from pathlib import Path

import torch

from common4 import Output, recall_timed
import latlib as LL                                          # noqa: E402
from tuning import tune                                      # noqa: E402
from _util import Data                                       # noqa: E402
from cagra_cpp import ALGO, Cagra                            # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--graph", default="G_cagra64.npy")
    ap.add_argument("--grid", type=Path, required=True, help="cagra_cpp.py grid output")
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 10])
    ap.add_argument("--targets", type=float, nargs="+", default=[0.95, 0.99, 0.995])
    ap.add_argument("--lat-nq", type=int, default=500)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--probe-nq", type=int, default=64)
    ap.add_argument("--finalists", type=int, default=6)
    ap.add_argument("--prof-n", type=int, default=100)
    ap.add_argument("--pool-gib", type=float, default=1.0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    ds = Data(a.data)
    kth = ds.kth(10)
    grid = json.loads(a.grid.read_text())
    cands = [dict(mode="cpp", algo=t["algo"], itopk=t["itopk"], width=t["width"], team=t.get("team", 0),
                  maxit=t.get("maxit", 0), recall_full=t.get("recall_tie", t.get("recall")))
             for t in grid["table"] if t["itopk"] >= 10]
    out = Output(a.out, corpus=ds.name, method="cagra", api="cuVS C++ (cuvs::neighbors::cagra::search)",
                 graph=a.graph, fp16=True, batches=a.batches, targets=a.targets, lat_nq=a.lat_nq,
                 reps=a.reps, probe_nq=a.probe_nq, finalists=a.finalists, grid=str(a.grid),
                 protocol=__doc__, selection=__import__("tuning").__doc__, passes=LL.__doc__)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        cg = Cagra(ds, a.graph, a.pool_gib, stream)
        Qh = torch.from_numpy(ds.Qc).cuda().half().contiguous()
        bufs = {}

        def call_for(s, Q):
            if Q not in bufs:
                bufs[Q] = (torch.empty((Q, 10), dtype=torch.int32, device="cuda"),
                           torch.empty((Q, 10), dtype=torch.float32, device="cuda"))
            nb, dist = bufs[Q]
            assert s["algo"] in ALGO
            return lambda Qs: cg.search(Qs, nb, dist, s)

        def ids_for(nb):
            torch.cuda.synchronize()
            return nb.cpu().numpy().astype("int64")

        tune(cands, key=lambda s: (s["algo"], s["itopk"], s["width"], s["team"], s["maxit"]),
             call_for=call_for, ids_for=ids_for,
             make_batches=lambda Q, n: LL.make_batches(Qh, ds.nq, Q, n), measure=LL.measure,
             recall_of=lambda ids, idx: recall_timed(ds.Qc, ds.Xc, kth, ds.ip, ids, idx),
             batches=a.batches, targets=a.targets, probe_nq=a.probe_nq, lat_nq=a.lat_nq, reps=a.reps,
             finalists=a.finalists, prof_n=a.prof_n, label="cagra", log=lambda m: print(m, flush=True),
             dump=out.dump, out=out.data)
        cg.release()
    out.dump(final=True)


if __name__ == "__main__":
    main()
