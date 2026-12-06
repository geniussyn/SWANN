"""SWANN rows of Table 4 (and of the DBPedia-OpenAI table in the appendix): SWANN tuned per batch
size and recall target, separately with claims at evaluation and at expansion, in the selection
protocol of tuning.py and the timing passes of latlib.py.

Path: 4-bit codes scored with SynQ on int8 MMAs (scoring "mma") + fp16 rerank of the best `depth`
queue entries, the graph from bench/build_graph.py (G_swann.npy), the P = 4096 random seed pool
(seed 0) with the V nearest entries as seeds, the shared bound and claims -- bench/swann_sweep.py's
Searcher. Seed selection, query rotation, search and rerank are inside the timer.

Candidate grid: the whole-set recall tables of bench/swann_lowbatch.py, one run per claim mode
(--grid; L {10,12,16,32,64} x V x eps {0..0.2, -1} at B = 64, plus V = 1 with L {10..512} and
B = 4096, which is one branch per query and so the same code in both modes: mode "V1").

usage:
  python bench/table4/swann_tune.py --data $DATA/msmarco-oai3072 \\
      --grid results/table4/msmarco-oai3072/swann_grid_evaluation.json \\
             results/table4/msmarco-oai3072/swann_grid_expansion.json \\
      --out results/table4/msmarco-oai3072/swann.json
"""
import argparse
from pathlib import Path

import torch

from common4 import BENCH, Output, load_grid, recall_timed, variant   # noqa: F401  (sets sys.path)
import latlib as LL                                          # noqa: E402
from tuning import tune                                      # noqa: E402
from common import Dataset                                   # noqa: E402
from swann import engine as E                                # noqa: E402
from swann_sweep import Searcher                             # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--graph", default="G_swann.npy")
    ap.add_argument("--grid", type=Path, nargs="+", required=True, help="swann_lowbatch.py outputs")
    ap.add_argument("--modes", nargs="+", default=["evaluation", "expansion"],
                    help="claim modes to tune (also share, none, and <mode>|tauoff for grids run with "
                         "--no-bound)")
    ap.add_argument("--scoring", default="mma", choices=["mma", "dp4a", "float", "fp16mma"])
    ap.add_argument("--P", type=int, default=4096)
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 10])
    ap.add_argument("--targets", type=float, nargs="+", default=[0.95, 0.99, 0.995])
    ap.add_argument("--lat-nq", type=int, default=500)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--probe-nq", type=int, default=64)
    ap.add_argument("--finalists", type=int, default=6)
    ap.add_argument("--prof-n", type=int, default=100)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    ds = Dataset(a.data)
    sr = Searcher(ds, a.graph, "4bit", a.scoring, a.P, 10)
    cands = [s for s in load_grid(a.grid, a.modes) if s["L"] >= 10]
    out = Output(a.out, corpus=ds.name, method="swann", graph=a.graph, P=a.P, scoring=a.scoring,
                 modes=a.modes, batches=a.batches, targets=a.targets, lat_nq=a.lat_nq, reps=a.reps,
                 probe_nq=a.probe_nq, finalists=a.finalists, grid=[str(p) for p in a.grid],
                 protocol=__doc__, selection=__import__("tuning").__doc__, passes=LL.__doc__)

    def call_for(s, Q):
        claim, bound = variant(s["mode"])

        def call(Qs):
            sr.claim, sr.bound = claim, bound
            return sr.run(Qs, s["V"], s["L"], s["eps"], s["B"], s["depth"])[0]
        return call

    def release():
        E.reset_cache_workspace()
        torch.cuda.empty_cache()

    tune(cands, key=lambda s: (s["mode"], s["V"], s["L"], s["eps"], s["B"], s["depth"]),
         call_for=call_for, ids_for=lambda o: o.cpu().numpy(),
         make_batches=lambda Q, n: LL.make_batches(sr.Q, sr.nq, Q, n), measure=LL.measure,
         recall_of=lambda ids, idx: recall_timed(ds.Qc, sr.Xc, sr.kth, ds.ip, ids, idx),
         batches=a.batches, targets=a.targets, probe_nq=a.probe_nq, lat_nq=a.lat_nq, reps=a.reps,
         finalists=a.finalists, prof_n=a.prof_n, release=release, v1_reference=True, label="swann",
         log=lambda m: print(m, flush=True), dump=out.dump, out=out.data)
    out.dump(final=True)


if __name__ == "__main__":
    main()
