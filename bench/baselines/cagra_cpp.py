"""cuVS CAGRA through its C++ API (csrc/cagra_lat.cu: cuvs::neighbors::cagra::search() called
directly, as in cuVS Bench), fp16 vectors and queries, on a given graph: CAGRA's own graph
(G_cagra64.npy), the tuned GPiPNN graph, or ours (G_swann.npy).

  sweep   whole-set curves: algo (single_cta, multi_cta) x itopk_size x search_width, one search
          call over the whole query set, warm-up then best of --repeats (host time of the call
          and one stream synchronize; the CUDA-event span of the best call is stored as ms_ev).
          (Figure frontier, Table attr rows 1 and 9, the same-graph comparison.) --save-ids
          writes the returned ids next to the output (<out>_ids.npz).
  grid    the whole-set recall table that Table 4's CAGRA tuning starts from (bench/table4/
          cagra_tune.py): algo x itopk x width x team_size x max_iterations.

Call shape: one raft::device_resources on a dedicated stream (reused), a pool workspace (grown by
the warm-up call), outputs preallocated once per setting, no synchronisation inside the call.
Graph rows with empty slots are filled by cycling the row's own neighbours (_util.full_rows).
Recall is the tie-aware recall@k of bench/common.py. Runs in the main environment (torch); the
extension is compiled against the cuVS wheels under CUVS_HOME (_cuvs_cpp.py).

usage:
  CUVS_HOME=... python cagra_cpp.py sweep --data $DATA/<c> --graph G_cagra64.npy --save-ids \\
      --out results/frontier/cuvs16_<c>_G_cagra64_cpp.json
  CUVS_HOME=... python cagra_cpp.py grid --data $DATA/<c> --graph G_cagra64.npy \\
      --out results/table4/<c>/cagra_grid.json
"""
import argparse
import itertools
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _cuvs_cpp import cagra_ext                                       # noqa: E402
from _util import Data, full_rows, recall, write_json                # noqa: E402

ALGO = {"single_cta": 0, "multi_cta": 1, "auto": 2}


class Cagra:
    """One index (fp16 corpus + graph on the device) behind one reused C++ handle."""

    def __init__(self, ds, graph, pool_gib=8.0, stream=None):
        self.m = cagra_ext()
        self.ds = ds
        self.X = torch.empty((ds.n, ds.d), dtype=torch.float16, device="cuda")
        for s in range(0, ds.n, 131072):
            self.X[s:s + 131072] = torch.from_numpy(np.ascontiguousarray(ds.Xc[s:s + 131072])).cuda().half()
        self.G = torch.from_numpy(full_rows(np.load(ds.root / graph)).astype(np.int32)).cuda().contiguous()
        self.stream = stream or torch.cuda.Stream()
        self.id = self.m.create(self.X, self.G, ds.ip, self.stream.cuda_stream, int(pool_gib * (1 << 30)))

    def search(self, Q16, nb, dist, s):
        """One search, no synchronisation (the caller synchronises self.stream)."""
        self.m.search(self.id, Q16, nb, dist, s["itopk"], s["width"], ALGO[s["algo"]], s.get("team", 0),
                      s.get("maxit", 0), False)
        return nb

    def release(self):
        self.m.release(self.id)


def whole(cg, Qh, s, k, repeats, warmup=1):
    nq = Qh.shape[0]
    nb = torch.empty((nq, k), dtype=torch.int32, device="cuda")
    ds = torch.empty((nq, k), dtype=torch.float32, device="cuda")
    st = cg.stream
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    with torch.cuda.stream(st):
        for _ in range(warmup):
            cg.search(Qh, nb, ds, s)
        st.synchronize()
        best = best_ev = None
        for _ in range(repeats):
            st.synchronize(); t0 = time.perf_counter(); e0.record(st)
            cg.search(Qh, nb, ds, s)
            e1.record(st); st.synchronize(); dt = (time.perf_counter() - t0) * 1e3
            if best is None or dt < best:
                best, best_ev = dt, e0.elapsed_time(e1)
    return best, best_ev, nb.cpu().numpy().astype(np.int64)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="mode", required=True)
    for m in ("sweep", "grid"):
        p = sub.add_parser(m)
        p.add_argument("--data", type=Path, required=True)
        p.add_argument("--graph", default="G_cagra64.npy")
        p.add_argument("--k", type=int, default=10)
        p.add_argument("--algo", nargs="+", default=["single_cta", "multi_cta"])
        p.add_argument("--pool-gib", type=float, default=8.0, help="workspace pool limit")
        p.add_argument("--out", type=Path, required=True)
    s = sub.choices["sweep"]
    s.add_argument("--itopk", type=int, nargs="+", default=[16, 32, 64, 96, 128, 192, 256, 384, 512, 768, 1024])
    s.add_argument("--width", type=int, nargs="+", default=[1, 2, 4, 8])
    s.add_argument("--repeats", type=int, default=5)
    s.add_argument("--save-ids", action="store_true")
    g = sub.choices["grid"]
    g.add_argument("--itopk", type=int, nargs="+", default=[16, 32, 64, 128, 256, 512])
    g.add_argument("--width", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64])
    g.add_argument("--team", type=int, nargs="+", default=[0, 8, 16, 32], help="team_size (0 = auto)")
    g.add_argument("--maxit", type=int, nargs="+", default=[0], help="max_iterations (0 = auto)")
    g.add_argument("--repeats", type=int, default=3)
    a = ap.parse_args()

    ds = Data(a.data)
    kth = ds.kth(a.k)
    Qh = torch.from_numpy(ds.Qc).cuda().half().contiguous()
    cg = Cagra(ds, a.graph, a.pool_gib)
    if a.mode == "sweep":
        grid = [dict(algo=al, itopk=it, width=w, team=0, maxit=0)
                for al, it, w in itertools.product(a.algo, a.itopk, a.width)]
    else:
        grid = [dict(algo=al, itopk=it, width=w, team=tm, maxit=mi)
                for al, it, w, tm, mi in itertools.product(a.algo, a.itopk, a.width, a.team, a.maxit)
                if not (al == "single_cta" and tm != 0) and it >= a.k]
    rows, saved = [], {}
    for i, s in enumerate(grid):
        key = f"{s['algo']}_{s['itopk']}_{s['width']}" + (f"_{s['team']}_{s['maxit']}" if a.mode == "grid" else "")
        try:
            ms, ms_ev, ids = whole(cg, Qh, s, a.k, a.repeats, warmup=3 if i == 0 else 1)
        except Exception as e:                       # settings cuVS refuses
            print("refused", key, type(e).__name__, str(e)[:100], flush=True)
            continue
        rec = recall(ds, ids, kth, a.k)
        rows.append(dict(s, recall=rec, recall_tie=rec, qps=ds.nq / (ms / 1e3), ms=ms, ms_ev=ms_ev))
        if a.save_ids if a.mode == "sweep" else False:
            saved[key] = ids.astype(np.int32)
        print(f"{key:28s} rec={rec:.4f} qps={rows[-1]['qps']:10.0f}", flush=True)
    cg.release()
    if saved:
        np.savez_compressed(str(a.out).replace(".json", "_ids.npz"), **saved)
    write_json(a.out, corpus=ds.name, method="cagra-cpp", api="cuVS C++ (cuvs::neighbors::cagra::search)",
               graph=a.graph, metric=ds.cuvs_metric, fp16=True, k=a.k, nq=ds.nq, pool_gib=a.pool_gib,
               repeats=a.repeats, **({"table": rows} if a.mode == "grid" else {"rows": rows}))


if __name__ == "__main__":
    main()
