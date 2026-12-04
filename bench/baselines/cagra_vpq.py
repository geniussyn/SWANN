"""cuVS CAGRA with VPQ-compressed vectors (the compression CAGRA ships), no rerank.

The graph is built exactly as the uncompressed baseline (cagra_build.py: degree 64,
intermediate 128, the corpus metric); VPQ search in cuVS 26.10 is L2 only, so the
VPQ index is that graph re-wrapped with metric sqeuclidean, which on unit-norm rows
orders candidates as inner product does. The dataset goes through cuVS's dataset
API (make_device_pq_dataset + cagra.update_dataset): pq_bits 8, pq_dim d/4 and d/8
(the only VPQ shapes this libcuvs instantiates for CAGRA search: pq_bits 8 and
d / pq_dim in {2, 4, 8}). Returned ids are ranked by the VPQ distance.

Measured: graph build time and peak device memory, compression time and peak, the
resident index after the fp32 corpus is dropped, and a search sweep (algo x itopk x
search_width, the whole query set per call, best of --repeats after a warm-up).
(Section "Compressed baselines", Table build "+ VPQ compression".) With an exact
rerank: cagra_vpq_rerank.py.

Runs in the cuVS environment (cuvs 26.10, cupy, numpy).

usage: python cagra_vpq.py --data $DATA/msmarco-oai3072 --out results/cagra_vpq_msmarco-oai3072.json
       [--subset N --nq M]   (smoke test: first N rows, M queries)
"""
import argparse
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np
import cupy as cp
from pylibraft.common import device_ndarray
from cuvs.neighbors import cagra
from cuvs.common import make_device_pq_dataset
from cuvs.preprocessing.quantize import pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _util import Data, recall, write_json            # noqa: E402

K = 10


class MemPoll:
    """Peak device-wide used memory (bytes) while active, sampled by a thread."""

    def __init__(self, dt=0.005):
        self.dt, self.peak, self.on, self.stop = dt, 0, False, False
        self.t = threading.Thread(target=self._run, daemon=True); self.t.start()

    @staticmethod
    def used():
        f, t = cp.cuda.runtime.memGetInfo(); return t - f

    def _run(self):
        cp.cuda.Device(0).use()
        while not self.stop:
            if self.on:
                self.peak = max(self.peak, self.used())
            time.sleep(self.dt)

    def start(self):
        self.peak = self.used(); self.on = True

    def end(self):
        time.sleep(3 * self.dt); self.on = False
        return max(self.peak, self.used())


def sync():
    cp.cuda.runtime.deviceSynchronize()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--pq", nargs="+", default=None, help="pq_bits:pq_dim pairs; default 8:d/4 8:d/8")
    ap.add_argument("--vq-centers", type=int, default=0, help="0 = cuVS default")
    ap.add_argument("--kmeans-iters", type=int, default=25)
    ap.add_argument("--itopk", type=int, nargs="+", default=[16, 32, 64, 96, 128, 192, 256, 384, 512, 768, 1024])
    ap.add_argument("--width", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--algo", nargs="+", default=["single_cta", "multi_cta"])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--subset", type=int, default=0, help="smoke: first N corpus rows")
    ap.add_argument("--nq", type=int, default=0, help="smoke: first M queries")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    ds = Data(a.data, nq=a.nq, subset=a.subset)
    n, d, nq = ds.n, ds.d, ds.nq
    specs = a.pq or [f"8:{d // 4}", f"8:{d // 8}"]
    Xc = ds.X()
    norms = np.linalg.norm(Xc[np.random.default_rng(0).choice(n, min(n, 20000), replace=False)], axis=1)
    if ds.ip and abs(norms - 1).max() > 1e-3:
        print("WARNING: rows are not unit norm; L2 VPQ is not rank-equivalent to IP here", flush=True)
    rec = dict(corpus=ds.name, method="cagra-vpq", n=n, d=d, nq=nq, subset=a.subset,
               graph_metric=ds.cuvs_metric, vpq_metric="sqeuclidean", graph_degree=64,
               intermediate_graph_degree=128,
               row_norm=dict(min=float(norms.min()), max=float(norms.max()), mean=float(norms.mean())),
               configs=[], rows=[])
    kth = ds.kth(K)

    mp = MemPoll(); sync(); base = MemPoll.used()
    Xd = device_ndarray(Xc); Qd = device_ndarray(ds.Qc); sync()
    rec["corpus_gib"] = Xc.nbytes / 2**30
    # graph build, exactly as the uncompressed baseline
    mp.start(); t = time.perf_counter()
    idx0 = cagra.build(cagra.IndexParams(metric=ds.cuvs_metric, graph_degree=64, intermediate_graph_degree=128), Xd)
    sync(); rec["graph_build_s"] = time.perf_counter() - t
    rec["graph_build_peak_gib"] = (mp.end() - base) / 2**30
    G = cp.asarray(idx0.graph).astype(cp.uint32).copy()          # own copy: from_graph does not copy
    del idx0; sync()
    for spec in specs:
        pb, pd = (int(v) for v in spec.split(":"))
        tag = f"pq{pd}b{pb}"
        cfg = dict(config=tag, pq_bits=pb, pq_dim=pd, pq_len=d // pd if pd else None,
                   code_gib=n * (pd * pb / 8) / 2**30)
        print("config", cfg, flush=True)
        try:
            if Xd is None:
                Xd = device_ndarray(Xc); sync()
            mp.start(); t = time.perf_counter()
            dset = make_device_pq_dataset(pq.PQDatasetParams(pq_bits=pb, pq_dim=pd, vq_n_centers=a.vq_centers,
                                                             kmeans_n_iters=a.kmeans_iters), Xd)
            sync(); cfg["compress_s"] = time.perf_counter() - t
            idx = cagra.from_graph(G, Xd, metric="sqeuclidean")
            cagra.update_dataset(idx, dset); sync()
            cfg["compress_peak_gib"] = (mp.end() - base) / 2**30
            cfg["build_s"] = rec["graph_build_s"] + cfg["compress_s"]
            Xd = None; cp.get_default_memory_pool().free_all_blocks(); sync()   # what is left is the index
            cfg["resident_index_gib"] = (MemPoll.used() - base - ds.Qc.nbytes) / 2**30
            cfg["graph_gib"] = G.nbytes / 2**30
            mp.start()
            for algo in a.algo:
                for it in a.itopk:
                    for w in a.width:
                        try:
                            sp = cagra.SearchParams(itopk_size=it, search_width=w, algo=algo)
                            best = None
                            for r in range(a.repeats + 1):
                                sync(); t0 = time.perf_counter()
                                _, nb = cagra.search(sp, idx, Qd, K)
                                sync(); dt = time.perf_counter() - t0
                                if r:
                                    best = dt if best is None else min(best, dt)
                            ids = cp.asarray(nb).get().astype(np.int64)
                        except Exception as e:
                            print("refused", tag, algo, it, w, type(e).__name__, str(e)[:120], flush=True)
                            continue
                        row = dict(config=tag, pq_bits=pb, pq_dim=pd, algo=algo, itopk=it, width=w,
                                   recall=recall(ds, ids, kth, K), qps=nq / best, ms=best * 1e3)
                        rec["rows"].append(row)
                        print(f"{tag} {algo:10s} itopk={it:4d} w={w} rec={row['recall']:.4f} "
                              f"qps={row['qps']:10.0f}", flush=True)
            cfg["search_peak_gib"] = (mp.end() - base) / 2**30
            cfg["status"] = "ok"
            del idx, dset; cp.get_default_memory_pool().free_all_blocks(); sync()
        except Exception as e:
            cfg.update(status="error", error=traceback.format_exc()[-1500:])
            print("config failed", tag, e, flush=True)
        rec["configs"].append(cfg)
    mp.stop = True
    write_json(a.out, **rec)


if __name__ == "__main__":
    main()
