"""cuVS CAGRA-VPQ with an exact fp16 rerank ("VPQ+rerank" in the paper).

Same index as cagra_vpq.py: CAGRA's graph (default <data>/G_cagra64.npy from
cagra_build.py; --build rebuilds it) re-wrapped with metric sqeuclidean and its
dataset replaced by a VPQ dataset (pq_bits 8, pq_dim d/4 and d/8). The VPQ search
returns k' = k * m candidates (m = --refine) and cuvs.neighbors.refine re-scores
them exactly against an fp16 copy of the corpus kept on the GPU (--rr-dtype fp32
keeps fp32), keeping the top k; if refine refuses a configuration, the same rerank
runs as a CuPy gather + dot (recorded per row as rerank="cupy"). Settings with
itopk < k' are skipped. The timer covers VPQ search + rerank.

  default  the whole query set per call, best of --repeats after a warm-up
           (Section "Compressed baselines").
  --lowb   per-batch-size tuning (batch 1, 10; targets 0.95, 0.99): p50/p95/p99
           over --lat-nq queries (Table lowb, "VPQ+rerank").

Runs in the cuVS environment (cuvs 26.10, cupy, numpy).

usage: python cagra_vpq_rerank.py --data $DATA/<c> --out results/cagra_vpq_rr_<c>.json
       python cagra_vpq_rerank.py --data $DATA/<c> --lowb --out results/lowb_cagravpq_<c>.json
"""
import argparse
import itertools
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import cupy as cp
from pylibraft.common import device_ndarray
from cuvs.neighbors import cagra, refine as cuvs_refine
from cuvs.common import make_device_pq_dataset
from cuvs.preprocessing.quantize import pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _util import Data, full_rows, recall, tune, write_json     # noqa: E402
from cagra_vpq import MemPoll, sync                              # noqa: E402

K = 10


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--graph", default="G_cagra64.npy")
    ap.add_argument("--build", action="store_true", help="rebuild the CAGRA graph instead of loading --graph")
    ap.add_argument("--pq", nargs="+", default=None, help="pq_bits:pq_dim pairs; default 8:d/4 8:d/8")
    ap.add_argument("--vq-centers", type=int, default=0)
    ap.add_argument("--kmeans-iters", type=int, default=25)
    ap.add_argument("--refine", type=int, nargs="+", default=[2, 4, 8, 16])
    ap.add_argument("--rr-dtype", choices=["fp16", "fp32"], default="fp16")
    ap.add_argument("--itopk", type=int, nargs="+", default=[32, 64, 96, 128, 192, 256, 384, 512])
    ap.add_argument("--width", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--algo", nargs="+", default=["single_cta", "multi_cta"])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--lowb", action="store_true")
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 10])
    ap.add_argument("--targets", type=float, nargs="+", default=[0.95, 0.99])
    ap.add_argument("--lat-nq", type=int, default=2000)
    ap.add_argument("--finalists", type=int, default=3)
    ap.add_argument("--lat-repeats", type=int, default=5)
    ap.add_argument("--subset", type=int, default=0)
    ap.add_argument("--nq", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    ds = Data(a.data, nq=a.nq, subset=a.subset)
    n, d, nq = ds.n, ds.d, ds.nq
    specs = a.pq or [f"8:{d // 4}", f"8:{d // 8}"]
    Xc, Qc = ds.X(), ds.Qc
    kth = ds.kth(K)
    rec = dict(corpus=ds.name, method="cagra-vpq+refine", n=n, d=d, nq=nq, subset=a.subset,
               graph_metric=ds.cuvs_metric, vpq_metric="sqeuclidean", rerank_metric=ds.cuvs_metric,
               rerank_dtype=a.rr_dtype, graph_degree=64, intermediate_graph_degree=128,
               configs=[], rows=[], table=[])

    base = MemPoll.used()
    Xd = device_ndarray(Xc); Qd = device_ndarray(Qc)
    Qh = device_ndarray(Qc.astype(np.float16)) if a.rr_dtype == "fp16" else Qd
    sync()
    if a.build or a.subset:
        t = time.perf_counter()
        idx0 = cagra.build(cagra.IndexParams(metric=ds.cuvs_metric, graph_degree=64,
                                             intermediate_graph_degree=128), Xd)
        sync(); rec["graph_build_s"] = time.perf_counter() - t
        G = cp.asarray(idx0.graph).astype(cp.uint32).copy(); del idx0
        rec["graph_source"] = "built here"
    else:
        G = cp.asarray(full_rows(np.load(a.data / a.graph))); rec["graph_source"] = a.graph
    sync()
    qbytes = Qc.nbytes + (Qc.nbytes // 2 if a.rr_dtype == "fp16" else 0)

    for spec in specs:
        pb, pd = (int(v) for v in spec.split(":"))
        tag = f"pq{pd}b{pb}"
        cfg = dict(config=tag, pq_bits=pb, pq_dim=pd, code_gib=n * (pd * pb / 8) / 2**30, graph_gib=G.nbytes / 2**30,
                   rerank_copy_gib=n * d * (2 if a.rr_dtype == "fp16" else 4) / 2**30)
        try:
            if Xd is None:
                Xd = device_ndarray(Xc); sync()
            t = time.perf_counter()
            dset = make_device_pq_dataset(pq.PQDatasetParams(pq_bits=pb, pq_dim=pd, vq_n_centers=a.vq_centers,
                                                             kmeans_n_iters=a.kmeans_iters), Xd)
            sync(); cfg["compress_s"] = time.perf_counter() - t
            idx = cagra.from_graph(G, Xd, metric="sqeuclidean")
            cagra.update_dataset(idx, dset); sync()
            if a.rr_dtype == "fp16":
                Xr = device_ndarray(Xc.astype(np.float16)); Xd = None
            else:
                Xr = Xd; Xd = None
            cp.get_default_memory_pool().free_all_blocks(); sync()
            cfg["resident_index_gib"] = (MemPoll.used() - base - qbytes) / 2**30
            print("config", cfg, flush=True)
            mode = {"rr": "refine"}

            def full(sp, Qs, Qhs, kk):
                _, nb = cagra.search(sp, idx, Qs, kk)
                cand = cp.asarray(nb).astype(cp.int64)
                if mode["rr"] == "refine":
                    try:
                        _, ii = cuvs_refine.refine(Xr, Qhs, cand, k=K, metric=ds.cuvs_metric)
                        return ii
                    except Exception as e:
                        print("refine refused, cupy rerank:", type(e).__name__, str(e)[:120], flush=True)
                        mode["rr"] = "cupy"
                Xa = cp.asarray(Xr); qa = cp.asarray(Qhs).astype(cp.float32)
                out = cp.empty((cand.shape[0], K), dtype=cp.int64)
                for s in range(0, cand.shape[0], 256):
                    c = cand[s:s + 256]
                    V = Xa[cp.clip(c, 0, None)].astype(cp.float32)
                    sc = cp.einsum("qkd,qd->qk", V, qa[s:s + 256])
                    if not ds.ip:
                        sc = 2 * sc - (V * V).sum(-1)
                    sc[c < 0] = -cp.inf
                    o = cp.argsort(-sc, axis=1)[:, :K]
                    out[s:s + 256] = cp.take_along_axis(c, o, 1)
                return out

            settings = [(algo, it, w, m) for algo, it, w, m in itertools.product(a.algo, a.itopk, a.width, a.refine)
                        if it >= K * m]
            for algo, it, w, m in settings:
                kk = K * m
                try:
                    sp = cagra.SearchParams(itopk_size=it, search_width=w, algo=algo)
                    best = None
                    for r in range(a.repeats + 1):
                        sync(); t0 = time.perf_counter()
                        ii = full(sp, Qd, Qh, kk)
                        sync(); dt = time.perf_counter() - t0
                        if r:
                            best = dt if best is None else min(best, dt)
                    ids = cp.asarray(ii).get().astype(np.int64)
                except Exception as e:
                    print("refused", tag, algo, it, w, m, type(e).__name__, str(e)[:120], flush=True)
                    continue
                row = dict(config=tag, pq_bits=pb, pq_dim=pd, algo=algo, itopk=it, width=w, refine=m, kprime=kk,
                           rerank=mode["rr"], recall=recall(ds, ids, kth, K), qps=nq / best, ms=best * 1e3)
                (rec["table"] if a.lowb else rec["rows"]).append(row)
                print(f"{tag} {algo:10s} itopk={it:4d} w={w} m={m:2d} rec={row['recall']:.4f} "
                      f"qps={row['qps']:10.0f}", flush=True)

            if a.lowb:
                def upload(qi):
                    q = device_ndarray(np.ascontiguousarray(Qc[qi]))
                    h = device_ndarray(np.ascontiguousarray(Qc[qi].astype(np.float16))) if a.rr_dtype == "fp16" else q
                    return q, h

                def make_run(s):
                    sp = cagra.SearchParams(itopk_size=s["itopk"], search_width=s["width"], algo=s["algo"])
                    return lambda b: full(sp, b[0], b[1], s["kprime"])

                rec["rows"] += tune([r for r in rec["table"] if r["config"] == tag], make_run, upload, sync, nq,
                                    a.batches, a.targets, finalists=a.finalists, repeats=a.lat_repeats,
                                    lat_nq=a.lat_nq, group=lambda s: s["algo"], cycle_lat_nq=True,
                                    log=lambda m_: print(tag, m_, flush=True))
            cfg["status"] = "ok"
            del idx, dset, Xr; cp.get_default_memory_pool().free_all_blocks(); sync()
        except Exception as e:
            cfg.update(status="error", error=traceback.format_exc()[-1500:])
            print("config failed", tag, e, flush=True)
        rec["configs"].append(cfg)
    write_json(a.out, **rec)


if __name__ == "__main__":
    main()
