"""Jasper (github.com/zikunw/jasper) as a baseline, and as the search engine of GPiPNN
in its paper's setting.

Subcommands (whole-set rows: the whole query set per call, best of --repeats after a
warm-up, timer around the search only; tie-aware recall@10):
  own       Jasper's own Vamana graph (R 64, alpha 1.2), its fp16 beam search and its
            RaBitQ arms (graph walk on b-bit RaBitQ estimates, final beam reranked
            exactly against the fp16 vectors). Records graph build time, out-degree
            and RaBitQ code build time (Table build "Jasper graph", "+ RaBitQ codes";
            Section "Compressed baselines").
  gpipnn    a GPiPNN graph (gpipnn_build.py) written into Jasper's graph file layout
            and searched with Jasper's fp16 beam search, without RaBitQ, as the PiPNN
            II paper evaluates GPiPNN (its Sec. 6 and App. F.1) (Figure frontier,
            the "paper" GPiPNN configuration).
  lowbatch  per-batch-size tuning (batch 1, 10) with p50/p95/p99, --source jasper
            (own graph) or gpipnn (Table lowb).
  mem       resident GPU memory of the own-graph index, fp16 and with RaBitQ-4 codes
            (Table build, "Res.").

Build metric: Jasper's inner-product distance is negative (-<a, b>) while its
RobustPrune assumes non-negative distances, so an inner-product build prunes to a
mean out-degree of about 5. Its own graph is therefore built with squared L2 on the
unit-norm rows, which ranks neighbours exactly as inner product does. The GPiPNN
graph is written with non-negative edge weights and searched in the corpus metric.

Requirements: Jasper's Python package (TVM-FFI extension) importable, e.g.
PYTHONPATH=<jasper>/python:<tvm-ffi site>; see build_jasper.sh. Main environment (torch).

usage:
  python jasper.py own      --data $DATA/<c> --out results/jasper_own_<c>.json
  python jasper.py gpipnn   --data $DATA/<c> --graph G_gpipnn_paper.npy --out results/gpipnn_paper_jasper_<c>.json
  python jasper.py lowbatch --data $DATA/<c> --source jasper --out results/lowb_jasper_<c>.json
  python jasper.py lowbatch --data $DATA/<c> --source gpipnn --graph G_gpipnn_paper.npy --out results/lowb_gpipnn_<c>.json
  python jasper.py mem      --data $DATA/<c> --out results/jasper_mem_<c>.json
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _util import Data, recall, tune, write_json     # noqa: E402

K = 10


# ----------------------------------------------------------------- Jasper's graph file layout
def node_dtype(d, R):
    """header 4 x u64 (file size, n, medoid, bytes per node); node: fp16 vector[d] |
    u8 edge count | u32 edges[R] | bf16 edge distances[R] (bytes per node 2d + 1 + 6R)."""
    return np.dtype([("v", "<f2", (d,)), ("c", "u1"), ("e", "<u4", (R,)), ("w", "<u2", (R,))])


def bf16(x):
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def write_jasper(path, X, G, ip, chunk=65536):
    """Write graph G (n x R, -1 padded) over X in Jasper's layout. Edges go in ascending
    distance (Jasper's own order); the entry point is the medoid (the point nearest the
    centroid; max <x, mean> on inner-product corpora), as in Jasper's builder."""
    n, d = X.shape; R = G.shape[1]
    dt = node_dtype(d, R)
    mean = X.mean(0, dtype=np.float64).astype(np.float32)
    best, med = None, 0
    for s in range(0, n, chunk):
        xb = np.asarray(X[s:s + chunk], dtype=np.float32)
        sc = -(xb @ mean) if ip else ((xb - mean) ** 2).sum(1)
        i = int(sc.argmin())
        if best is None or sc[i] < best:
            best, med = float(sc[i]), s + i
    with open(path, "wb") as f:
        np.array([32 + n * dt.itemsize, n, med, dt.itemsize], dtype="<u8").tofile(f)
        for s in range(0, n, chunk):
            e = min(s + chunk, n)
            xb = np.asarray(X[s:e], dtype=np.float32); g = np.asarray(G[s:e]).astype(np.int64)
            valid = g >= 0; gi = np.where(valid, g, 0)
            dist = np.empty(g.shape, np.float32)
            for j in range(R):                      # column-wise to bound memory at d = 4096
                y = np.asarray(X[gi[:, j]], dtype=np.float32)
                dist[:, j] = (1.0 - (xb * y).sum(1)) if ip else ((xb - y) ** 2).sum(1)
            dist[~valid] = np.inf
            o = np.argsort(dist, axis=1, kind="stable")
            gs = np.take_along_axis(gi, o, 1); dsorted = np.take_along_axis(dist, o, 1)
            cnt = valid.sum(1)
            rec = np.zeros(e - s, dt)
            rec["v"] = xb.astype(np.float16); rec["c"] = cnt
            rec["e"] = np.where(np.arange(R) < cnt[:, None], gs, 0).astype(np.uint32)
            rec["w"] = bf16(np.where(np.isfinite(dsorted), dsorted, 0))
            rec.tofile(f)
    return med, dt.itemsize


def outdeg_stats(g, d, R, tmp):
    """Save the graph, read the per-node edge counts on the CPU, delete the file."""
    p = tmp / f"jasper_outdeg_{os.getpid()}.jasper"
    try:
        g.save(str(p))
        h = np.fromfile(p, dtype="<u8", count=4)
        n, bpn = int(h[1]), int(h[3])
        m = np.memmap(p, dtype=np.uint8, mode="r", offset=32, shape=(n, bpn))
        c = np.asarray(m[:, 2 * d]).astype(np.int64)      # u8 count right after the fp16 vector
        del m
        return dict(mean=float(c.mean()), min=int(c.min()), median=float(np.median(c)), max=int(c.max()), R=R)
    except Exception as e:
        return dict(error=f"{type(e).__name__}: {str(e)[:200]}")
    finally:
        if p.exists():
            p.unlink()


def own_graph(jasper, ds, Xc, R, alpha, workspace, info, rebuild=False):
    """Jasper's own graph (squared L2 build), cached as <data>/jasper_l2_R<R>_a<alpha>.jasper;
    rebuild=True always builds (and times) it."""
    gp = ds.root / f"jasper_l2_R{R}_a{alpha}{'_sub%d' % ds.subset if ds.subset else ''}.jasper"
    if gp.exists() and not rebuild:
        info["build_s"] = None
        return jasper.Graph.load(str(gp), ds.d, n_neighbors=R, distance="l2"), gp
    Xh = torch.from_numpy(Xc).cuda().half().contiguous()
    torch.cuda.synchronize(); t = time.perf_counter()
    g = jasper.Graph.build(Xh, n_neighbors=R, distance="l2", alpha=alpha, workspace_budget=workspace)
    torch.cuda.synchronize(); info["build_s"] = time.perf_counter() - t
    del Xh; torch.cuda.empty_cache()
    if not gp.exists():
        g.save(str(gp))
    return g, gp


def whole_set(fn, Qh, bw, repeats):
    fn(Qh, bw); torch.cuda.synchronize()
    best = None
    for _ in range(repeats):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        ids, _ = fn(Qh, bw); torch.cuda.synchronize()
        dt = time.perf_counter() - t0; best = dt if best is None else min(best, dt)
    return best, ids


# ----------------------------------------------------------------- subcommands
def cmd_own(a, ds, jasper):
    Xc = ds.X(); kth = ds.kth(K); nq, d = ds.nq, ds.d
    Qh = torch.from_numpy(ds.Qc).cuda().half().contiguous()
    gib_graph = ds.n * a.R * 4 / 2**30; gib_vec = ds.n * d * 2 / 2**30
    info = dict(corpus=ds.name, method="jasper-own-graph", n=ds.n, d=d, nq=nq, R=a.R, alpha=a.alpha,
                distance="l2", subset=ds.subset, index_gib_graph=gib_graph, index_gib_vectors_fp16=gib_vec,
                rabitq={}, rows=[])
    g, gp = own_graph(jasper, ds, Xc, a.R, a.alpha, a.workspace, info, rebuild=True)
    info["outdeg"] = outdeg_stats(g, d, a.R, a.tmp)
    print("build", info["build_s"], "outdeg", info["outdeg"], flush=True)

    def sweep(arm, fn, gib):
        for bw in a.beam:
            try:
                best, ids = whole_set(fn, Qh, bw, a.repeats)
            except Exception as e:
                print("refused", arm, bw, type(e).__name__, str(e)[:100], flush=True)
                continue
            r = dict(arm=arm, beam_width=bw, recall=recall(ds, ids.long().cpu().numpy(), kth, K),
                     qps=nq / best, ms=best * 1e3, gib=gib)
            info["rows"].append(r)
            print(f"{arm:9s} bw={bw:4d} rec={r['recall']:.4f} qps={r['qps']:10.0f}", flush=True)

    sweep("fp16", lambda q, bw: g.search(q, k=K, beam_width=bw), gib_graph + gib_vec)
    for b in a.bits:
        torch.cuda.synchronize(); t = time.perf_counter()
        try:
            g.build_rabitq(bits=b); torch.cuda.synchronize()
        except Exception as e:
            info["rabitq"][b] = dict(error=str(e)[:200]); print("rabitq build refused", b, e, flush=True)
            continue
        info["rabitq"][b] = dict(build_s=time.perf_counter() - t, code_gib=ds.n * (d * b / 8 + 8) / 2**30)
        sweep(f"rabitq-{b}", lambda q, bw: g.search_rabitq(q, k=K, beam_width=bw),
              gib_graph + gib_vec + info["rabitq"][b]["code_gib"])
        g.free_rabitq(); torch.cuda.synchronize()
    g.free()
    write_json(a.out, **info)


def gpipnn_file(ds, graph, tmp, tag):
    G = np.load(ds.root / graph, mmap_mode="r")
    if ds.subset:
        G = np.where(np.asarray(G[:ds.subset]) < ds.subset, G[:ds.subset], -1)
    p = tmp / f"{ds.name}_{Path(graph).stem}_{tag}.jasper"
    t = time.perf_counter()
    med, bpn = write_jasper(p, ds.Xc, G, ds.ip)
    ginfo = ds.root / (Path(graph).stem + ".json")
    return p, G.shape[1], dict(graph=graph, R=G.shape[1], medoid=med, bytes_per_node=bpn,
                               convert_s=time.perf_counter() - t,
                               graph_info=json.loads(ginfo.read_text()) if ginfo.exists() else None)


def cmd_gpipnn(a, ds, jasper):
    kth = ds.kth(K)
    p, R, ginfo = gpipnn_file(ds, a.graph, a.tmp, "frontier")
    g = jasper.Graph.load(str(p), ds.d, n_neighbors=R, distance="ip" if ds.ip else "l2")
    Qh = torch.from_numpy(ds.Qc).cuda().half().contiguous()
    rows = []
    for bw in a.beam:
        try:
            best, ids = whole_set(lambda q, b: g.search(q, k=K, beam_width=b), Qh, bw, a.repeats)
        except Exception as e:
            print("refused", bw, type(e).__name__, str(e)[:100], flush=True)
            continue
        rows.append(dict(arm="fp16", beam_width=bw, recall=recall(ds, ids.long().cpu().numpy(), kth, K),
                         qps=ds.nq / best, ms=best * 1e3, gib=ds.n * (R * 4 + ds.d * 2) / 2**30))
        print(f"bw={bw:4d} rec={rows[-1]['recall']:.4f} qps={rows[-1]['qps']:10.0f}", flush=True)
    g.free(); p.unlink()
    write_json(a.out, corpus=ds.name, method="gpipnn+jasper-fp16", n=ds.n, d=ds.d, nq=ds.nq,
               distance="ip" if ds.ip else "l2", rows=rows, **ginfo)


def cmd_lowbatch(a, ds, jasper):
    Xc = ds.X(); kth = ds.kth(K); nq = ds.nq
    Qh = torch.from_numpy(ds.Qc).cuda().half().contiguous()
    info = dict(corpus=ds.name, method=f"jasper-lowbatch-{a.source}", source=a.source, n=ds.n, d=ds.d, nq=nq,
                subset=ds.subset)
    if a.source == "jasper":
        g, gp = own_graph(jasper, ds, Xc, a.R, a.alpha, a.workspace, info)
        info.update(R=a.R, alpha=a.alpha, distance="l2")
        arms = ["fp16"] + [f"rabitq-{b}" for b in a.bits]
    else:
        gp, R, ginfo = gpipnn_file(ds, a.graph, a.tmp, "lowbatch")
        g = jasper.Graph.load(str(gp), ds.d, n_neighbors=R, distance="ip" if ds.ip else "l2")
        info.update(distance="ip" if ds.ip else "l2", **ginfo)
        arms = ["fp16"]

    def fn(arm):
        return (lambda q, bw: g.search(q, k=K, beam_width=bw)) if arm == "fp16" else \
               (lambda q, bw: g.search_rabitq(q, k=K, beam_width=bw))

    frontier, rows, rq = [], [], {}
    for arm in arms:
        if arm.startswith("rabitq"):
            b = int(arm.split("-")[1]); t = time.perf_counter()
            g.build_rabitq(bits=b); torch.cuda.synchronize(); rq[b] = time.perf_counter() - t
        f = fn(arm); table = []
        for bw in a.beam:
            try:
                best, ids = whole_set(f, Qh, bw, 3)
            except Exception as e:
                print("refused", arm, bw, type(e).__name__, str(e)[:100], flush=True)
                continue
            rec = recall(ds, ids.long().cpu().numpy(), kth, K)
            frontier.append(dict(arm=arm, beam_width=bw, recall=rec, qps=nq / best, ms=best * 1e3))
            table.append(dict(arm=arm, beam_width=bw, recall=rec, qps=nq / best))
            print(f"{arm:9s} bw={bw:4d} rec={rec:.4f} qps={nq / best:10.0f}", flush=True)
        rows += tune(table, lambda s, f=f: (lambda Qs: f(Qs, s["beam_width"])),
                     lambda qi: Qh[torch.from_numpy(np.asarray(qi)).cuda()].contiguous(), torch.cuda.synchronize,
                     nq, a.batches, a.targets, finalists=a.finalists, repeats=a.lat_repeats, lat_nq=a.lat_nq,
                     log=lambda m, arm=arm: print(arm, m, flush=True))
        if arm.startswith("rabitq"):
            g.free_rabitq(); torch.cuda.synchronize()
    g.free()
    if a.source == "gpipnn":
        gp.unlink()
    write_json(a.out, **info, rabitq_build_s=rq, frontier=frontier, rows=rows)


def cmd_mem(a, ds, jasper):
    def used():
        torch.cuda.synchronize(); torch.cuda.empty_cache()
        f, t = torch.cuda.mem_get_info(); return t - f

    Qh = torch.from_numpy(ds.Qc).cuda().half().contiguous()
    res = dict(corpus=ds.name, method="jasper-mem", n=ds.n, d=ds.d, R=a.R, alpha=a.alpha, distance="l2")
    gp = ds.root / f"jasper_l2_R{a.R}_a{a.alpha}.jasper"
    if not gp.exists():
        g, gp = own_graph(jasper, ds, ds.X(), a.R, a.alpha, a.workspace, res)
        g.free(); del g
    GiB = 2**30
    base = used()                                     # queries are uploaded before the baseline
    g = jasper.Graph.load(str(gp), ds.d, n_neighbors=a.R, distance="l2"); m1 = used()
    g.search(Qh, k=K, beam_width=a.beam); m2 = used()
    g.build_rabitq(bits=a.bits_mem); m3 = used()
    g.search_rabitq(Qh, k=K, beam_width=a.beam); m4 = used()
    res.update(graph_fp16_gib=(m1 - base) / GiB, after_search_gib=(m2 - base) / GiB,
               rabitq_codes_gib=(m3 - m2) / GiB, fp16_plus_rabitq_gib=(m3 - base) / GiB,
               after_rq_search_gib=(m4 - base) / GiB, file_bytes=gp.stat().st_size,
               analytic=dict(graph_gib=ds.n * a.R * 4 / GiB, vectors_fp16_gib=ds.n * ds.d * 2 / GiB,
                             rabitq_code_gib=ds.n * (ds.d * a.bits_mem / 8 + 8) / GiB))
    g.free_rabitq(); g.free()
    write_json(a.out, **res)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("own", "gpipnn", "lowbatch", "mem"):
        p = sub.add_parser(c)
        p.add_argument("--data", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--tmp", type=Path, default=None, help="scratch directory for graph files (default: --data)")
        p.add_argument("--R", type=int, default=64)
        p.add_argument("--alpha", type=float, default=1.2)
        p.add_argument("--workspace", default="20GB", help="Jasper's build workspace budget")
        p.add_argument("--subset", type=int, default=0, help="smoke test: first N rows (and 200 queries)")
        p.add_argument("--beam", type=int, nargs="+",
                       default=[10, 12, 16, 20, 24, 32, 40, 48, 64, 80, 96, 128, 160, 192, 256, 320, 384, 512,
                                768, 1024] if c == "own" else [10, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512])
        p.add_argument("--repeats", type=int, default=3)
    sub.choices["own"].add_argument("--bits", type=int, nargs="+", default=[2, 4, 8])
    sub.choices["gpipnn"].add_argument("--graph", default="G_gpipnn_paper.npy")
    lb = sub.choices["lowbatch"]
    lb.add_argument("--source", choices=["jasper", "gpipnn"], default="jasper")
    lb.add_argument("--graph", default="G_gpipnn_paper.npy", help="--source gpipnn: graph file in --data")
    lb.add_argument("--bits", type=int, nargs="+", default=[4])
    lb.add_argument("--batches", type=int, nargs="+", default=[1, 10])
    lb.add_argument("--targets", type=float, nargs="+", default=[0.95, 0.99, 0.995])
    lb.add_argument("--lat-nq", type=int, default=2000)
    lb.add_argument("--finalists", type=int, default=3)
    lb.add_argument("--lat-repeats", type=int, default=5)
    sub.choices["mem"].add_argument("--bits-mem", type=int, default=4)
    sub.choices["mem"].set_defaults(beam=64)
    a = ap.parse_args()
    if a.cmd == "mem" and isinstance(a.beam, list):
        a.beam = a.beam[0]
    here = str(Path(__file__).resolve().parent)    # this file is jasper.py too: import the package, not it
    saved = sys.path[:]
    sys.path[:] = [p for p in sys.path if p not in ("", here) and Path(p).resolve() != Path(here)]
    import jasper                                   # Jasper's Python package (see the module docstring)
    sys.path[:] = saved
    ds = Data(a.data, nq=200 if a.subset else 0, subset=a.subset)
    a.tmp = a.tmp or ds.root
    a.tmp.mkdir(parents=True, exist_ok=True)
    {"own": cmd_own, "gpipnn": cmd_gpipnn, "lowbatch": cmd_lowbatch, "mem": cmd_mem}[a.cmd](a, ds, jasper)


if __name__ == "__main__":
    main()
