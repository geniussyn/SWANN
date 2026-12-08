"""SWANN's whole-query-set frontier: recall@k and throughput over a (V, L, eps, rerank depth) grid.

The measurement behind Figure "frontier" (and its A100 row), Figure "MRL" (truncated MS MARCO-Qwen
corpora), Figure "scale" (--host), the storage-format ablation (--format fp32 / fp16 / 4bit and
--scoring float), rows 2-8 of Table "attr" (see attribution.py), the random-seed comparison
(--seeds random) and the k = 100 throughput (--k 100).

Protocol (every number in the paper's frontiers): the P = 4096 seed pool (seed 0), the coordinated
arm (shared distance table with claims, shared bound, eps stop), the whole query set submitted as
one batch (split only so the per-query visited tables stay within 8 GB), best of --repeats after
one warm-up, tie-aware recall@k. The timer holds seed selection, the query rotation (4-bit), the
search and the fp16 rerank (4-bit). Claims are at evaluation (--claim evaluation, the paper's
whole-set mode); --claim expansion gives the other mode (the claim-mode comparison), and
--claim share / none and --no-bound the coordination variants of Table "coord" (distance sharing
without claims, no shared table; the shared bound tau off).

Formats: "4bit" stores 4-bit codes of the rotated vectors plus an fp16 rerank copy; --scoring
selects how the codes are scored: "mma" (SynQ on int8 Tensor Cores, SWANN), "dp4a" (the same
integer score on CUDA cores), "float" (codes unpacked to floats: the 4-bit CUDA-core variant).
"fp16" and "fp32" are the CUDA-core variants with exact distances. The 4-bit path is inner product
only, so an L2 corpus is lifted: with x and q centred on the corpus mean, x'' = [x, s(|x|^2 - c), 0]
and q'' = [2q, -1/s, 0] / (|q|^2 + c), hence 1 - <q'', x''> = |q - x|^2 / (|q|^2 + c) >= 0 per query,
s = min(0.5, 1 / sqrt(2 std(|x|^2))); the rerank is plain L2 on the fp16 vectors.

--host keeps the fp32 corpus in host memory and uploads only the searched form (4-bit codes packed
in pieces with one rotation and one clip point, plus the fp16 rerank copy; or fp16): the scale
study up to 8.84M vectors (inner-product corpora only).

usage: python bench/swann_sweep.py --data $DATA/msmarco-oai3072 --graph G_swann.npy --L 10 --out results/sweep.json
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

from common import Dataset, exact_scores_fp64, recall, write_json
from swann import engine as E, seeds as S

LS = 0.5             # cap on the scale of the L2 -> IP lift coordinate
PIECE = 250_000      # --host: rows per host-to-device piece
V_GRID = [1, 2, 3, 4, 6, 8, 12, 16, 32, 64, 128]
EPS_GRID = [0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, -1]


class Searcher:
    """One corpus, graph and stored format, searched with the paper's protocol.

    select(Qs, V) and search(Qs, seeds, ...) are the two timed parts; the scripts time them
    (swann_sweep.py with a sync between, to report the selection time separately)."""

    def __init__(self, ds, graph, fmt="4bit", scoring="mma", P=4096, k=10, host=False,
                 claim="evaluation", bound=True):
        self.ds, self.fmt, self.scoring, self.k, self.host = ds, fmt, scoring, k, host
        self.claim, self.bound = claim, bound
        self.ip = ds.ip
        self.metric = E.METRIC_IP if ds.ip else E.METRIC_L2
        n = int(ds.man.get("n", ds.n))
        self.Xc = ds.Xc[:n]
        self.n, self.d, self.nq = n, ds.d, ds.nq
        self.Q = ds.Q()
        self.G = ds.graph(graph)
        self.graph = graph
        self.deg = E.graph_degrees(self.G)
        pool = np.sort(np.random.default_rng(0).choice(n, size=P, replace=False))
        self.pt = torch.from_numpy(pool.astype(np.int64)).cuda()
        self.P = P
        E.set_scoring(scoring if fmt == "4bit" else "float")
        if host:
            if not ds.ip:
                raise ValueError("--host supports inner-product corpora only")
            self.kth = self._kth_host()
            self.Vp = torch.from_numpy(np.ascontiguousarray(self.Xc[pool])).cuda().contiguous()
            self._prep_host()
        else:
            X = ds.X()
            self.kth = ds.kth(k, X=X, Q=self.Q)
            self.Vp = S.pool_vectors(X, self.pt)
            self._prep(X)
            del X
        torch.cuda.empty_cache()

    # ------------------------------------------------------------ formats
    def _prep(self, X):
        self.Xs = self.xs = self.rot = self.Xr = None
        if self.fmt == "fp32":
            self.Xs = X
            self.mem = X.numel() * 4 / 2**30
            return
        if self.fmt == "fp16":
            self.Xs = X.half().contiguous()
            self.mem = self.Xs.numel() * 2 / 2**30
            return
        d = self.d
        self.Xr = X.half().contiguous()                       # rerank copy, on the GPU
        if self.ip:
            Xl, self.dl = X, d
        else:                                                 # lift L2 to IP
            tc = self.scoring != "float"
            self.dl = (d + 1 + 127) // 128 * 128 if tc else (d + 1 + 31) // 32 * 32
            self.mu = X.mean(0)
            Xm = X - self.mu
            n2 = (Xm * Xm).sum(1)
            self.cN = n2.mean()
            self.LS = min(LS, float(1.0 / torch.sqrt(2 * n2.std())))
            Xl = torch.zeros((X.shape[0], self.dl), device="cuda")
            Xl[:, :d] = Xm
            Xl[:, d] = self.LS * (n2 - self.cN)
            del Xm, n2
        self.Xs, self.xs, self.rot = E.pack_narrow(Xl.contiguous(), 4)
        del Xl
        self.mem = (self.Xs.numel() + self.xs.numel() * 4 + self.Xr.numel() * 2) / 2**30

    def _upload(self, dtype):
        out = torch.empty((self.n, self.d), dtype=dtype, device="cuda")
        npd = np.float16 if dtype == torch.float16 else np.float32
        for s in range(0, self.n, PIECE):
            out[s:s + PIECE] = torch.from_numpy(np.asarray(self.Xc[s:s + PIECE], dtype=npd)).cuda()
        return out

    def _prep_host(self):
        self.Xs = self.xs = self.rot = self.Xr = None
        self.dl = self.d
        if self.fmt in ("fp16", "fp32"):
            dt = torch.float16 if self.fmt == "fp16" else torch.float32
            self.Xs = self._upload(dt)
            self.mem = self.n * self.d * (2 if self.fmt == "fp16" else 4) / 2**30
            return
        n, d = self.n, self.d
        g = torch.Generator(device="cpu").manual_seed(0)
        rot = torch.linalg.qr(torch.randn(d, d, generator=g).cuda())[0]
        first = torch.from_numpy(np.ascontiguousarray(self.Xc[:min(n, 200_000)])).cuda()
        clip = E._best_clip(first, rot)
        del first
        P4 = torch.empty((n, d // 2), dtype=torch.uint8, device="cuda")
        xs = torch.empty(n, dtype=torch.float32, device="cuda")
        for s in range(0, n, PIECE):
            c = torch.from_numpy(np.ascontiguousarray(self.Xc[s:s + PIECE])).cuda()
            p, sc, _ = E.pack_narrow(c, 4, rot=rot, clip=clip)
            P4[s:s + len(c)], xs[s:s + len(c)] = p, sc
            del c, p, sc
        torch.cuda.empty_cache()
        self.Xs, self.xs, self.rot = P4, xs, rot
        self.Xr = self._upload(torch.float16)
        self.mem = (P4.numel() + xs.numel() * 4 + self.Xr.numel() * 2) / 2**30

    def _kth_host(self, extra=64):
        """fp64 k-th best score against the host corpus, in pieces (inner product)."""
        k, bv, bi = self.k, None, None
        for s in range(0, self.n, PIECE):
            Xb = torch.from_numpy(np.ascontiguousarray(self.Xc[s:s + PIECE])).cuda()
            v, i = torch.topk(self.Q @ Xb.T, k + extra, dim=1)
            i += s
            del Xb
            if bv is None:
                bv, bi = v, i
            else:
                v2, j = torch.topk(torch.cat([bv, v], 1), k + extra, dim=1)
                bi = torch.gather(torch.cat([bi, i], 1), 1, j)
                bv = v2
        f = exact_scores_fp64(self.ds.Qc, self.Xc, bi.cpu().numpy(), True)
        return -np.sort(-f, axis=1)[:, k - 1]

    def gib(self):
        return self.mem + self.G.numel() * 4 / 2**30

    def lift(self, Qs):
        if self.ip:
            return Qs
        Ql = torch.zeros((Qs.shape[0], self.dl), device="cuda")
        Qm = Qs - self.mu
        Ql[:, :self.d] = 2 * Qm
        Ql[:, self.d] = -1.0 / self.LS
        # per-query scale so 1 - <q'', x''> = |q - x|^2 / (|q|^2 + c) >= 0
        return (Ql / ((Qm * Qm).sum(1, keepdim=True) + self.cN)).contiguous()

    # ------------------------------------------------------------ search
    def select(self, Qs, V):
        ent = S.select_nearest(Qs, self.Vp, V, metric=self.metric)
        return self.pt[ent].to(torch.int32)

    def search(self, Qs, seeds, L, eps, B=64, depth=32):
        """Search (+ rotation and rerank for 4-bit). Returns (ids on the GPU, state)."""
        kw = dict(k=self.k, L=L, B=B, stop_eps=eps, shared_cache=True, shared_bound=self.bound,
                  exclusive=True, elide_visited=True, deg=self.deg, claim=self.claim)
        if self.fmt != "4bit":
            ids, _, st = E.search(self.Xs, self.G, Qs, seeds, metric=self.metric, **kw)
            return ids, st
        Qr = E.rotate_queries(self.lift(Qs), self.rot)
        _, _, st = E.search(self.Xs, self.G, Qr, seeds, metric=E.METRIC_IP,
                            xscale=self.xs, xbits=4, merge=False, **kw)
        ids = E.rerank(st, self.Xr, Qs, k=self.k, depth=depth, metric=self.metric)
        return ids, st

    def run(self, Qs, V, L, eps, B=64, depth=32):
        return self.search(Qs, self.select(Qs, V), L, eps, B, depth)

    def chunk(self, V, B=64, wide=False):
        """Queries per launch: the per-query visited tables (V = 1) stay within 8 GB. wide=True
        also bounds the shared tables and queues of very wide V (small-batch tuning)."""
        D = self.G.shape[1]
        H = 1 if (V > 1 and self.claim == "evaluation") else E.visited_size(B, D)
        cq = max(1, min(self.nq, int(8e9 // (V * H * 4))))
        if wide:
            cache = 8 * min(E.next_pow2(int(2 * (1 + V * (1 + B * D) / 4.0))), 1 << 20) if V > 1 else 0
            per_q = V * H * 4 + cache + V * 64 * 14
            if cq * per_q > 40e9:
                cq = max(1, int(40e9 // per_q))
        return cq

    def recall(self, got):
        return recall(self.ds, got, self.kth, self.k)

    def per_query_recall(self, got):
        f = exact_scores_fp64(self.ds.Qc, self.Xc, got, self.ip)
        tol = 1e-9 + 1e-7 * np.abs(self.kth)
        return (f >= (self.kth - tol)[:, None]).sum(1) / self.k


def random_seeds(n, nq, V, rng_seed=0):
    """[nq, V] int32 corpus ids drawn uniformly, distinct within a row, fixed rng."""
    rng = np.random.default_rng(rng_seed + 1000 * V)
    R = rng.integers(0, n, size=(nq, V))
    for i in range(nq):
        while len(np.unique(R[i])) < V:
            R[i] = rng.choice(n, size=V, replace=False)
    return torch.from_numpy(R.astype(np.int32)).cuda().contiguous()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True, help="dataset directory")
    ap.add_argument("--graph", default="G_swann.npy", help="graph file in the dataset directory")
    ap.add_argument("--format", nargs="+", default=["4bit"], choices=["4bit", "fp16", "fp32"])
    ap.add_argument("--scoring", default="mma", choices=["mma", "dp4a", "float"],
                    help="4-bit scoring: SynQ on int8 MMAs, SynQ with __dp4a, or float unpack")
    ap.add_argument("--claim", default="evaluation", choices=list(E.COORDINATION),
                    help="claim mode of the branches (the paper's whole-set results: evaluation); "
                         "share / none: the coordination variants without claims")
    ap.add_argument("--no-bound", action="store_true", help="turn the shared bound tau off (ablation)")
    ap.add_argument("--seeds", default="nearest", choices=["nearest", "random"],
                    help="nearest: the V nearest pool entries (SWANN); random: V uniform corpus ids")
    ap.add_argument("--P", type=int, default=4096, help="seed pool size")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--L", type=int, nargs="+", default=[10])
    ap.add_argument("--B", type=int, nargs="+", default=[64], help="expansion budget per branch")
    ap.add_argument("--V", type=int, nargs="+", default=V_GRID)
    ap.add_argument("--eps", type=float, nargs="+", default=EPS_GRID, help="stop slack; -1 = off")
    ap.add_argument("--depth", type=int, nargs="+", default=[32, 64, 128], help="4-bit rerank depths")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--host", action="store_true", help="keep the fp32 corpus in host memory (scale study)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    ds = Dataset(a.data)
    k = a.k
    rows = []
    for fmt in a.format:
        try:
            sr = Searcher(ds, a.graph, fmt, a.scoring, a.P, k, host=a.host, claim=a.claim,
                          bound=not a.no_bound)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            print(fmt, "OOM", flush=True)
            rows.append(dict(prec=fmt, oom=True))
            continue
        nq = sr.nq
        rnd = {}
        for depth in (a.depth if fmt == "4bit" else [0]):
            for L in a.L:
                for B in a.B:
                    for V in a.V:
                        cq = sr.chunk(V, B)
                        if a.seeds == "random" and V not in rnd:
                            rnd[V] = random_seeds(sr.n, nq, V)
                        for eps in a.eps:
                            try:
                                best = None
                                for rep in range(a.repeats + 1):
                                    sel = srch = 0.0
                                    outs = []
                                    de = ex = pr = rf = 0.0
                                    for s in range(0, nq, cq):
                                        Qs = sr.Q[s:s + cq]
                                        torch.cuda.synchronize(); t0 = time.perf_counter()
                                        seeds = rnd[V][s:s + cq] if a.seeds == "random" else sr.select(Qs, V)
                                        torch.cuda.synchronize(); t1 = time.perf_counter()
                                        ids, st = sr.search(Qs, seeds, L, eps, B, depth)
                                        torch.cuda.synchronize(); t2 = time.perf_counter()
                                        sel += t1 - t0
                                        srch += t2 - t1
                                        if rep == a.repeats:
                                            outs.append(ids.cpu().numpy())
                                            c = st.counters.sum(dim=(0, 1)).double().cpu().numpy()
                                            ex += c[0]; de += c[1]; rf += c[4]; pr += c[10]
                                        del st, ids, seeds
                                    if rep and (best is None or sel + srch < sum(best)):
                                        best = (sel, srch)
                            except torch.OutOfMemoryError:     # one setting too large: skip it
                                torch.cuda.empty_cache()
                                print(f"{fmt} V={V} L={L} eps={eps} OOM", flush=True)
                                continue
                            got = np.concatenate(outs)
                            r = dict(prec=fmt, scoring=a.scoring if fmt == "4bit" else "float",
                                     seeds=a.seeds, claim=a.claim, bound=not a.no_bound, depth=depth,
                                     V=V, L=L, B=B, eps=eps,
                                     chunk=cq,
                                     recall_tie=sr.recall(got), dist_per_q=de / nq, exp_per_q=ex / nq,
                                     probes_per_q=pr / nq, refused_per_q=rf / nq,
                                     sel_ms=best[0] * 1e3, search_ms=best[1] * 1e3,
                                     qps_total=nq / sum(best), gib=sr.gib())
                            rows.append(r)
                            print(f"{fmt:5s}/{depth:3d} L={L:3d} B={B:4d} V={V:3d} eps={eps:6.3f} "
                                  f"rec={r['recall_tie']:.4f} qps={r['qps_total']:9.0f} "
                                  f"sel={r['sel_ms']:.3f}", flush=True)
                            torch.cuda.empty_cache()
        del sr
        torch.cuda.empty_cache()
    write_json(a.out, corpus=ds.name, nq=ds.nq, d=ds.d, k=k, graph=a.graph, P=a.P,
               seeds=a.seeds, claim=a.claim, bound=not a.no_bound, host=a.host, rows=rows)


if __name__ == "__main__":
    main()
