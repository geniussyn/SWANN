"""Helpers shared by the baseline scripts. numpy only at import time, so the cuVS
scripts run in an environment that has cuVS and CuPy but neither torch nor swann.

Dataset layout and the recall definition are those of bench/common.py: tie-aware
recall@k against the fp64 k-th true score, which is read from the cache that
common.Dataset.kth writes (<data>/kth_k<k>_Q_test.npy) or computed here by a
brute force on the GPU (CuPy if present, else torch) and cached the same way.

Every result row carries `recall` (tie-aware recall@k) and `qps`; latency rows
also carry `batch`, `target`, `lat_p50_ms`, `lat_p95_ms`, `lat_p99_ms`, `lat_mean_ms`.
"""
from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

import numpy as np


# ----------------------------------------------------------------- datasets
class Data:
    def __init__(self, root, nq=0, subset=0):
        self.root = Path(root)
        self.man = json.loads((self.root / "manifest.json").read_text())
        self.name = self.man.get("corpus", self.root.name)
        self.ip = self.man["metric"].startswith("ip")
        self.cuvs_metric = "inner_product" if self.ip else "sqeuclidean"
        self.subset = subset
        n = subset or self.man.get("n") or None
        self.Xc = np.load(self.root / "X.npy", mmap_mode="r")[:n]   # X.npy may hold a larger nested set
        self.Qc = np.ascontiguousarray(np.load(self.root / "Q_test.npy")[:nq or None], dtype=np.float32)
        self.n, self.d = self.Xc.shape
        self.nq = self.Qc.shape[0]

    def X(self, dtype=np.float32):
        """The corpus in host memory, contiguous, in `dtype` (converted in slices)."""
        if self.Xc.dtype == dtype:
            return np.ascontiguousarray(self.Xc)
        out = np.empty(self.Xc.shape, dtype)
        for s in range(0, self.n, 1_000_000):
            out[s:s + 1_000_000] = self.Xc[s:s + 1_000_000]
        return out

    def kth(self, k=10):
        """fp64 k-th best score per query (cached; computed on the GPU if absent)."""
        p = self.root / f"kth_k{k}_Q_test.npy"
        if p.exists() and not self.subset:
            v = np.load(p)
            if v.shape[0] >= self.nq:
                return v[:self.nq]
        v = kth_brute(self.Qc, self.Xc, k, self.ip)
        if not self.subset and self.nq == len(np.load(self.root / "Q_test.npy", mmap_mode="r")):
            try:
                np.save(p, v)
            except OSError:
                pass
        return v


# ----------------------------------------------------------------- recall
def exact_scores_fp64(Qc, Xc, ids, ip):
    """fp64 score (larger = better) of every returned id; -inf for invalid ids."""
    q = Qc.astype(np.float64)[:, None, :]
    x = np.asarray(Xc[np.clip(ids, 0, None).ravel()], dtype=np.float64).reshape(ids.shape + (-1,))
    s = (q * x).sum(-1) if ip else -((q - x) ** 2).sum(-1)
    s[ids < 0] = -np.inf
    return s


def recall_per_query(data: Data, ids, kth, k=10):
    """Tie-aware recall@k of each query: a returned id counts when its exact score is at
    least the k-th true score minus a floating-point tolerance."""
    ids = np.asarray(ids)[:, :k].astype(np.int64)
    ids[(ids < 0) | (ids >= data.n)] = -1              # unset slots can come back as garbage
    out = np.empty(len(ids))
    c = max(8, 2560 // k)                               # bounds the fp64 gather (c x k x d)
    for s in range(0, len(ids), c):
        f = exact_scores_fp64(data.Qc[s:s + c], data.Xc, ids[s:s + c], data.ip)
        tol = 1e-9 + 1e-7 * np.abs(kth[s:s + c])
        out[s:s + c] = (f >= (kth[s:s + c] - tol)[:, None]).sum(1) / k
    return out


def recall(data: Data, ids, kth, k=10):
    return float(recall_per_query(data, ids, kth, k).mean())


def kth_brute(Qc, Xc, k, ip, extra=64, rows=1_000_000):
    """fp32 top-(k + extra) candidates on the GPU over corpus slices, fp64 rescoring."""
    try:
        import cupy as xp
        asarray, get = xp.asarray, (lambda a: a.get())

        def topk(sc, kk):
            return xp.argpartition(-sc, kk - 1, axis=1)[:, :kk]
    except ImportError:
        import torch as xp
        asarray, get = (lambda a: xp.from_numpy(np.ascontiguousarray(a)).cuda()), (lambda a: a.cpu().numpy())

        def topk(sc, kk):
            return xp.topk(sc, kk, dim=1).indices
    nq, kk = len(Qc), k + extra
    best_s = np.full((nq, kk), -np.inf)
    best_i = np.full((nq, kk), -1, dtype=np.int64)
    for c0 in range(0, Xc.shape[0], rows):
        Xg = asarray(np.ascontiguousarray(Xc[c0:c0 + rows], dtype=np.float32))
        xn = None if ip else (Xg * Xg).sum(1)[None]
        for s in range(0, nq, 512):
            q = asarray(Qc[s:s + 512])
            sc = q @ Xg.T if ip else -(xn - 2 * q @ Xg.T)
            i = get(topk(sc, min(kk, Xg.shape[0]))) + c0
            f = exact_scores_fp64(Qc[s:s + 512], Xc, i, ip)
            S = np.concatenate([best_s[s:s + 512], f], 1); I = np.concatenate([best_i[s:s + 512], i], 1)
            o = np.argsort(-S, axis=1)[:, :kk]
            best_s[s:s + 512] = np.take_along_axis(S, o, 1); best_i[s:s + 512] = np.take_along_axis(I, o, 1)
        del Xg
    try:                                                # hand the scratch back before anything is measured
        import cupy
        cupy.get_default_memory_pool().free_all_blocks()
    except ImportError:
        import torch
        torch.cuda.empty_cache()
    return best_s[:, k - 1]


# ----------------------------------------------------------------- graphs
def full_rows(G):
    """cuVS CAGRA search needs a full adjacency row: fill -1 slots by cycling the row's
    own neighbours (a node with none links to the next id). The search result does
    not change, since repeated ids are visited once."""
    G = np.asarray(G).astype(np.int64)
    cnt = (G >= 0).sum(1)
    bad = cnt == 0
    if bad.any():
        G[bad, 0] = (np.arange(G.shape[0])[bad] + 1) % G.shape[0]; cnt[bad] = 1
    src = np.arange(G.shape[1])[None, :] % cnt[:, None]
    return np.where(G >= 0, G, np.take_along_axis(G, src, 1)).astype(np.uint32)


# ----------------------------------------------------------------- batches and latency
def draws_for(nq):
    """Batches drawn per batch size in the whole-set batch study (Figure batch)."""
    return 16 if nq <= 1 else 8 if nq <= 10 else 4 if nq <= 100 else 2 if nq <= 1000 else 1


def make_batch(n, nq, rng):
    """A batch of nq query indices; a batch larger than the query set samples with replacement."""
    idx = rng.choice(n, size=min(nq, n), replace=False)
    if nq > n:
        idx = np.concatenate([idx, rng.choice(n, size=nq - n, replace=True)])
    return idx


def qidx_for(Q, nq, full, lat_nq, rng, cycle_lat_nq=False):
    """Query indices for per-batch latency: Q = 1 every query alone (lat_nq, cycled);
    Q = 10, 100 consecutive batches over the set; larger Q drawn batches."""
    if Q == 1:
        return np.resize(np.arange(nq), lat_nq if full else 64)
    if Q <= 100:
        nb = ((lat_nq if cycle_lat_nq else nq) // Q) if full else max(1, min(8, nq // Q))
        return np.resize(np.arange(nq), nb * Q)
    nb = (8 if Q <= 1000 else 3) if full else 1
    return np.concatenate([rng.choice(nq, Q, replace=Q > nq) for _ in range(nb)])


def tune(table, make_run, upload, sync, nq, batches, targets, finalists=3, repeats=5, lat_nq=2000,
         group=None, cycle_lat_nq=False, log=print):
    """Per-batch-size tuning (Table lowb). table: settings with `recall` (whole query
    set); make_run(s) -> run(Qbatch) issues one search; upload(idx) -> device batch.
    For each batch size Q and target T, every setting with recall >= T is probed on a
    few batches (2 repeats) and the `finalists` fastest by median (per group) are
    timed in full, each batch the best of `repeats` after a warm-up."""
    rng = np.random.default_rng(1)

    def latency(run, qidx, Q, reps):
        bs = [upload(qidx[i:i + Q]) for i in range(0, len(qidx) - Q + 1, Q)]
        run(bs[0]); run(bs[0]); sync()
        out = []
        for Qs in bs:
            best = None
            for _ in range(reps):
                sync(); t0 = time.perf_counter()
                run(Qs); sync()
                dt = time.perf_counter() - t0; best = dt if best is None or dt < best else best
            out.append(best * 1e3)
        return np.array(out)

    rows = []
    for Q in batches:
        for T in targets:
            probe = []
            for s in (s for s in table if s["recall"] >= T):
                try:
                    ms = latency(make_run(s), qidx_for(Q, nq, False, lat_nq, rng, cycle_lat_nq), Q, 2)
                    probe.append((float(np.median(ms)), s))
                except Exception as e:                       # a setting the library refuses
                    log(f"refused Q={Q} {s} {type(e).__name__} {str(e)[:80]}")
            probe.sort(key=lambda x: x[0])
            keys = sorted({group(s) for _, s in probe}) if group else [None]
            for g in keys:
                for s in [s for _, s in probe if group is None or group(s) == g][:finalists]:
                    ms = latency(make_run(s), qidx_for(Q, nq, True, lat_nq, rng, cycle_lat_nq), Q, repeats)
                    r = dict(batch=Q, target=T, **s, lat_mean_ms=float(ms.mean()),
                             lat_p50_ms=float(np.median(ms)), lat_p95_ms=float(np.percentile(ms, 95)),
                             lat_p99_ms=float(np.percentile(ms, 99)), n_batches=len(ms))
                    r["qps_whole"] = s.get("qps")
                    r["qps"] = float(Q / (np.median(ms) / 1e3))
                    rows.append(r)
                    log(f"Q={Q:5d} T={T} {g or ''} p50={r['lat_p50_ms']:.3f} p95={r['lat_p95_ms']:.3f} "
                        f"rec={s['recall']:.4f}")
    return rows


# ----------------------------------------------------------------- output
def write_json(path, **payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload.setdefault("env", dict(python=sys.version.split()[0], host=platform.machine()))
    path.write_text(json.dumps(payload, indent=1))
    print("wrote", path, flush=True)
