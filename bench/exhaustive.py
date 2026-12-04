"""Exhaustive search on tensor cores: one GEMM per query chunk, then top-k.

Paper: the "exhaustive search" baseline of Fig. frontier, Fig. batch, Fig. scale and Fig. cost
(right: time relative to exhaustive search), the exhaustive-search cost fit of Section 6.8,
and its FLOPs in Fig. traffic (flop_q = 2Nd per query).

score = Q X^T as one GEMM per query chunk (chunk x N scores capped at 4 GB), then top-k.
Precisions: fp32 (TF32 off, exact), tf32, fp16 (fp16 inputs, fp32 accumulate and output); the
paper reports fp16. L2 corpora score q.x - |x|^2/2. Batches of --batches queries are drawn
from the query set (with replacement beyond its size); per batch size, the median over draws
of the best of --repeats. Recall is tie-aware over the whole query set. Bytes count the corpus
read once per chunk. Corpora over 40 GB in fp32 (the size study) run fp16 only, uploaded in
pieces, with a blocked top-k.

usage: python bench/exhaustive.py --data $DATA/msmarco-oai3072 --prec fp32 fp16 --out results/exhaustive_msmarco-oai3072.json
"""
import argparse, json, os, time
from pathlib import Path
import numpy as np
import torch

from common import exact_scores_fp64, kth_true, write_json

PIECE = 250_000      # host-to-device pieces for corpora that only fit in fp16


def draws_for(nq):
    """Batches drawn per batch size: more draws where one batch is short."""
    return 16 if nq <= 1 else 8 if nq <= 10 else 4 if nq <= 100 else 2 if nq <= 1000 else 1


def make_batch(n, nq, rng):
    """nq query ids: distinct up to the query-set size, then sampled with replacement."""
    idx = rng.choice(n, size=min(nq, n), replace=False)
    if nq > n:
        idx = np.concatenate([idx, rng.choice(n, size=nq - n, replace=True)])
    return idx


def upload(Xc, dtype):
    n, d = Xc.shape
    out = torch.empty((n, d), dtype=dtype, device="cuda")
    for s in range(0, n, PIECE):
        piece = np.asarray(Xc[s:s + PIECE], dtype=np.float16 if dtype == torch.float16 else np.float32)
        out[s:s + PIECE] = torch.from_numpy(piece).cuda()
    return out


def kth_big(Q, Qc, Xc, k, extra=64):
    """fp64 k-th best inner product per query, the corpus streamed in pieces."""
    n = Xc.shape[0]; bv = bi = None
    for s in range(0, n, PIECE):
        Xb = torch.from_numpy(np.ascontiguousarray(Xc[s:s + PIECE])).cuda()
        v, i = torch.topk(Q @ Xb.T, k + extra, dim=1); i += s; del Xb
        if bv is None: bv, bi = v, i
        else:
            v2, j = torch.topk(torch.cat([bv, v], 1), k + extra, dim=1)
            bi = torch.gather(torch.cat([bi, i], 1), 1, j); bv = v2
    f = exact_scores_fp64(Qc, Xc, bi.cpu().numpy(), True)
    return -np.sort(-f, axis=1)[:, k - 1]


def tie_aware_recall(Qc, Xc, got, kth, k, ip):
    f = exact_scores_fp64(Qc, Xc, got, ip)
    tol = 1e-9 + 1e-7 * np.abs(kth)
    return float(np.mean((f >= (kth - tol)[:, None]).sum(1) / k))


ap = argparse.ArgumentParser()
ap.add_argument("--data", type=Path, required=True)
ap.add_argument("--prec", nargs="+", default=["fp32", "tf32", "fp16"])
ap.add_argument("--batches", type=int, nargs="+", default=[1, 10, 100, 1000, 10000])
ap.add_argument("--repeats", type=int, default=5)
ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()
k = 10
man = json.loads((a.data / "manifest.json").read_text()); ip = man["metric"].startswith("ip")
Xc = np.load(a.data / "X.npy", mmap_mode="r" if os.path.getsize(a.data / "X.npy") > 40e9 else None)[:man["n"]]   # X may link to a larger nested set
Qc = np.load(a.data / "Q_test.npy")
n, d = Xc.shape; nq = Qc.shape[0]
Q = torch.from_numpy(Qc).cuda()
big = Xc.nbytes > 40e9                              # scale-up corpora: fp16 only, uploaded in pieces
if big:
    assert ip and a.prec == ["fp16"]
    kth = kth_big(Q, Qc, Xc, k); X = upload(Xc, torch.float16)
else:
    X = torch.from_numpy(Xc).cuda(); kth = kth_true(Q, X, Qc, Xc, k, ip)
cq = max(1, int(4e9 // (n * 4)))
ROWS, COLS = 1000, 1_200_000      # block sizes for corpora larger than COLS
torch.cuda.empty_cache()
rows = []
for prec in a.prec:
    torch.backends.cuda.matmul.allow_tf32 = prec == "tf32"
    Xs = X.half() if prec == "fp16" else X
    hn = None if ip else 0.5 * (X.float() * X.float()).sum(1)     # fp32 scores in every arm

    def search(Qs):
        out = []
        if n <= COLS:
            for s in range(0, Qs.shape[0], cq):
                sc = torch.mm(Qs[s:s + cq].to(Xs.dtype), Xs.T, out_dtype=torch.float32)
                if hn is not None: sc -= hn
                out.append(torch.topk(sc, k, dim=1).indices)
            return torch.cat(out)
        # large corpora: query rows x corpus columns blocks, running top-k per query row
        for s in range(0, Qs.shape[0], ROWS):
            q = Qs[s:s + ROWS].to(Xs.dtype); bv = bi = None
            for c0 in range(0, n, COLS):
                sc = torch.mm(q, Xs[c0:c0 + COLS].T, out_dtype=torch.float32)
                if hn is not None: sc -= hn[c0:c0 + COLS]
                v, i = torch.topk(sc, k, dim=1); i += c0
                if bv is None: bv, bi = v, i
                else:
                    v2, j = torch.topk(torch.cat([bv, v], 1), k, dim=1)
                    bi = torch.gather(torch.cat([bi, i], 1), 1, j); bv = v2
            out.append(bi)
        return torch.cat(out)

    got = search(Q).cpu().numpy()
    rec = tie_aware_recall(Qc, Xc, got, kth, k, ip)
    b = d * (2 if prec == "fp16" else 4)
    for nb in a.batches:
        rng = np.random.default_rng(1); lat = []
        for _ in range(draws_for(nb)):
            Qs = Q[torch.from_numpy(make_batch(nq, nb, rng)).cuda()].contiguous(); best = None
            for r in range(a.repeats + 1):
                torch.cuda.synchronize(); t0 = time.perf_counter()
                ids = search(Qs); torch.cuda.synchronize(); dt = time.perf_counter() - t0
                if r: best = dt if best is None else min(best, dt)
                del ids
            lat.append(best)
        bt = sorted(lat)[len(lat) // 2]; chunks = -(-nb // (cq if n <= COLS else ROWS))
        rows.append(dict(system=f"Brute force ({prec})", prec=prec, batch=nb, recall_tie=rec,
                         latency_ms=bt * 1e3, qps=nb / bt, bytes_q=chunks * n * b / nb, flop_q=2.0 * n * d,
                         tflops=2.0 * n * d * nb / bt / 1e12))
        print(f"{prec:5s} b={nb:6d} rec={rec:.4f} qps={nb/bt:10.0f} {2.0*n*d*nb/bt/1e12:6.1f} TFLOP/s", flush=True)
    del Xs; torch.cuda.empty_cache()
write_json(a.out, corpus=man["corpus"], n=n, d=d, chunk=cq, rows=rows)
