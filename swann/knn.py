"""Exact top-C candidates on integer Tensor Cores (the "phi" build's first stage).

    idx, dist = knn_candidates_tc(X, C, metric)    # int32 [n, C], fp32 [n, C], ascending

The answer is exact; only the route to it is quantised.

  prep       a random orthogonal rotation (fp16 Tensor Cores) spreads every
             coordinate's energy, then one global scale quantises to int8, or to
             packed int4 from d = 2048. Rows are padded to the 128-row tile and the
             code width to 128 bytes; the padding is zeros and scores nothing.
  threshold  per row, the r-th largest code score against a random sample of 16384
             rows, r chosen so that about 2.5 (C + extra) true scores clear it.
  filter     build_knn.cu: the integer GEMM with a threshold-append epilogue. The
             symmetric form computes each upper-triangle tile once for both rows; it
             needs an n x 1024 survivor buffer (8 GB at 1M rows), and the
             non-symmetric form in row chunks is the fallback when that does not fit.
  select     each row's top C + extra survivors by code score. A row whose buffer
             held fewer than C + extra or overflowed is re-filtered with a better
             threshold, and anything still short goes to a plain GEMM over the corpus.
  rescore    exact distances of the shortlist (fp32 accumulate, on the stored values),
             top C.

Every chunk is sized from the free device memory rather than fixed for 1M rows.
"""
from __future__ import annotations

import warnings

import torch

from . import _ext as E

TILE = 128        # CTA tile rows (both operands)
ROWB = 256        # code-row padding in bytes: two 128-byte K stages


def free_bytes() -> int:
    """Memory a new allocation can have: free on the device plus torch's cached pool."""
    free, _ = torch.cuda.mem_get_info()
    return int(free + torch.cuda.memory_reserved() - torch.cuda.memory_allocated())


def rows_for(bytes_per_row: float, frac: float = 0.15, lo: int = 256, hi: int = 1 << 20,
             mult: int = 1) -> int:
    """How many rows a chunk may hold if each costs bytes_per_row of scratch."""
    r = int(free_bytes() * frac / max(bytes_per_row, 1.0))
    r = max(lo, min(hi, r))
    return max(mult, r // mult * mult)


def int4_ok() -> bool:
    """The packed-int4 MMA is used on sm_8x and sm_90; newer parts take int8."""
    return torch.cuda.get_device_capability() < (10, 0)


class _Codes:
    """The quantised corpus and what the kernel needs besides it."""

    def __init__(self, X, metric, mode, seed=0):
        self.n, self.D = X.shape
        self.metric, self.mode = metric, mode
        dev = X.device
        n_pad = -(-self.n // TILE) * TILE
        self.kflag = 8 if mode == "int4" else 0
        e2 = 1 if mode == "int4" else 2                # element bytes x 2
        self.D_pad = -(-(self.D * e2) // ROWB) * ROWB // e2
        width = self.D_pad // 2 if mode == "int4" else self.D_pad
        self.Xq = torch.zeros((n_pad, width), dtype=torch.int8, device=dev)
        g = torch.Generator(device=dev).manual_seed(seed + 1)
        R, _ = torch.linalg.qr(torch.randn(self.D, self.D, device=dev, generator=g))
        Rh = R.half()
        del R
        qmax, qq = (127, 0.99999) if mode == "int8" else (7, 0.999)
        idx = torch.randint(0, self.n, (min(4096, self.n),), device=dev,
                            generator=torch.Generator(device=dev).manual_seed(seed + 2))
        smp = (X[idx].half() @ Rh).float().abs().flatten()
        gs = float(torch.quantile(smp[:2 ** 24 - 1], qq)) / qmax
        del smp
        self.bias = torch.empty(self.n, dtype=torch.float32, device=dev)
        ch = rows_for(self.D_pad * 14, lo=1024, hi=65536)
        for i in range(0, self.n, ch):
            e = min(i + ch, self.n)
            Y = (X[i:e].half() @ Rh).float()
            q = torch.zeros((e - i, self.D_pad), dtype=torch.int8, device=dev)
            q[:, :self.D] = torch.round(Y / gs).clamp(-qmax, qmax).to(torch.int8)
            del Y
            self.bias[i:e] = (q.float() ** 2).sum(1)
            if mode == "int4":   # two s4 per byte: element 2k low nibble, 2k+1 high nibble
                q = (q[:, 0::2] & 0xF) | (q[:, 1::2] << 4)
            self.Xq[i:e] = q
            del q
        self.g = torch.tensor([gs * gs], device=dev)
        self.gf = gs * gs
        self.bias.mul_(gs * gs)

    def q8(self, rows):
        """Integer codes as int8 [m, D_pad] (int4 unpacked)."""
        b = self.Xq[rows]
        if self.mode != "int4":
            return b
        out = torch.empty((b.shape[0], self.D_pad), dtype=torch.int8, device=b.device)
        out[:, 0::2] = (b << 4) >> 4
        out[:, 1::2] = b >> 4
        return out


def _imm(A, B):
    """int32 A @ B.T via torch._int_mm, which wants more than 16 rows and both
    trailing sizes a multiple of 8."""
    m, nb = A.shape[0], B.shape[0]
    if m <= 16:
        A = torch.cat([A, A.new_zeros((17 - m, A.shape[1]))])
    if nb % 8:
        B = torch.cat([B, B.new_zeros((8 - nb % 8, B.shape[1]))])
    return torch._int_mm(A, B.T)[:m, :nb]


@torch.no_grad()
def _thresholds(st, rows, sid, r):
    """r-th largest code score of each row (index tensor or slice) against the sample,
    self excluded, nudged down by the rounding of the final multiply."""
    dev = st.Xq.device
    if isinstance(rows, slice):
        rows = torch.arange(rows.start, rows.stop, device=dev)
    out = torch.empty(rows.numel(), dtype=torch.float32, device=dev)
    Bs = st.q8(sid).contiguous()
    nbs = -st.bias[sid][None, :]
    ch = rows_for(sid.numel() * 16, lo=64, hi=16384)
    for s in range(0, rows.numel(), ch):
        rr = rows[s:s + ch]
        S = _imm(st.q8(rr), Bs)
        S = torch.add(nbs, S, alpha=2.0 * st.gf) if st.metric == "l2" else S.float()
        S[sid[None, :] == rr[:, None]] = float("-inf")
        t = torch.topk(S, r, dim=1).values[:, -1]
        if st.metric == "ip":
            t = t * st.gf
        out[s:s + rr.numel()] = t - 1e-6 * t.abs()
        del S
    return out


def _select(bufv, bufi, c, K, CAP, out, rows):
    """Top-K of the survivor buffers -> out[rows]; returns (bad mask, K-th value)."""
    pos = torch.arange(CAP, device=bufv.device)[None, :]
    v = torch.where(pos < c[:, None], bufv, torch.full_like(bufv, float("-inf")))
    top = torch.topk(v, K, dim=1)
    out[rows] = torch.gather(bufi, 1, top.indices)
    return (c < K) | (c > CAP), top.values[:, -1]


def _flags(st, sym=False):
    # bit 4 routes the filter GEMM to the __dp4a CUDA-core kernel (the paper's
    # build ablation); thresholds, survivor buffers, repair and rescoring are unchanged
    return int(st.metric == "l2") | st.kflag | (4 if sym else 0) | (16 if st.dp4a else 0)


def _splits(ntiles):
    """Database-tile ranges per CTA so that a pass has a few waves of CTAs."""
    sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    tps = max(1, -(-ntiles // (sms * 2)))
    return tps, -(-ntiles // tps)


@torch.no_grad()
def _refilter(st, rows, thr, K, out, CAP=4096):
    """Non-symmetric pass over an arbitrary row set (gathered codes, row map for ids)."""
    ext = E.build_ext(); dev = st.Xq.device
    ntiles = -(-st.n // TILE)
    tps, nsplit = _splits(ntiles)
    still = []
    chunk = rows_for(CAP * 8 + st.Xq.shape[1], lo=TILE, hi=4096, mult=TILE)
    for b0 in range(0, rows.numel(), chunk):
        rr = rows[b0:b0 + chunk]; m = rr.numel()
        Q = torch.zeros((-(-m // TILE) * TILE, st.Xq.shape[1]), dtype=st.Xq.dtype, device=dev)
        Q[:m] = st.Xq[rr]
        bufv = torch.empty((m, CAP), dtype=torch.float32, device=dev)
        bufi = torch.empty((m, CAP), dtype=torch.int32, device=dev)
        cnt = torch.zeros(m, dtype=torch.int32, device=dev)
        ext.knn_filter(Q, st.Xq, st.bias, st.g, thr[b0:b0 + m].contiguous(), m, st.n, 0, 0, tps, nsplit,
                       bufv, bufi, cnt, _flags(st), rr.int().contiguous())
        bad, _ = _select(bufv, bufi, cnt, K, CAP, out, rr)
        still.append(rr[bad])
        del bufv, bufi, Q
    return torch.cat(still) if still else rows[:0]


@torch.no_grad()
def _gemm_topk(st, rows, K, out):
    """Exact top-K by code score for the given rows: GEMM over column chunks."""
    n, dev = st.n, st.Xq.device
    colchunk = max(8, rows_for(512 * 4 * 3, lo=8192, hi=262144, mult=8))
    for b0 in range(0, rows.numel(), 512):
        rr = rows[b0:b0 + 512]
        A = st.q8(rr)
        bv = bi = None
        for c0 in range(0, n, colchunk):
            c1 = min(c0 + colchunk, n)
            S = _imm(A, st.q8(slice(c0, c1))).float() * st.gf
            if st.metric == "l2":
                S.mul_(2).sub_(st.bias[c0:c1][None, :])
            S[(rr[:, None] - c0) == torch.arange(c1 - c0, device=dev)[None, :]] = float("-inf")
            k = min(K, c1 - c0)
            v, i = torch.topk(S, k, dim=1)
            i = (i + c0).int()
            if bv is None:
                bv, bi = v, i
            else:
                kk = min(K, bv.shape[1] + k)
                bv2, o = torch.topk(torch.cat([bv, v], 1), kk, dim=1)
                bi = torch.gather(torch.cat([bi, i], 1), 1, o); bv = bv2
            del S
        out[rr] = bi[:, :K]


@torch.no_grad()
def _repair(st, bad_rows, over, kth, sid, r, K, out):
    """Rows whose buffer check failed. An overflowing row takes the K-th largest of its
    partial buffer as threshold (a lower bound on the true K-th, so still exact); a short
    row a deeper sample rank. One more kernel pass; what is still bad goes to the GEMM."""
    if bad_rows.numel() == 0:
        return 0
    thr = torch.where(over, kth - 1e-6 * kth.abs(), torch.zeros_like(kth))
    under = ~over
    if bool(under.any()):
        ru = min(sid.numel() - 1, max(4 * r, round(8 * K * sid.numel() / st.n)))
        thr[under] = _thresholds(st, bad_rows[under], sid, ru)
    still = _refilter(st, bad_rows, thr, K, out)
    if still.numel():
        _gemm_topk(st, still, K, out)
    return int(still.numel())


@torch.no_grad()
def shortlist(st, K, sym=True, stats=None):
    """Top-K ids per row by code score (unordered), int32 [n, K]."""
    n, dev = st.n, st.Xq.device
    ext = E.build_ext()
    ntiles = -(-n // TILE)
    CAP, target = (1024, 2.5) if sym else (3072, 6.0)
    if st.mode == "int4":
        target = 2.2
    if sym and n * CAP * 8 + n * 4 > 0.85 * free_bytes():
        warnings.warn(f"symmetric candidate filter needs {n * CAP * 8 / 2**30:.1f} GB; "
                      "using the row-chunked form", RuntimeWarning)
        sym, CAP, target = False, 3072, (2.2 if st.mode == "int4" else 6.0)
    sample = max(8, min(16384, n // 4) // 8 * 8)
    g = torch.Generator(device=dev).manual_seed(0)
    sid = torch.randperm(n, device=dev, generator=g)[:sample]
    r = max(2, min(sample - 1, round(target * K * sample / n)))
    out = torch.empty((n, K), dtype=torch.int32, device=dev)
    bads, overs, kths = [], [], []
    tot = 0
    noq = torch.empty(0, dtype=torch.int32, device=dev)
    if not sym:
        chunk = rows_for(CAP * 8 * 2, frac=0.2, lo=TILE, hi=16384, mult=TILE)
        bufv = torch.empty((chunk, CAP), dtype=torch.float32, device=dev)
        bufi = torch.empty((chunk, CAP), dtype=torch.int32, device=dev)
        cnt = torch.empty(chunk, dtype=torch.int32, device=dev)
        tps, nsplit = _splits(ntiles)
        for s in range(0, n, chunk):
            e = min(s + chunk, n); B = e - s
            thr = _thresholds(st, slice(s, e), sid, r)
            cnt.zero_()
            ext.knn_filter(st.Xq[s:], st.Xq, st.bias, st.g, thr, B, n, s, 0, tps, nsplit,
                           bufv, bufi, cnt, _flags(st), noq)
            c = cnt[:B]
            bad, kth = _select(bufv[:B], bufi[:B], c, K, CAP, out, slice(s, e))
            tot += int(c.sum())
            bi = torch.nonzero(bad).squeeze(1)
            if bi.numel():
                bads.append(s + bi); overs.append(c[bi] > CAP); kths.append(kth[bi])
        del bufv, bufi
    else:
        thr = _thresholds(st, slice(0, n), sid, r)
        bufv = torch.empty((n, CAP), dtype=torch.float32, device=dev)
        bufi = torch.empty((n, CAP), dtype=torch.int32, device=dev)
        cnt = torch.zeros(n, dtype=torch.int32, device=dev)
        sms = torch.cuda.get_device_properties(dev).multi_processor_count
        qb = 64                                    # query tiles per launch
        for qt0 in range(0, ntiles, qb):
            nq = min(qb * TILE, n - qt0 * TILE)
            rem = ntiles - qt0
            tps = max(4, min(64, -(-rem * qb // (16 * sms))))
            nsplit = -(-rem // tps)
            ext.knn_filter(st.Xq[qt0 * TILE:], st.Xq, st.bias, st.g, thr, nq, n, qt0 * TILE, qt0, tps, nsplit,
                           bufv, bufi, cnt, _flags(st, sym=True), noq)
        sel = rows_for(CAP * 4 * 3, lo=1024, hi=65536)
        for s in range(0, n, sel):
            e = min(s + sel, n)
            c = cnt[s:e]
            bad, kth = _select(bufv[s:e], bufi[s:e], c, K, CAP, out, slice(s, e))
            bi = torch.nonzero(bad).squeeze(1)
            if bi.numel():
                bads.append(s + bi); overs.append(c[bi] > CAP); kths.append(kth[bi])
        tot = int(cnt.sum())
        del bufv, bufi
    nbad = sum(x.numel() for x in bads)
    nfb = _repair(st, torch.cat(bads), torch.cat(overs), torch.cat(kths), sid, r, K, out) if nbad else 0
    if stats is not None:
        stats.update(sym=sym, nbad=nbad, nfallback=nfb, mean_count=tot / n, r=r, sample=sample, CAP=CAP)
    return out


@torch.no_grad()
def rescore(Xd, cand, C, metric):
    """Exact distances of the shortlist, top C ascending."""
    n, dev = cand.shape[0], cand.device
    ext = E.build_ext()
    idx = torch.empty((n, C), dtype=torch.int32, device=dev)
    dst = torch.empty((n, C), dtype=torch.float32, device=dev)
    ch = rows_for(cand.shape[1] * 24, lo=1024, hi=65536)
    for s in range(0, n, ch):
        e = min(s + ch, n)
        d = ext.gather_dist(Xd, torch.arange(s, e, device=dev), cand[s:e].contiguous(), int(metric == "ip"))
        dv, o = torch.topk(d, C, dim=1, largest=False)
        idx[s:e] = torch.gather(cand[s:e], 1, o)
        dst[s:e] = dv
    return idx, dst


@torch.no_grad()
def knn_candidates_tc(X, C=128, metric="ip", mode="auto", sym=True, stats=None, dp4a=False):
    """X: [n, d] cuda fp32 or fp16 (never copied to fp32). Exact top-C by the corpus's
    metric (ip: 1 - <a,b>, l2: squared L2), self excluded, ascending:
    (int32 idx [n, C], fp32 dist [n, C]). Needs n > 4 (C + extra).

    dp4a=True computes the same integer filter with __dp4a on CUDA cores instead of
    MMAs (int8 only); the candidates are the same, only the time differs."""
    if dp4a:
        if mode == "int4":
            raise ValueError("the dp4a filter is int8 only")
        mode = "int8"
    if mode == "auto":
        mode = "int4" if X.shape[1] >= 2048 and int4_ok() else "int8"
    extra = 128 if mode == "int4" else 32
    K = min(C + extra, X.shape[0] - 1)
    st = _Codes(X, metric, mode)
    st.dp4a = bool(dp4a)
    cand = shortlist(st, K, sym=sym, stats=stats)
    del st
    idx, dst = rescore(X.contiguous(), cand, C, metric)
    return idx, dst
