"""GPiPNN graph construction, our reimplementation (no code is public).

GPiPNN is the GPU construction of PiPNN described in "PiPNN II" (arXiv 2611.05690v1);
this follows its pipeline as described, in PyTorch plus one CUDA kernel:
  1. top-level leaders: sample L0, every point keeps its f0 = 8 nearest leaders
  2. sub-leaders inside each top bucket (count ~ |bucket| f1 / C), every member keeps
     its f1 = 4 nearest -> a point is in up to 32 leaves; oversized leaves are split to <= C
  3. leaf self-join by GEMM (fp16 inputs, fp32 accumulate), top-2 per row, both directions
  4. sort-and-merge accumulator: dedupe targets, a 12-bit SimHash of (t - s) keeps the
     nearer of a colliding pair (HashPrune), cap pc = 64 nearest per owner
  5. DirectEdgePrune: alpha test using only distances witnessed in the accumulator (an
     unwitnessed pair never dominates), max degree R; the sequential scan over each
     node's candidates is a CUDA kernel, one warp per node
Distances: squared L2, or 1 - <x, y> on a normalised inner-product corpus.

The paper uses two configurations (Section "Baselines"; per-stage times and peak
memory in Table build):
  tuned  (searched with the CAGRA kernel, bench/baselines/cagra.py sweep):
         --C 512 --alpha 1.2 --R 64 --rounds 4                    -> G_gpipnn_1.2_r4.npy
  paper  (searched with Jasper's fp16 beam search, jasper.py --source gpipnn), the
         per-corpus settings of the PiPNN II paper, C 512 and one round:
         alpha 0.9 (MS MARCO and other IP corpora), 1.0 (DBPedia), 0.95 (NQ-Qwen),
         1.1 (L2 corpora); R 32 on IP corpora, 64 on L2           -> G_gpipnn_paper.npy

Writes <out>.npy (n x R int32, -1 padded), <out>_acc.npy (the accumulator) and
<out>.json (stage times in seconds, mean out-degree, in-degree-0 count). Main
environment (torch).

usage: python gpipnn_build.py --data $DATA/<c> --C 512 --alpha 1.2 --R 64 --rounds 4 --out $DATA/<c>/G_gpipnn_1.2_r4
       python gpipnn_build.py --data $DATA/msmarco-oai3072 --C 512 --alpha 0.9 --R 32 --rounds 1 --out $DATA/msmarco-oai3072/G_gpipnn_paper
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
from torch.utils.cpp_extension import load_inline

# DirectEdgePrune's scan (one warp per node): candidates nearest first; candidate i is
# kept unless an already-kept j has alpha * pair[i, j] <= du[i]; stops at deg.
CUDA = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>

// pair: [B, C, C] (symmetric), du: [B, C], cand: [B, C] (-1 = invalid),
// fill: [B, F] candidate ids appended (nearest first) when a row is short (F may be 0).
// out: [B, deg] chosen ids (-1 padded), in candidate order then fill order.
template <int SLOTS>
__global__ void scan_kernel(const float* __restrict__ pair, const float* __restrict__ du,
                            const int* __restrict__ cand, const int* __restrict__ fill,
                            const float* __restrict__ alphas, int R, int B, int C, int F,
                            int deg, int* __restrict__ out) {
  int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  int lane = threadIdx.x & 31;
  if (warp >= B) return;
  const float* P = pair + (size_t)warp * C * C;
  const float* D = du + (size_t)warp * C;
  const int* CA = cand + (size_t)warp * C;
  bool kept[SLOTS];
#pragma unroll
  for (int t = 0; t < SLOTS; ++t) kept[t] = false;
  int n = 0;
  for (int r = 0; r < R && n < deg; ++r) {
    float a = alphas[r];
    for (int i = 0; i < C && n < deg; ++i) {
      int id = CA[i];
      if (id < 0) continue;
      // already kept? (slot i lives in lane i%32, slot i/32)
      bool mine = false;
#pragma unroll
      for (int t = 0; t < SLOTS; ++t) if (t * 32 + lane == i) mine = kept[t];
      if (__any_sync(0xffffffff, mine)) continue;
      float di = D[i];
      const float* row = P + (size_t)i * C;
      bool v = false;
#pragma unroll
      for (int t = 0; t < SLOTS; ++t) {
        int j = t * 32 + lane;
        if (j < C && kept[t] && a * row[j] <= di) v = true;
      }
      if (__any_sync(0xffffffff, v)) continue;
#pragma unroll
      for (int t = 0; t < SLOTS; ++t) if (t * 32 + lane == i) kept[t] = true;
      ++n;
    }
  }
  // compact in candidate order
  int* O = out + (size_t)warp * deg;
  int pos = 0;
#pragma unroll
  for (int t = 0; t < SLOTS; ++t) {
    int j = t * 32 + lane;
    bool k = (j < C) && kept[t];
    unsigned m = __ballot_sync(0xffffffff, k);
    int off = __popc(m & ((1u << lane) - 1));
    if (k && pos + off < deg) O[pos + off] = CA[j];
    pos += __popc(m);
  }
  if (pos > deg) pos = deg;
  __syncwarp();
  // fill from the node's own nearest candidates
  const int* FI = fill + (size_t)warp * F;
  for (int f = 0; f < F && pos < deg; ++f) {
    int id = FI[f];
    if (id < 0) continue;
    bool dup = false;
    for (int j = lane; j < pos; j += 32) if (O[j] == id) dup = true;
    __syncwarp();
    if (__any_sync(0xffffffff, dup)) continue;
    if (lane == 0) O[pos] = id;
    ++pos;
    __syncwarp();
  }
  for (int j = pos + lane; j < deg; j += 32) O[j] = -1;
}

torch::Tensor scan(torch::Tensor pair, torch::Tensor du, torch::Tensor cand,
                   torch::Tensor fill, torch::Tensor alphas, int64_t deg) {
  int B = cand.size(0), C = cand.size(1), F = fill.numel() ? fill.size(1) : 0;
  TORCH_CHECK(C <= 256, "C <= 256");
  auto out = torch::full({B, (long)deg}, -1, cand.options());
  int threads = 256, blocks = (B * 32 + threads - 1) / threads;
  auto fp = F ? fill.data_ptr<int>() : cand.data_ptr<int>();
#define L(S) scan_kernel<S><<<blocks, threads>>>(pair.data_ptr<float>(), du.data_ptr<float>(), \
      cand.data_ptr<int>(), fp, alphas.data_ptr<float>(), alphas.numel(), B, C, F, (int)deg, out.data_ptr<int>())
  if (C <= 128) L(4); else L(8);
  return out;
}
"""
CPP = "torch::Tensor scan(torch::Tensor pair, torch::Tensor du, torch::Tensor cand, torch::Tensor fill, torch::Tensor alphas, int64_t deg);"
_EXT = None


def scan_ext():
    global _EXT
    if _EXT is None:
        _EXT = load_inline("swann_bench_gpipnn_scan", CPP, cuda_sources=CUDA, functions=["scan"],
                           extra_cuda_cflags=["-O3"], verbose=False)
    return _EXT


def dmat(A, B, an, bn, ip):
    s = A @ B.T if A.dim() == 2 else torch.bmm(A, B.transpose(1, 2))
    s = s.float()
    if ip:
        return 1.0 - s
    return (an.unsqueeze(-1) + bn.unsqueeze(-2) - 2 * s).clamp(min=0)


@torch.no_grad()
def build(X, ip, L0=1024, f0=8, f1=4, C=1024, pc=64, R=64, alpha=1.1, seed=0, nbits=12, rounds=1):
    dev = X.device; n, d = X.shape
    g = torch.Generator(device=dev).manual_seed(seed)
    Xh = X.half()
    xn = (X * X).sum(1)
    T = {}
    t0 = time.perf_counter()
    src, dst, dd = [], [], []
    for rnd in range(rounds):   # later rounds: new leaders, witnesses merge into one accumulator
        # 1. top-level leaders
        lead = torch.randperm(n, generator=g, device=dev)[:L0]
        top = torch.empty((n, f0), dtype=torch.int32, device=dev)
        for s in range(0, n, 65536):
            e = min(s + 65536, n)
            D = dmat(Xh[s:e], Xh[lead], xn[s:e], xn[lead], ip)
            top[s:e] = torch.topk(D, f0, dim=1, largest=False).indices.int()
        pb = top.reshape(-1).long()                                   # bucket of each pair
        pp = torch.arange(n, device=dev).repeat_interleave(f0)        # point of each pair
        o = torch.argsort(pb, stable=True); pb, pp = pb[o], pp[o]
        cnt = torch.bincount(pb, minlength=L0).cpu().numpy(); st = np.concatenate([[0], np.cumsum(cnt)])
        torch.cuda.synchronize(); T["leaders"] = T.get("leaders", 0) + time.perf_counter() - t0; t0 = time.perf_counter()
        # 2. sub-leaders per bucket -> leaf id per (pair, sub)
        leaf_pt, leaf_id = [], []
        nleaf = 0
        for b in range(L0):
            a, e = st[b], st[b + 1]
            if e == a: continue
            mem = pp[a:e]
            m = max(1, int(round((e - a) * f1 / C)))
            k = min(f1, m)
            sl = mem[torch.randperm(e - a, generator=g, device=dev)[:m]]
            # row-chunked (same result): a large bucket on clustered data (SIFT) does not fit in one matrix
            sub = torch.cat([torch.topk(dmat(Xh[mem[r:r + 65536]], Xh[sl], xn[mem[r:r + 65536]], xn[sl], ip),
                                        k, dim=1, largest=False).indices for r in range(0, mem.numel(), 65536)])
            leaf_pt.append(mem.repeat_interleave(k)); leaf_id.append((sub.reshape(-1) + nleaf))
            nleaf += m
        lp = torch.cat(leaf_pt); li = torch.cat(leaf_id)
        o = torch.argsort(li, stable=True); lp, li = lp[o], li[o]
        # split oversized leaves into <= C pieces (bin packing: split only)
        lc = torch.bincount(li, minlength=nleaf)
        lst = torch.cumsum(lc, 0) - lc
        rank = torch.arange(lp.numel(), device=dev) - lst[li]
        piece = rank // C
        npieces = (lc + C - 1) // C
        pbase = torch.cumsum(npieces, 0) - npieces
        pid = pbase[li] + piece
        slot = rank % C
        P = int(npieces.sum())
        leaves = torch.full((P, C), -1, dtype=torch.int64, device=dev)
        leaves[pid, slot] = lp
        torch.cuda.synchronize(); T["subleaders"] = T.get("subleaders", 0) + time.perf_counter() - t0; t0 = time.perf_counter()
        # 3. leaf self-join, top-2, both directions
        bs = max(1, int(2e9 // (C * C * 4)))
        for s in range(0, P, bs):
            Lf = leaves[s:s + bs]; valid = Lf >= 0; Li = Lf.clamp(min=0)
            V = Xh[Li]; vn = xn[Li]
            D = dmat(V, V, vn, vn, ip)
            bad = ~(valid.unsqueeze(1) & valid.unsqueeze(2))
            D.masked_fill_(bad, float("inf"))
            D.diagonal(dim1=1, dim2=2).fill_(float("inf"))
            v, i = torch.topk(D, 2, dim=2, largest=False)
            tgt = torch.gather(Li, 1, i.reshape(i.shape[0], -1)).reshape(i.shape)
            ok = torch.isfinite(v) & valid.unsqueeze(-1)
            own = Li.unsqueeze(-1).expand_as(tgt)
            src += [own[ok], tgt[ok]]; dst += [tgt[ok], own[ok]]; dd += [v[ok], v[ok]]
            del D, V
    src = torch.cat(src); dst = torch.cat(dst); dd = torch.cat(dd)
    torch.cuda.synchronize(); T["leaf"] = T.get("leaf", 0) + time.perf_counter() - t0; t0 = time.perf_counter()
    nrec = src.numel()
    # 4. sort-and-merge: dedupe (owner, target), HashPrune by 12-bit sketch, cap pc
    key = src * n + dst
    o = torch.argsort(key); key, src, dst, dd = key[o], src[o], dst[o], dd[o]
    keep = torch.ones_like(key, dtype=torch.bool); keep[1:] = key[1:] != key[:-1]
    src, dst, dd = src[keep], dst[keep], dd[keep]
    H = torch.randn((d, nbits), generator=g, device=dev)
    sk = X @ H                                                    # sketches
    bits = (sk[dst] - sk[src]) >= 0
    hsh = (bits.long() * (1 << torch.arange(nbits, device=dev))).sum(1)
    # order by (owner, hash, dist): keep the nearest per cone
    o = torch.argsort(dd, stable=True); src, dst, dd, hsh = src[o], dst[o], dd[o], hsh[o]
    o = torch.argsort(src * (1 << nbits) + hsh, stable=True); src, dst, dd, hsh = src[o], dst[o], dd[o], hsh[o]
    k2 = src * (1 << nbits) + hsh
    keep = torch.ones_like(k2, dtype=torch.bool); keep[1:] = k2[1:] != k2[:-1]
    src, dst, dd = src[keep], dst[keep], dd[keep]
    # owner runs by distance, cap pc
    o = torch.argsort(dd, stable=True); src, dst, dd = src[o], dst[o], dd[o]
    o = torch.argsort(src, stable=True); src, dst, dd = src[o], dst[o], dd[o]
    c = torch.bincount(src, minlength=n); s0 = torch.cumsum(c, 0) - c
    r = torch.arange(src.numel(), device=dev) - s0[src]
    m = r < pc
    acc = torch.full((n, pc), -1, dtype=torch.int32, device=dev)
    accd = torch.full((n, pc), float("inf"), device=dev)
    acc[src[m], r[m]] = dst[m].int(); accd[src[m], r[m]] = dd[m]
    torch.cuda.synchronize(); T["merge"] = T.get("merge", 0) + time.perf_counter() - t0; t0 = time.perf_counter()
    # 5. DirectEdgePrune: pair[j, i] = stored d(acc_j, acc_i) if acc_i in acc[acc_j], else inf
    G = torch.empty((n, R), dtype=torch.int32, device=dev)
    al = torch.tensor([alpha], device=dev)
    empty = torch.empty((0, 0), dtype=torch.int32, device=dev)
    ch = 1024
    for s in range(0, n, ch):
        e = min(s + ch, n)
        cand = acc[s:e]                                           # [b, pc]
        nb = acc[cand.clamp(min=0).long()]                        # [b, pc(j), pc(pos)]
        nbd = accd[cand.clamp(min=0).long()]
        eq = nb.unsqueeze(2) == cand.unsqueeze(1).unsqueeze(-1)   # [b, j, i, pos]
        pair = torch.where(eq, nbd.unsqueeze(2), torch.full_like(nbd.unsqueeze(2), float("inf"))).amin(-1)
        pair = torch.where((cand >= 0).unsqueeze(-1), pair, torch.full_like(pair, float("inf")))
        G[s:e] = scan_ext().scan(pair.transpose(1, 2).contiguous(), accd[s:e].contiguous(), cand.contiguous(), empty, al, R)
        del nb, nbd, eq, pair
    torch.cuda.synchronize(); T["prune"] = T.get("prune", 0) + time.perf_counter() - t0
    T = {k: round(v, 3) for k, v in T.items()}
    T["total"] = round(sum(T.values()), 3)
    return G, acc, accd, dict(leaves=P, records=int(nrec), acc_fill=float((acc >= 0).sum(1).float().mean()),
                              mean_outdeg=float((G >= 0).sum(1).float().mean()), seconds=T)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--L0", type=int, default=1024)
    ap.add_argument("--C", type=int, default=1024)
    ap.add_argument("--alpha", type=float, default=None, help="default 1.1 for L2, 0.9 for IP (paper)")
    ap.add_argument("--R", type=int, default=64)
    ap.add_argument("--pc", type=int, default=64)
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--out", required=True, help="output prefix, e.g. $DATA/<c>/G_gpipnn_paper")
    a = ap.parse_args()
    man = json.loads((a.data / "manifest.json").read_text())
    ip = man["metric"].startswith("ip")
    alpha = a.alpha if a.alpha is not None else (0.9 if ip else 1.1)
    X = torch.from_numpy(np.ascontiguousarray(np.load(a.data / "X.npy", mmap_mode="r")[:man["n"]])).cuda().float().contiguous()
    scan_ext()
    torch.cuda.synchronize()
    G, acc, accd, info = build(X, ip, L0=a.L0, C=a.C, pc=a.pc, R=a.R, alpha=alpha, rounds=a.rounds)
    np.save(a.out + ".npy", G.cpu().numpy())
    np.save(a.out + "_acc.npy", acc.cpu().numpy())
    info.update(alpha=alpha, L0=a.L0, C=a.C, R=a.R, pc=a.pc, rounds=a.rounds)
    Gn = G.cpu().numpy(); ind = np.bincount(Gn[Gn >= 0], minlength=Gn.shape[0])
    info["indeg0"] = int((ind == 0).sum())
    Path(a.out + ".json").write_text(json.dumps(info, indent=1))
    print(a.data.name, info, flush=True)


if __name__ == "__main__":
    main()
