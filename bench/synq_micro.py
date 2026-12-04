r"""Scoring-only microbenchmark of the three 4-bit scoring paths, with no traversal.

Paper: Section 6.6 ("Storage Format and SynQ"), the scoring-only microbenchmark (codes
resident in L2, d = 1024--4096): ns per candidate with one thread block (batch 1) and at
full occupancy, and with candidates gathered from DRAM.

Paths (the search kernel's own inner loops in a standalone kernel, bench/csrc/scoremb.cu,
which includes swann/csrc/local_search.cu):
  synq  SynQ: widened 4-bit codes x 12-bit query byte planes on int8 MMAs   (scoring "mma")
  int   the same integers on CUDA cores with __dp4a                          (scoring "dp4a")
  cc    4-bit float unpack + FMA on CUDA cores (team_dist<TEAM, nib4>)       (scoring "float")
Same packed codes and rotated query as the search (swann.engine.pack_narrow, rotation seed 0;
rotate_queries). One CTA (128 threads, as the search) scores a block of --nc (64) candidates
per query, --iters times; the codes stay in L1/L2 after the first pass. Per (d, path):
  * batch 1      one CTA (one query): ns per candidate = t / (iters * nc)
  * concurrent   --blocks CTAs at once, each its own candidate block from a --pool-rows pool
                 (2048 x d/2 bytes = 1--4 MB, L2-resident): ns per candidate = t / (blocks * iters * nc)
  * dram         iters = 1, max(--blocks) CTAs, each 64 candidates drawn from --dram-rows rows
                 (far larger than L2): gather-bound
Time = CUDA events around the launch, best of --repeats after a warm-up; the launch overhead
(iters = 0) is subtracted. synq and int must agree bitwise; cc vs synq max |diff| is reported.
The paper uses MS MARCO-Qwen truncated to 1024 (d = 1024), MS MARCO-OpenAI (3072) and
MS MARCO-Qwen (4096): pass one dataset directory per dimension with --data.

usage: python bench/synq_micro.py --data $DATA/msmarco-qwen1024 $DATA/msmarco-oai3072 \
           $DATA/msmarco-qwen4096 --out results/synq_micro.json
"""
import argparse, json
from pathlib import Path
import numpy as np
import torch

from swann import engine as E
from swann._ext import CSRC, arch_list
from common import write_json

PATHS = {"synq": 2, "int": 3, "cc": 0}
HERE = Path(__file__).resolve().parent


def ext():
    from torch.utils.cpp_extension import load
    tag = "_sm" + "".join(c for c in arch_list() if c.isalnum())
    return load(name="swann_scoremb" + tag, sources=[str(HERE / "csrc" / "scoremb.cu")],
                extra_include_paths=[str(CSRC)],
                extra_cuda_cflags=["-O3", "-lineinfo", "-fmad=false", "--expt-relaxed-constexpr"],
                extra_cflags=["-O3"], verbose=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, nargs="+", required=True,
                    help="inner-product dataset directories, one per dimension")
    ap.add_argument("--nc", type=int, default=64)
    ap.add_argument("--pool-rows", type=int, default=2048)
    ap.add_argument("--dram-rows", type=int, default=500000)
    ap.add_argument("--nqr", type=int, default=256, help="distinct query rows")
    ap.add_argument("--blocks", type=int, nargs="+", default=[1, 188, 1504, 8192])
    ap.add_argument("--target-ms", type=float, default=20.0, help="iters chosen so a launch lasts about this")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--compile-only", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    X_ = ext()
    if a.compile_only:
        print("compiled", X_.__file__); return
    if a.smoke:
        a.data = a.data[:1]; a.blocks = [1, 188]; a.repeats = 2; a.target_ms = 2.0; a.dram_rows = 20000
    dev = torch.cuda.get_device_properties(0)
    res = dict(gpu=dev.name, sms=dev.multi_processor_count, nc=a.nc, pool_rows=a.pool_rows,
               rows=[], checks=[])
    rng = np.random.default_rng(0)

    def timed(Xp, Qr, xs, cand, nb, iters, mode, team):
        f = lambda it: X_.score_bench(Xp, Qr, xs, cand, nb, it, mode, team)
        f(iters); torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        def best(it):
            b = None
            for _ in range(a.repeats):
                e0.record(); f(it); e1.record(); torch.cuda.synchronize()
                t = e0.elapsed_time(e1); b = t if b is None or t < b else b
            return b
        return best(iters), best(0)

    for DR in a.data:
        c = DR.name
        man = json.loads((DR / "manifest.json").read_text())
        assert man["metric"].startswith("ip"), c
        nrow = max(a.pool_rows, a.dram_rows)
        Xc = np.ascontiguousarray(np.load(DR / "X.npy", mmap_mode="r")[:nrow], dtype=np.float32)
        Qc = np.ascontiguousarray(np.load(DR / "Q_test.npy", mmap_mode="r")[:a.nqr], dtype=np.float32)
        d = Xc.shape[1]
        X = torch.from_numpy(Xc).cuda()
        Xp, xs, rot = E.pack_narrow(X, 4); del X; torch.cuda.empty_cache()
        Qr = E.rotate_queries(torch.from_numpy(Qc).cuda(), rot)
        team = E.auto_team(d, torch.uint8)
        nqr = Qr.shape[0]
        cand_l2 = torch.from_numpy(np.stack([rng.choice(a.pool_rows, a.nc, replace=False) for _ in range(nqr)])
                                   .astype(np.int32)).cuda()
        nbd = max(a.blocks)                         # dram: one distinct candidate block per CTA (>> L2)
        cand_dr = torch.from_numpy(rng.integers(0, Xp.shape[0], size=(nbd, a.nc)).astype(np.int32)).cuda()
        Qr_dr = Qr.repeat((nbd + nqr - 1) // nqr, 1)[:nbd].contiguous()
        # correctness
        o = {p: X_.score_bench(Xp, Qr, xs, cand_l2, nqr, 1, m, team) for p, m in PATHS.items()}
        # fp32 reference of the 4-bit score: 1 - xs * <q_rot, n - 8>
        lo = (Xp[cand_l2.long()].int() & 15); hi = (Xp[cand_l2.long()].int() >> 4)
        n = torch.stack([lo, hi], -1).view(nqr, a.nc, d).float() - 8.0
        refd = 1.0 - xs[cand_l2.long()] * (n * Qr.view(nqr, 1, d)).sum(-1)
        chk = dict(d=d, corpus=c, synq_int_bitwise=bool(torch.equal(o["synq"].view(torch.int32), o["int"].view(torch.int32))),
                   cc_vs_synq_maxabs=float((o["cc"] - o["synq"]).abs().max()),
                   synq_vs_fp32ref_maxabs=float((o["synq"] - refd).abs().max()),
                   cc_vs_fp32ref_maxabs=float((o["cc"] - refd).abs().max()))
        res["checks"].append(chk); print(json.dumps(chk), flush=True)
        del n, lo, hi, refd, o
        regimes = [("l2", nb, cand_l2, Qr) for nb in a.blocks] + [("dram", nbd, cand_dr, Qr_dr)]
        for reg, nb, cand, Qx in regimes:
            base = {}
            for p, m in PATHS.items():
                if reg == "dram":
                    iters = 1
                else:                                       # calibrate iters to ~target-ms
                    t1, _ = timed(Xp, Qx, xs, cand, nb, 8, m, team)
                    iters = int(max(8, min(1 << 16, 8 * a.target_ms / max(t1, 1e-3))))
                t, t0 = timed(Xp, Qx, xs, cand, nb, iters, m, team)
                tt = max(t - t0, 1e-6)
                ncand = nb * iters * a.nc
                cps = ncand / (tt * 1e-3)
                r = dict(d=d, path=p, tc4=m, regime=reg, blocks=nb, batch="1" if nb == 1 else "concurrent",
                         iters=iters, team=team if m == 0 else None, ms=t, ms_launch_only=t0,
                         ns_per_candidate=tt * 1e6 / ncand, ns_per_candidate_per_cta=tt * 1e6 / (iters * a.nc),
                         cand_per_s=cps, useful_gops=cps * 2 * d / 1e9,
                         plane_gops=(cps * 2 * 3 * d / 1e9) if m >= 2 else None)
                base[p] = r; res["rows"].append(r)
            for p, r in base.items():
                r["ratio_to_synq"] = r["ns_per_candidate"] / base["synq"]["ns_per_candidate"]
                print(f"d={d:4d} {reg:4s} blocks={nb:5d} {p:4s} ns/cand={r['ns_per_candidate']:8.3f} "
                      f"useful={r['useful_gops']:9.1f} Gop/s x{r['ratio_to_synq']:.2f}", flush=True)
        del Xp, xs, rot, Qr, Qr_dr, cand_l2, cand_dr; torch.cuda.empty_cache()
    write_json(a.out, **res)


if __name__ == "__main__":
    main()
