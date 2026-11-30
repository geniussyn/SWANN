"""gpuann (dev-gpuann) 4-bit path: CUDA-core nib4 vs Tensor Core u4 MMA. MS MARCO (Cohere 1024)."""
import os, sys, json, time, argparse, numpy as np, torch
import gpuann.engine as E
ap = argparse.ArgumentParser()
ap.add_argument("--data", default="/dev/shm/swann/msmarco-1m")
ap.add_argument("--graph", default="G_d64.npy")
ap.add_argument("--mode", default="check")          # check | bench
ap.add_argument("--batch", type=int, nargs="+", default=[10000])
ap.add_argument("--V", type=int, nargs="+", default=[4, 8, 16])
ap.add_argument("--L", type=int, nargs="+", default=[12])
ap.add_argument("--eps", type=float, nargs="+", default=[0.0, 0.05, 0.1, 0.2])
ap.add_argument("--depth", type=int, default=32)
ap.add_argument("--repeats", type=int, default=3)
ap.add_argument("--out", default=None)
ap.add_argument("--modes", type=int, nargs="+", default=[0, 1, 2])
ap.add_argument("--check-mode", type=int, default=2)
a = ap.parse_args()
torch.backends.cuda.matmul.allow_tf32 = True
E.overflow_guard(False)
X = torch.from_numpy(np.load(f"{a.data}/X.npy")).cuda()
Q = torch.from_numpy(np.load(f"{a.data}/Q_test.npy")).cuda().contiguous()
gt = torch.from_numpy(np.load(f"{a.data}/gt_test_ids.npy")).cuda().long()
G = torch.from_numpy(np.load(f"{a.data}/{a.graph}")).cuda().contiguous()
N, d = X.shape
codes, xs, rot = E.pack4(X)
Xh = X.half().contiguous()
dg = E.graph_degrees(G)
g = torch.Generator(device="cpu").manual_seed(0)
pool = torch.randperm(N, generator=g)[:4096].sort().values.cuda()
cat = X[pool].contiguous()
def run(Qb, V, L, eps, tc):
    E.ext().set_tc4(int(tc))
    seeds = pool[(Qb @ cat.T).topk(V, dim=1).indices].to(torch.int32)
    Qr = E.rotate_queries(Qb, rot)
    ids, dist, st = E.search(codes, G, Qr, seeds, k=10, L=L, B=64, metric=E.METRIC_IP,
                             policy=E.POLICY_BEST, stop_eps=eps, deg=dg, shared_cache=True,
                             exclusive=True, shared_bound=True, elide_visited=True, team_size=16, xscale=xs, xbits=4)
    fin = E.rerank(st, Xh, Qb, k=10, depth=a.depth, metric=E.METRIC_IP) if a.depth else ids
    return fin, st
rec = lambda ids, g_: (ids[:, :, None].long() == g_[:, None, :]).any(-1).float().mean().item()
if a.mode == "check":
    Qb = Q[:500]
    fin, st = run(Qb, 8, 12, 0.1, a.check_mode)
    ids = st.ids.reshape(len(Qb), -1).long(); dd = st.dist.reshape(len(Qb), -1)
    Qr = E.rotate_queries(Qb, rot)
    lo = Qr.min(1, keepdim=True).values; hi = Qr.max(1, keepdim=True).values
    de = torch.where(hi > lo, (hi - lo) / 4095, torch.ones_like(hi))
    qq = torch.clamp(torch.round((Qr - lo) / de), 0, 4095).to(torch.int64)       # host-side mirror of the kernel quantiser
    ok = ids >= 0
    m = ok.nonzero()
    qi, ci = m[:, 0], ids[ok]
    nib = torch.stack([(codes[ci] >> 0) & 15, (codes[ci] >> 4) & 15], -1).reshape(len(ci), d).to(torch.int64)
    S = (qq[qi] * nib).sum(1); sn = nib.sum(1) - 8 * d; qs = qq[qi].sum(1)
    acc = lo[qi, 0].double() * sn.double() + de[qi, 0].double() * (S - 8 * qs).double()
    d_tc = 1 - xs[ci].double() * acc
    d_fp = 1 - xs[ci].double() * (Qr[qi].half().double() * (nib - 8).double()).sum(1)   # team_dist<nib4> (fp16 q)
    got = dd[ok].double()
    e_tc, e_fp = (got - d_tc).abs(), (got - d_fp).abs()
    print(f"entries {len(got)}: match TC formula {(e_tc < 1e-4).float().mean():.4f} | match fp16-team formula {(e_fp < 1e-4).float().mean():.4f} "
          f"| either {((e_tc < 1e-4) | (e_fp < 1e-4)).float().mean():.4f} | max err TC {e_tc.min().item() if False else e_tc.max().item():.2e}")
    print(f"TC formula vs fp16-team formula rms {(d_tc - d_fp).pow(2).mean().sqrt():.2e}, spread {d_fp.std():.2e}")
    for tc in [0, 1, 2]:
        fin, st = run(Q[:2000], 8, 12, 0.1, tc)
        print(f"tc={tc}: recall@10 after rescore {rec(fin, gt[:2000]):.4f}  evals/q {st.dist_evals.sum().item()/2000:.0f}")
else:
    out = open(a.out, "a") if a.out else None
    for nb in a.batch:
        for V in a.V:
            for L in a.L:
                for eps in a.eps:
                    for tc in a.modes:
                        tt, fins = 0.0, []
                        for s in range(0, len(Q), nb):
                            Qb = Q[s:s + nb]
                            run(Qb, V, L, eps, tc); torch.cuda.synchronize()
                            best = 1e9
                            for r in range(a.repeats):
                                t = time.perf_counter(); fin, st = run(Qb, V, L, eps, tc); torch.cuda.synchronize()
                                best = min(best, time.perf_counter() - t)
                            tt += best; fins.append(fin)
                            if nb < len(Q) and s // nb >= 9: break
                        fin = torch.cat(fins)
                        r_ = dict(arm={0: "4bit", 1: "4bit_tc_u4", 2: "4bit_tc_i8"}[tc], batch=nb, V=V, L=L, eps=eps,
                                  recall10=round(rec(fin, gt[:len(fin)]), 4), qps=round(len(fin) / tt, 1),
                                  evals_per_q=round(st.dist_evals.sum().item() / Qb.shape[0], 1))
                        print(json.dumps(r_), flush=True)
                        if out: out.write(json.dumps(r_) + "\n"); out.flush()
