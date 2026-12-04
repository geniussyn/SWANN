r"""Stage times per query versus seed-pool size P, and the fitted cost model.

Paper: Section 6.8 (Eq. cost, T = T_select + T_setup + T_search + T_merge, fitted to the fp32
variant on GIST, NYTimes and MS MARCO-OpenAI, against the streaming bandwidth) and Fig. cost
(left: stage times per query versus P at recall 0.99 on MS MARCO-OpenAI; the search stage is
split into memory and compute parts with the measured streaming bandwidth).

  measure    seed pools are nested random prefixes of one permutation (P = 4K is a subset of
             8K, ...). For each (P, V, eps) on the fp32 corpus, best of --repeats, stage times:
               t_select  pool scan (Q x P x d GEMM, sliced) + top-V      (select_nearest)
               t_memory  per-search set-up: tables, bound, seeds           (init_states)  = T_setup
               t_search  expansion                                         (advance)
               t_merge   per-branch best-k + cross-branch merge            (branch_topk/merge)
             plus distance evaluations and expansions per query, tie-aware recall, and how close
             the chosen seeds land to the true answers.
  fit        non-negative least squares of the stage model over all given measure JSONs:
             T_search = r0 + r1 * Q*evals*d + r2 * Q*evals, so 4 / r1 is the bandwidth the
             traversal sustains on vector bytes and r2 the cost per evaluation beyond them;
             prints the median / p90 error of the total and the best P per recall target.
             Needs scipy.
  bandwidth  streaming read bandwidth of the GPU (GB/s), the reference for the fitted bandwidth
             and the memory/compute split of Fig. cost.

usage: python bench/costmodel.py bandwidth --out results/bw_stream.json
       python bench/costmodel.py measure --data $DATA/msmarco-oai3072 --graph G_swann.npy --out results/costmodel_msmarco-oai3072.json
       python bench/costmodel.py fit results/costmodel_gist-960.json results/costmodel_nytimes-256.json \
           results/costmodel_msmarco-oai3072.json
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch

from swann import engine as E, seeds as S
from common import kth_true, exact_scores_fp64, write_json


def tie_aware_recall(Qc, Xc, got, kth, k, ip):
    f = exact_scores_fp64(Qc, Xc, got, ip)
    tol = 1e-9 + 1e-7 * np.abs(kth)
    return float(np.mean((f >= (kth - tol)[:, None]).sum(1) / k))


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


def seed_rank(X, gt, seeds, ip):
    """median / p90 neighbour rank of the nearest chosen seed, over all answers."""
    xn = (X * X).sum(1)
    out = []
    for q in range(gt.shape[0]):
        g = X[torch.from_numpy(gt[q]).cuda()]
        s = X[seeds[q].long()]
        if ip:
            dmin = (-(g @ s.T)).min(1).values
            dall = -(g @ X.T)
        else:
            gn = (g * g).sum(1)[:, None]
            dmin = (gn + (s * s).sum(1)[None] - 2 * g @ s.T).min(1).values
            dall = gn + xn[None] - 2 * g @ X.T
        out.append((dall < dmin[:, None]).sum(1).cpu().numpy())
    r = np.concatenate(out)
    return float(np.median(r)), float(np.percentile(r, 90)), float(np.mean(r < 64))


def measure(argv):
    ap = argparse.ArgumentParser(prog="costmodel.py measure")
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--graph", default="G_swann.npy")
    ap.add_argument("--P", type=int, nargs="+", default=[4096, 8192, 16384, 32768, 65536, 131072, 262144])
    ap.add_argument("--V", type=int, nargs="+", default=[8, 32, 128])
    ap.add_argument("--eps", type=float, nargs="+", default=[0.01, 0.02, 0.05, 0.1, 0.2, -1.0])
    ap.add_argument("--L", type=int, default=12)
    ap.add_argument("--B", type=int, default=64)
    ap.add_argument("--team", type=int, default=16)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--rank-nq", type=int, default=500, help="queries used for the seed-rank stat")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)

    man = json.loads((a.data / "manifest.json").read_text())
    ip = man["metric"].startswith("ip")
    metric = E.METRIC_IP if ip else E.METRIC_L2
    Xc = np.load(a.data / "X.npy"); Qc = np.load(a.data / "Q_test.npy")
    gt = np.load(a.data / "gt_test_ids.npy")[:, :a.k]
    X = torch.from_numpy(Xc).cuda(); Q = torch.from_numpy(Qc).cuda()
    G = torch.from_numpy(np.load(a.data / a.graph)).cuda()
    N, d = Xc.shape; nq, k = Qc.shape[0], a.k
    D = G.shape[1]
    kth = kth_true(Q, X, Qc, Xc, k, ip)
    perm = np.random.default_rng(0).permutation(N)

    rows = []
    for P in a.P:
        pool = np.sort(perm[:P])
        pt = torch.from_numpy(pool.astype(np.int64)).cuda()
        Vp = S.pool_vectors(X, pt)
        cat_bytes = P * d * 4
        for V in a.V:
            seeds0 = pt[S.select_nearest(Q, Vp, V, metric=metric)].to(torch.int32)
            rmed, r90, r64 = seed_rank(X, gt[:a.rank_nq], seeds0[:a.rank_nq], ip)
            del seeds0
            Hc = E.cache_size(V, a.B, D)
            state_bytes = nq * V * (a.L * 10 + 4) + nq * Hc * 8   # queues + visited(H=1) + shared table
            for eps in a.eps:
                best = None
                for rep in range(a.repeats + 1):
                    t0 = sync()
                    ent = S.select_nearest(Q, Vp, V, metric=metric)
                    seeds = pt[ent].to(torch.int32)
                    t1 = sync()
                    st = E.init_states(X, Q, seeds, L=a.L, B=a.B, D=D, metric=metric,
                                       team_size=a.team, stop_eps=eps, kstop=k,
                                       shared_cache=True, shared_bound=True, exclusive=1,
                                       elide_visited=True)
                    t2 = sync()
                    E.advance(X, G, Q, st, a.B)
                    t3 = sync()
                    bi, bd = E.branch_topk(st, k)
                    ids, _ = E.merge_branches(bi, bd, k)
                    t4 = sync()
                    tm = (t1 - t0, t2 - t1, t3 - t2, t4 - t3)
                    if rep and (best is None or sum(tm) < sum(best)):
                        best = tm
                    if rep == a.repeats:
                        got = ids.cpu().numpy()
                        de = float(st.dist_evals.sum().item()) / nq
                        ex = float(st.expansions.sum().item()) / nq
                    del st, ids, bi, bd, seeds, ent
                r = dict(P=P, V=V, eps=eps, nq=nq, N=N, d=d,
                         recall_tie=tie_aware_recall(Qc, Xc, got, kth, k, ip),
                         dist_per_q=de, exp_per_q=ex,
                         t_select=best[0], t_memory=best[1], t_search=best[2], t_merge=best[3],
                         t_total=sum(best), qps=nq / sum(best),
                         seed_rank_median=rmed, seed_rank_p90=r90, seed_in_64nn=r64,
                         ln2N_over_P=float(np.log(2) * N / P),
                         catalogue_bytes=cat_bytes, state_bytes=state_bytes, Hc=Hc)
                rows.append(r)
                print(f"P={P:6d} V={V:3d} eps={eps:5.2f} rec={r['recall_tie']:.4f} dist={de:7.0f} "
                      f"sel={best[0]*1e3:7.2f} mem={best[1]*1e3:6.2f} srch={best[2]*1e3:7.2f} "
                      f"mrg={best[3]*1e3:5.2f} ms qps={r['qps']:9,.0f} rank={rmed:.0f}(ln2N/P={r['ln2N_over_P']:.0f})",
                      flush=True)
        del Vp; torch.cuda.empty_cache()
    write_json(a.out, corpus=man["corpus"], rows=rows)



def fit_files(files):
    """Least-squares fit of the stage model to costmodel JSONs (all corpora jointly)."""
    from scipy.optimize import nnls

    rows = []
    for f in files:
        d = json.load(open(f))
        for r in d["rows"]:
            r["corpus"] = d["corpus"]; rows.append(r)

    def fit(name, feats, y):
        A = np.array(feats, dtype=float); y = np.array(y, dtype=float)
        sc = A.max(0); sc[sc == 0] = 1
        c, _ = nnls(A / sc, y); c = c / sc
        pred = A @ c
        r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        mape = np.median(np.abs(pred - y) / y)
        print(f"{name:9s} R2={r2:.4f} median|err|={mape*100:.1f}%  coef={['%.3g' % x for x in c]}")
        return c, pred

    Q = lambda r: r["nq"]
    cs, ps = fit("T_select", [[1, Q(r) * r["P"] * r["d"], Q(r) * r["P"]] for r in rows], [r["t_select"] for r in rows])
    cm, pm = fit("T_memory", [[1, Q(r) * r["Hc"], Q(r) * r["V"] * r["d"]] for r in rows], [r["t_memory"] for r in rows])
    cr, pr = fit("T_search", [[1, Q(r) * r["dist_per_q"] * r["d"], Q(r) * r["dist_per_q"]] for r in rows], [r["t_search"] for r in rows])
    print(f"  -> select GEMM {2/cs[1]/1e12:.1f} TFLOP/s effective; search {4/cr[1]/1e9:.0f} GB/s effective on "
          f"vector bytes, {cr[2]*1e9:.2f} ns per evaluation overhead; table clear {8/cm[1]/1e9 if cm[1] else float('nan'):.0f} GB/s")
    tot_pred = ps + pm + pr + np.array([r["t_merge"] for r in rows])
    err = np.abs(tot_pred - np.array([r["t_total"] for r in rows])) / np.array([r["t_total"] for r in rows])
    print(f"T_total  median|err|={np.median(err)*100:.1f}%  p90={np.percentile(err,90)*100:.1f}%")

    for corpus in sorted(set(r["corpus"] for r in rows)):
        rs = [r for r in rows if r["corpus"] == corpus]
        print(f"\n## {corpus}  (N={rs[0]['N']:,}, d={rs[0]['d']}, Q={rs[0]['nq']})")
        print("seed proximity: P -> median rank of nearest seed (V=32) vs ln2*N/P")
        for P in sorted(set(r["P"] for r in rs)):
            x = [r for r in rs if r["P"] == P and r["V"] == 32][0]
            print(f"  P={P:7d}: {x['seed_rank_median']:7.0f}  (pred {x['ln2N_over_P']:7.1f}), answers with seed in 64-NN {x['seed_in_64nn']:.2f}, "
                  f"catalogue {x['catalogue_bytes']/2**20:.0f} MiB")
        targets = [0.90, 0.95, 0.97, 0.98, 0.99, 0.995]
        print("best config per target (measured total time, selection+memory+search+merge):")
        print(f"  {'target':>6} {'P*':>7} {'V':>4} {'eps':>5} {'QPS':>9} | {'sel%':>5} {'mem%':>5} {'srch%':>6} | best QPS at P=4096")
        for t in targets:
            ok = [r for r in rs if r["recall_tie"] >= t]
            if not ok:
                print(f"  {t:6.3f}  unreachable"); continue
            b = max(ok, key=lambda r: r["qps"])
            ok4 = [r for r in ok if r["P"] == 4096]
            b4 = max(ok4, key=lambda r: r["qps"]) if ok4 else None
            tt = b["t_total"]
            print(f"  {t:6.3f} {b['P']:7d} {b['V']:4d} {b['eps']:5.2f} {b['qps']:9,.0f} | {b['t_select']/tt*100:5.1f} "
                  f"{b['t_memory']/tt*100:5.1f} {b['t_search']/tt*100:6.1f} | "
                  + (f"{b4['qps']:9,.0f} ({b['qps']/b4['qps']:.2f}x)" if b4 else "unreachable"))
        print("recall ceiling by P:", {P: round(max(r["recall_tie"] for r in rs if r["P"] == P), 4) for P in sorted(set(r["P"] for r in rs))})

def bandwidth(argv):
    """Streaming read bandwidth of this GPU (GB/s): sum over a 2 GiB fp32 tensor, best of 12."""
    ap = argparse.ArgumentParser(prog="costmodel.py bandwidth")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    x = torch.empty(2 * 1024**3 // 4, dtype=torch.float32, device="cuda").uniform_()
    best = 0.0
    for _ in range(12):
        torch.cuda.synchronize(); s = torch.cuda.Event(True); e = torch.cuda.Event(True)
        s.record(); x.sum(); e.record(); torch.cuda.synchronize()
        best = max(best, x.numel() * 4 / (s.elapsed_time(e) / 1e3) / 1e9)
    print(best)
    write_json(a.out, gpu=torch.cuda.get_device_name(), bw_stream_GBps=best)


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("measure", "fit", "bandwidth"):
        print(__doc__); sys.exit(0 if sys.argv[1:2] in (["-h"], ["--help"]) else 2)
    cmd, argv = sys.argv[1], sys.argv[2:]
    if cmd == "measure":
        measure(argv)
    elif cmd == "fit":
        fit_files(argv)
    else:
        bandwidth(argv)


if __name__ == "__main__":
    main()
