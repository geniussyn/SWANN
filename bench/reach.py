"""When does a single-entry search first evaluate each exact answer? (CPU only.)

Paper: Figure "reach" (Section 2, right panel: one HNSW search at recall@10 about
0.99; share of all exact top-10 answers evaluated within the first e distance
evaluations, with marks where 50% and 98% are reached) and the text around it
(answer pieces phi_1, "98% takes 3.3-55x the evaluations of 50%").

Three steps, all on the CPU (no GPU is touched):

  hnsw    build an HNSW graph with faiss (IndexHNSWFlat, M = 32 so layer 0 has
          degree 64, efConstruction 200; inner product for normalised corpora,
          L2 otherwise) and save all layers: <data>/G_hnsw32_l0.npy,
          G_hnsw32_all.npz, G_hnsw32.json.
  trace   replay one search per query with exact fp32 distances and record the
          order in which nodes are evaluated:
            hnsw   hnswlib/faiss search: greedy descent through layers max..1 from
                   the entry point (every neighbour evaluated), then best-first on
                   layer 0 with ef (candidate heap, result heap of size ef, visited
                   set; stop when the best candidate is worse than the worst result
                   and the result heap is full);
            cagra  CAGRA single_cta-like, search width 1: a list of itopk random
                   nodes (all evaluated), then repeatedly expand the best unexpanded
                   node, keep the itopk best, stop when all are expanded.
          The budget (ef / itopk) is tuned on the first 200 queries (smallest grid
          value reaching recall@10 >= 0.95 resp. 0.99) and then run on all queries.
          Answer pieces are the connected components of a query's exact top-10
          under mutual 1-hop adjacency in the searched graph (phi_1).
          Writes <out>/reach_<corpus>_<search>.json (tuning, budgets, recall,
          piece statistics) and reach_<corpus>_<search>_{r95,r99}.npz (pos = first
          evaluation index of each top-10 answer, 0 = never; nevals; ids; budget).
  curve   from the r99 .npz files: the reach curve of each corpus and the
          evaluations at which 50% and 98% of all answers are reached (CAGRA's
          itopk initial evaluations are subtracted; HNSW's x includes the upper
          layers); optionally plots it (--plot, needs matplotlib).

usage:
  python bench/reach.py hnsw  --data $DATA/gist-960
  python bench/reach.py trace --data $DATA/gist-960 --search hnsw --procs 96 --out results/reach
  python bench/reach.py curve --runs results/reach/reach_{gist-960,nytimes-256,msmarco-oai3072,nq-qwen4096}_hnsw_r99.npz \
      --out results/reach/curve.json [--plot results/reach/reach.pdf]
"""
import argparse
import heapq
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")                  # one BLAS thread per worker process (trace)
import numpy as np                                  # noqa: E402

GRID = {"hnsw": [10, 12, 16, 20, 24, 32, 40, 48, 64, 80, 96, 128, 160, 192, 256, 320, 384, 512, 640, 768,
                 1024, 1280, 1536, 2048, 3072, 4096],
        "cagra": [16, 20, 24, 32, 40, 48, 64, 80, 96, 128, 160, 192, 256, 320, 384, 512, 640, 768, 1024,
                  1280, 1536, 2048, 3072, 4096, 6144, 8192]}
TARGETS = {"r95": 0.95, "r99": 0.99}
NTUNE = 200
W = {}


# ----------------------------------------------------------------- HNSW build (faiss)
def cmd_hnsw(a):
    import faiss
    D = a.data
    f0, fa, fj = D / "G_hnsw32_l0.npy", D / "G_hnsw32_all.npz", D / "G_hnsw32.json"
    if f0.exists() or fa.exists():
        print(D, "HNSW graph exists, skip"); return
    faiss.omp_set_num_threads(a.threads or os.cpu_count())   # OMP_NUM_THREADS=1 is set for trace workers
    ip = json.loads((D / "manifest.json").read_text())["metric"].startswith("ip")
    t0 = time.time()
    X = np.ascontiguousarray(np.load(D / "X.npy"), dtype=np.float32)
    n, d = X.shape
    tl = time.time() - t0
    idx = faiss.IndexHNSWFlat(d, a.M, faiss.METRIC_INNER_PRODUCT if ip else faiss.METRIC_L2)
    idx.hnsw.efConstruction = a.efc
    t1 = time.time(); idx.add(X); tb = time.time() - t1
    h = idx.hnsw
    levels = faiss.vector_to_array(h.levels).astype(np.int32)          # level+1 per node
    offsets = faiss.vector_to_array(h.offsets).astype(np.int64)
    neighbors = faiss.vector_to_array(h.neighbors).astype(np.int32)
    cum = faiss.vector_to_array(h.cum_nneighbor_per_level).astype(np.int64)
    deg0 = int(cum[1] - cum[0])
    L0 = np.empty((n, deg0), np.int32)
    base = offsets[:n] + cum[0]
    for j in range(deg0):
        L0[:, j] = neighbors[base + j]
    np.save(f0, L0)
    np.savez(fa, levels=levels, offsets=offsets, neighbors=neighbors, cum_nneighbor_per_level=cum,
             entry_point=np.int64(h.entry_point), max_level=np.int64(h.max_level))
    info = dict(M=a.M, efConstruction=a.efc, metric="ip" if ip else "l2", n=n, d=d, deg0=deg0,
                max_level=int(h.max_level), entry_point=int(h.entry_point),
                nodes_per_level=[int((levels > l).sum()) for l in range(int(h.max_level) + 1)],
                deg0_mean=float((L0 >= 0).sum(1).mean()), load_seconds=tl, build_seconds=tb,
                threads=faiss.omp_get_max_threads(), faiss=faiss.__version__)
    fj.write_text(json.dumps(info, indent=1))
    print(json.dumps(info))


# ----------------------------------------------------------------- answer pieces
def piece_labels(gt, G):
    """Component label of every exact top-k slot under mutual 1-hop adjacency in G."""
    nq, k = gt.shape
    N1 = {int(u): set(int(v) for v in G[u] if v >= 0) for u in np.unique(gt)}
    lab = np.zeros((nq, k), dtype=np.int32)
    for q in range(nq):
        a = [int(x) for x in gt[q]]
        par = list(range(k))

        def find(x):
            while par[x] != x:
                par[x] = par[par[x]]; x = par[x]
            return x
        for i in range(k):
            for j in range(i + 1, k):
                u, v = a[i], a[j]
                if v in N1[u] and u in N1[v]:
                    par[find(i)] = find(j)
        roots = {}
        for i in range(k):
            lab[q, i] = roots.setdefault(find(i), len(roots))
    return lab


# ----------------------------------------------------------------- CPU searches
def init(data, g):
    D = Path(data)
    W["ip"] = json.loads((D / "manifest.json").read_text())["metric"].startswith("ip")
    W["X"] = np.load(D / "X.npy", mmap_mode="r")
    W["Q"] = np.load(D / "Q_test.npy").astype(np.float32)
    W["g"] = g
    if g == "hnsw":
        W["G"] = np.load(D / "G_hnsw32_l0.npy", mmap_mode="r")
        z = np.load(D / "G_hnsw32_all.npz")
        W["nbr"], W["offsets"] = z["neighbors"], z["offsets"]
        W["cum"], W["ep"], W["maxl"] = z["cum_nneighbor_per_level"], int(z["entry_point"]), int(z["max_level"])
    else:
        W["G"] = np.load(D / W.get("cagra_graph", "G_cagra64.npy"), mmap_mode="r")
    W["vis"] = np.zeros(W["X"].shape[0], np.bool_)


def dist(ids, q):
    V = np.asarray(W["X"][ids], dtype=np.float32)
    if W["ip"]:
        return -(V @ q)
    df = V - q
    return np.einsum("ij,ij->i", df, df)


def ounique(a):
    """order-preserving unique (a node listed twice in a row is evaluated once)"""
    _, i = np.unique(a, return_index=True)
    return a[np.sort(i)] if i.size != a.size else a


def hnsw_search(q, ef):
    tr = []
    nbr, off, cum = W["nbr"], W["offsets"], W["cum"]
    cur = W["ep"]; tr.append(cur); cd = float(dist(np.array([cur]), q)[0])
    for l in range(W["maxl"], 0, -1):
        changed = True
        while changed:
            changed = False
            nb = nbr[off[cur] + cum[l]: off[cur] + cum[l + 1]]
            nb = nb[nb >= 0]
            if nb.size == 0:
                break
            ds = dist(nb, q); tr.extend(nb.tolist())
            for v, dv in zip(nb.tolist(), ds.tolist()):        # hnswlib: sequential, updates curdist
                if dv < cd:
                    cd, cur, changed = dv, v, True
    nup = len(tr)
    G, vis = W["G"], W["vis"]
    touched = [cur]; vis[cur] = True
    cand = [(cd, cur)]; top = [(-cd, cur)]; lb = cd
    while cand:
        dc, c = heapq.heappop(cand)
        if dc > lb and len(top) >= ef:
            break
        nb = np.asarray(G[c]); nb = nb[nb >= 0]
        nb = ounique(nb[~vis[nb]])
        if nb.size == 0:
            continue
        vis[nb] = True; touched.extend(nb.tolist())
        ds = dist(nb, q); tr.extend(nb.tolist())
        for v, dv in zip(nb.tolist(), ds.tolist()):
            if len(top) < ef or dv < lb:
                heapq.heappush(cand, (dv, v)); heapq.heappush(top, (-dv, v))
                if len(top) > ef:
                    heapq.heappop(top)
                lb = -top[0][0]
    vis[np.array(touched)] = False
    res = sorted((-d, v) for d, v in top)[:10]
    return np.array([v for _, v in res]), np.array(tr, np.int32), nup


def cagra_search(q, itopk, qi):
    G, vis, n = W["G"], W["vis"], W["X"].shape[0]
    rng = np.random.default_rng(1_000_003 + qi)
    init_ids = rng.choice(n, size=itopk, replace=False).astype(np.int64)
    vis[init_ids] = True; touched = [init_ids]
    ids = init_ids; ds = dist(ids, q); exp = np.zeros(itopk, np.bool_)
    o = np.argsort(ds, kind="stable"); ids, ds = ids[o], ds[o]
    tr = [init_ids]
    while True:
        un = np.flatnonzero(~exp)
        if un.size == 0:
            break
        p = un[0]; exp[p] = True
        nb = np.asarray(G[ids[p]]).astype(np.int64); nb = nb[nb >= 0]
        nb = ounique(nb[~vis[nb]])
        if nb.size == 0:
            continue
        vis[nb] = True; touched.append(nb); tr.append(nb)
        dn = dist(nb, q)
        ids = np.concatenate([ids, nb]); ds = np.concatenate([ds, dn])
        exp = np.concatenate([exp, np.zeros(nb.size, np.bool_)])
        o = np.argsort(ds, kind="stable")[:itopk]
        ids, ds, exp = ids[o], ds[o], exp[o]
    vis[np.concatenate(touched)] = False
    return ids[:10], np.concatenate(tr).astype(np.int32), 0


def work(args):
    qs, budget = args
    out = []
    for qi in qs:
        q = W["Q"][qi]
        if W["g"] == "hnsw":
            r, tr, nup = hnsw_search(q, budget)
        else:
            r, tr, nup = cagra_search(q, budget, qi)
        out.append((qi, r, tr, nup))
    return out


def run(pool, qs, budget, nproc):
    ch = [(qs[i::nproc * 4], budget) for i in range(nproc * 4)]
    ch = [c for c in ch if len(c[0])]
    res = {}
    for part in pool.imap_unordered(work, ch):
        for qi, r, tr, nup in part:
            res[qi] = (r, tr, nup)
    return [res[qi] for qi in qs]


def id_recall(R, gt):
    return float(np.mean([len(set(r.tolist()) & set(g.tolist())) / 10 for r, g in zip(R, gt)]))


def qstats(v):
    v = np.asarray(v, float)
    if v.size == 0:
        return dict(n=0)
    p = np.percentile(v, [25, 50, 75, 90])
    return dict(n=int(v.size), p25=float(p[0]), median=float(p[1]), p75=float(p[2]), p90=float(p[3]),
                mean=float(v.mean()))


def metrics(pos, nev, lab):
    """pos: nq x 10 first evaluation index (1-based, 0 = never); lab: nq x 10 piece labels."""
    phi = lab.max(1) + 1
    first, gaps, comp_all, comp_m, comp_done = [], [], [], [], [0, 0]
    comp_m_done = [0, 0]
    miss = {"singleton": [0, 0], "ge2": [0, 0]}
    for i in range(lab.shape[0]):
        reach = []
        for c in range(phi[i]):
            m = lab[i] == c; p = pos[i][m]; sz = int(m.sum())
            key = "singleton" if sz == 1 else "ge2"
            miss[key][1] += 1
            if (p > 0).sum() == 0:
                miss[key][0] += 1; continue
            r = int(p[p > 0].min()); reach.append(r)
            if sz >= 2:
                done = bool((p > 0).all())
                e = (int(p.max()) if done else int(nev[i])) - r
                comp_all.append(e); comp_done[0] += done; comp_done[1] += 1
                if phi[i] >= 2:
                    comp_m.append(e); comp_m_done[0] += done; comp_m_done[1] += 1
        if phi[i] >= 2 and reach:
            reach.sort(); first.append(reach[0])
            gaps.extend(np.diff(reach).tolist())
    multi = phi >= 2
    return dict(
        n_queries=int(lab.shape[0]), n_queries_phi_ge2=int(multi.sum()),
        n_pieces=int(phi.sum()), n_pieces_in_phi_ge2=int(phi[multi].sum()),
        evals_per_query=qstats(nev), evals_per_query_phi_ge2=qstats(nev[multi]),
        to_first_piece=qstats(first), piece_to_piece_gap=qstats(gaps),
        within_piece_completion_phi_ge2=qstats(comp_m),
        within_piece_completion_phi_ge2_completed=comp_m_done[0],
        within_piece_completion_all=qstats(comp_all),
        within_piece_completion_all_completed=comp_done[0],
        missed=dict(singleton=dict(missed=miss["singleton"][0], total=miss["singleton"][1],
                                   share=miss["singleton"][0] / max(1, miss["singleton"][1])),
                    ge2=dict(missed=miss["ge2"][0], total=miss["ge2"][1],
                             share=miss["ge2"][0] / max(1, miss["ge2"][1]))))


def first_pos(tr, gt_row):
    pos = np.zeros(gt_row.size, np.int64)
    hit = np.flatnonzero(np.isin(tr, gt_row))
    where = {v: j for j, v in enumerate(gt_row.tolist())}
    for h in hit.tolist():
        j = where[int(tr[h])]
        if pos[j] == 0:
            pos[j] = h + 1
    return pos


def cmd_trace(a):
    D, g, nproc = a.data, a.search, a.procs
    c = json.loads((D / "manifest.json").read_text()).get("corpus", D.name)
    gt = np.load(D / "gt_test_ids.npy")[:, :10].astype(np.int64)
    nq = gt.shape[0]
    T0 = time.time()
    gname = "G_hnsw32_l0.npy" if g == "hnsw" else a.cagra_graph
    lab = piece_labels(gt, np.ascontiguousarray(np.load(D / gname, mmap_mode="r")))
    phi = lab.max(1) + 1
    out = dict(corpus=c, graph=gname, search=g, nq=int(nq), ntune=NTUNE,
               phi1=dict(mean=float(phi.mean()), median=float(np.median(phi)),
                         share_eq1=float((phi == 1).mean()), share_ge2=float((phi >= 2).mean()),
                         share_ge4=float((phi >= 4).mean())),
               label_seconds=time.time() - T0, tune=[], runs={})
    if g == "hnsw" and (D / "G_hnsw32.json").exists():
        out["build"] = json.loads((D / "G_hnsw32.json").read_text())
    a.out.mkdir(parents=True, exist_ok=True)
    W["cagra_graph"] = a.cagra_graph
    with Pool(nproc, initializer=init, initargs=(str(D), g)) as pool:
        tq = list(range(min(NTUNE, nq)))
        t = time.time()
        chosen = {}
        for b in GRID[g]:
            R = run(pool, tq, b, nproc)
            rc = id_recall([r[0] for r in R], gt[tq])
            out["tune"].append(dict(budget=b, recall=rc, evals_mean=float(np.mean([r[1].size for r in R]))))
            print(c, g, "tune", b, rc, flush=True)
            for k, v in TARGETS.items():
                if k not in chosen and rc >= v:
                    chosen[k] = b
            if len(chosen) == len(TARGETS):
                break
        out["tune_seconds"] = time.time() - t
        out["target_met"] = {k: k in chosen for k in TARGETS}
        for k in TARGETS:                            # target not reached within the grid: largest budget
            if k not in chosen:
                chosen[k] = GRID[g][-1]
        out["budgets"] = chosen
        allq = list(range(nq))
        for k, b in chosen.items():
            t = time.time()
            R = run(pool, allq, b, nproc)
            ts = time.time() - t
            ids = np.stack([r[0] for r in R]); nev = np.array([r[1].size for r in R])
            nup = np.array([r[2] for r in R])
            pos = np.stack([first_pos(r[1], gt[i]) for i, r in enumerate(R)])
            toff = np.concatenate([[0], np.cumsum(nev)]).astype(np.int64)
            np.savez_compressed(a.out / f"reach_{c}_{g}_{k}.npz", pos=pos, nevals=nev, nupper=nup, ids=ids,
                                trace=np.concatenate([r[1] for r in R]), toff=toff, budget=b,
                                search=g, corpus=c)
            rc = id_recall(list(ids), gt)
            m = metrics(pos, nev, lab)
            m.update(budget=b, budget_name="ef" if g == "hnsw" else "itopk", recall=rc, run_seconds=ts,
                     nupper=qstats(nup) if g == "hnsw" else None)
            out["runs"][k] = m
            print(c, g, k, b, "recall", rc, "secs", round(ts, 1), flush=True)
    out["total_seconds"] = time.time() - T0
    p = a.out / f"reach_{c}_{g}.json"
    p.write_text(json.dumps(out, indent=1))
    print("wrote", p)


# ----------------------------------------------------------------- curve
def cmd_curve(a):
    res, curves = [], []
    for f in a.runs:
        z = np.load(f)
        g, c = str(z["search"]), str(z["corpus"])
        pos = z["pos"].astype(float)
        pos[pos <= 0] = np.inf
        if g == "cagra":
            pos = pos - float(z["budget"])        # itopk random initialisation evaluations come first
        v = np.sort(pos.ravel()); N = v.size
        fin = v[np.isfinite(v)]
        x = np.unique(np.clip(fin, 1, None))
        y = np.searchsorted(np.clip(fin, 1, None), x, side="right") / N
        e50, e98 = v[int(np.ceil(.5 * N)) - 1], v[int(np.ceil(.98 * N)) - 1]
        r = dict(corpus=c, search=g, budget=int(z["budget"]), answers=int(N),
                 reached=float(np.isfinite(v).mean()), e50=float(e50), e98=float(e98),
                 ratio_98_50=float(e98 / e50) if np.isfinite(e98) else None)
        res.append(r); curves.append((c, x, y, e50, e98))
        print(r)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(dict(rows=res, curves=[dict(corpus=c, x=x.tolist(), share=y.tolist())
                                                       for c, x, y, _, _ in curves]), indent=1))
    print("wrote", a.out)
    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(3.2, 2.6))
        for c, x, y, e50, e98 in curves:
            ln, = ax.plot(x, y * 100, lw=1.1, label=c)
            if np.isfinite(e98):
                ax.plot([e50, e98], [50, 98], ls="none", marker="o", ms=3, color=ln.get_color())
        ax.set_xscale("log"); ax.set_ylim(0, 100); ax.grid(True)
        ax.set_xlabel("Distance computations"); ax.set_ylabel("Answers reached (%)")
        ax.legend(frameon=False, fontsize=7)
        fig.tight_layout(); fig.savefig(a.plot)
        print("wrote", a.plot)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("hnsw", help="build the faiss HNSW graph (all layers)")
    h.add_argument("--data", type=Path, required=True)
    h.add_argument("--M", type=int, default=32)
    h.add_argument("--efc", type=int, default=200)
    h.add_argument("--threads", type=int, default=0, help="faiss OpenMP threads (0 = all CPUs)")
    t = sub.add_parser("trace", help="replay single-entry searches and record evaluation order")
    t.add_argument("--data", type=Path, required=True)
    t.add_argument("--search", choices=["hnsw", "cagra"], default="hnsw")
    t.add_argument("--cagra-graph", default="G_cagra64.npy", help="graph file for --search cagra")
    t.add_argument("--procs", type=int, default=os.cpu_count())
    t.add_argument("--out", type=Path, required=True, help="output directory")
    c = sub.add_parser("curve", help="reach curves and 50%%/98%% marks from the r99 traces")
    c.add_argument("--runs", type=Path, nargs="+", required=True)
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--plot", type=Path, default=None)
    a = ap.parse_args()
    if a.cmd in ("hnsw", "trace"):
        os.environ["CUDA_VISIBLE_DEVICES"] = ""      # CPU only
    {"hnsw": cmd_hnsw, "trace": cmd_trace, "curve": cmd_curve}[a.cmd](a)


if __name__ == "__main__":
    main()
