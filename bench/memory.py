"""GPU memory of every index: resident during search and peak during the build.

Paper: Table "build" (columns "Res." and "Peak", MS MARCO-OpenAI) and the search
memory of the size study (Section 6.7: graph, codes and rerank copy at 1M..6M,
plus the work space of a batch; `child swann_resident` on each size).

Two numbers per system, both on the GPU:
  build_peak_gib  peak device-wide used memory while the build process runs, from
                  nvidia-smi polled every 20 ms, minus the idle reading before it
                  starts. It includes the CUDA context, the corpus upload the builder
                  needs and allocator caching -- one definition for every system.
  resident_gib    what the search keeps on the GPU: device-wide used memory
                  (cudaMemGetInfo) once the index is loaded, minus the reading right
                  after the CUDA context exists and minus the queries. For SWANN it
                  is the torch allocator's view: graph + degree array, 4-bit codes and
                  scales, rotation, fp16 rerank copy and the seed pool.

Systems measured here (`run`):
  SWANN        build: bench/build_graph.py (graph written to --scratch);
               resident: `child swann_resident` (4-bit codes + fp16 copy + graph + pool)
  CAGRA fp16   build: cuvs cagra.build(degree 64, intermediate 128) on the fp32 corpus;
               resident: cagra.from_graph(G_cagra64, fp16) + warm search at a pinned setting
  CAGRA-VPQ    build: the same graph build + VPQ compression (pq_bits 8, pq_dim d/4);
               resident: taken from bench/baselines/cagra_vpq_rerank.py's JSON (--vpq-json)
  IVF-RaBitQ   build + resident: cuVS IVF-RaBitQ, 4096 lists, 7 bits, warm search at 1024 probes
  Jasper       build: Graph.build(fp16, R 64, l2, alpha 1.2) + build_rabitq(4);
               resident: from bench/baselines/jasper.py mem's JSON (--jasper-json)
  GPiPNN       build: bench/baselines/gpipnn_build.py at the paper setting and at ours;
               resident: Jasper layout of G_gpipnn_paper, CAGRA kernel on G_gpipnn_1.2_r4 (fp16)
Each child runs alone; run this on an otherwise idle GPU (it waits while another
compute process is present). cuVS children run under --cuvs-python (a Python with
cuvs, pylibraft and cupy); Jasper children need Jasper's package on PYTHONPATH.

usage:
  python bench/memory.py run --data $DATA/msmarco-oai3072 --cuvs-python $CUVS_PY \
      --cagra-pins results/pins_cagra_msmarco-oai3072.json \
      --vpq-json results/cagra_vpq_rr_msmarco-oai3072.json --jasper-json results/jasper_mem_msmarco-oai3072.json \
      --out results/memory_msmarco-oai3072.json
  python bench/memory.py child swann_resident --data $DATA/msmarco-qwen4096-6M --graph G_swann.npy \
      --out results/memory_swann_6M.json
"""
import argparse
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE / "baselines"
GIB = 2**30


# ================================================================= children
def out(**kw):
    print("MEMJSON " + json.dumps(kw), flush=True)


def load(data):
    man = json.loads((Path(data) / "manifest.json").read_text())
    Xc = np.ascontiguousarray(np.load(Path(data) / "X.npy", mmap_mode="r")[:man["n"]])
    Qc = np.load(Path(data) / "Q_test.npy")
    return man, man["metric"].startswith("ip"), Xc, Qc


def cuvs_child(mode, a):
    import cupy as cp
    from pylibraft.common import device_ndarray
    from cuvs.neighbors import cagra
    sys.path.insert(0, str(BASE))
    from _util import full_rows
    sync = cp.cuda.runtime.deviceSynchronize
    pool = cp.get_default_memory_pool()

    def used():
        sync(); pool.free_all_blocks(); f, t = cp.cuda.runtime.memGetInfo(); return t - f
    cp.zeros(1); base = used()
    man, ip, Xc, Qc = load(a.data)
    metric = "inner_product" if ip else "sqeuclidean"
    r = dict(mode=mode, corpus=man["corpus"], n=int(Xc.shape[0]), d=int(Xc.shape[1]), baseline_gib=base / GIB)
    if mode in ("cagra_build", "vpq_build"):
        Xd = device_ndarray(Xc); sync(); r["after_upload_gib"] = (used() - base) / GIB
        t = time.perf_counter()
        idx = cagra.build(cagra.IndexParams(metric=metric, graph_degree=64, intermediate_graph_degree=128), Xd)
        sync(); r["graph_build_s"] = time.perf_counter() - t
        r["after_build_gib"] = (used() - base) / GIB
        if mode == "vpq_build":
            from cuvs.common import make_device_pq_dataset
            from cuvs.preprocessing.quantize import pq
            pq_dim = a.pq_dim or Xc.shape[1] // 4
            G = cp.asarray(idx.graph).astype(cp.uint32).copy(); del idx; sync()   # the graph stays resident
            t = time.perf_counter()
            make_device_pq_dataset(pq.PQDatasetParams(pq_bits=8, pq_dim=pq_dim, vq_n_centers=0,
                                                      kmeans_n_iters=25), Xd)
            sync(); r["compress_s"] = time.perf_counter() - t; r["pq_dim"] = pq_dim; r["pq_bits"] = 8
            r["after_compress_gib"] = (used() - base) / GIB
        out(**r); return
    # cagra_resident
    X = Xc.astype(np.float16) if a.fmt == "fp16" else Xc
    Q = Qc.astype(np.float16) if a.fmt == "fp16" else Qc
    Qd = device_ndarray(np.ascontiguousarray(Q)); sync(); qb = used() - base
    Gd = device_ndarray(full_rows(np.load(Path(a.data) / a.graph))); Xd = device_ndarray(np.ascontiguousarray(X))
    idx = cagra.from_graph(Gd, Xd, metric=metric); sync()
    r.update(graph=a.graph, fmt=a.fmt, graph_gib=Gd.shape[0] * Gd.shape[1] * 4 / GIB, vectors_gib=X.nbytes / GIB,
             queries_gib=qb / GIB, resident_gib=(used() - base - qb) / GIB)
    sp = cagra.SearchParams(itopk_size=a.itopk, search_width=a.width, algo=a.algo)
    for _ in range(3):
        cagra.search(sp, idx, Qd, 10)
    sync(); r.update(setting=dict(algo=a.algo, itopk=a.itopk, width=a.width),
                     after_search_gib=(used() - base - qb) / GIB)
    out(**r)


def torch_used():
    import torch
    torch.cuda.synchronize(); torch.cuda.empty_cache(); f, t = torch.cuda.mem_get_info(); return t - f


def rabitq_child(a):
    import torch
    sys.path.insert(0, str(BASE))
    from _cuvs_cpp import rabitq_ext as ext
    m = ext(); torch.zeros(1, device="cuda"); base = torch_used()
    man, ip, Xc, Qc = load(a.data)
    r = dict(mode="rabitq", corpus=man["corpus"], bits=a.bits, lists=4096, probes=a.probes, baseline_gib=base / GIB)
    Q = torch.from_numpy(Qc).cuda().contiguous(); qb = torch_used() - base
    X = torch.from_numpy(Xc).cuda().contiguous()
    t = time.perf_counter(); idx = m.build(X, 4096, a.bits, 20, ip); torch.cuda.synchronize()
    r["build_s"] = time.perf_counter() - t
    r["with_corpus_gib"] = (torch_used() - base - qb) / GIB
    del X; r["resident_gib"] = (torch_used() - base - qb) / GIB
    for _ in range(3):
        m.search(idx, Q, 10, a.probes, 0)
    r["after_search_gib"] = (torch_used() - base - qb) / GIB
    r["torch_max_allocated_gib"] = torch.cuda.max_memory_allocated() / GIB
    r["analytic_code_gib"] = Xc.shape[0] * (Xc.shape[1] * a.bits / 8) / GIB
    out(**r)


def jasper_child(mode, a):
    import torch
    import jasper                                     # Jasper's Python package
    torch.zeros(1, device="cuda"); base = torch_used()
    man, ip, Xc, Qc = load(a.data); n, d = Xc.shape
    Qh = torch.from_numpy(Qc).cuda().half().contiguous(); qb = torch_used() - base
    r = dict(mode=mode, corpus=man["corpus"], n=int(n), d=int(d), baseline_gib=base / GIB)
    if mode == "jasper_build":
        Xh = torch.from_numpy(Xc).cuda().half().contiguous()
        t = time.perf_counter()
        g = jasper.Graph.build(Xh, n_neighbors=64, distance="l2", alpha=1.2, workspace_budget="20GB")
        torch.cuda.synchronize(); r["build_s"] = time.perf_counter() - t
        r["after_build_gib"] = (torch_used() - base - qb) / GIB
        del Xh; r["after_build_drop_input_gib"] = (torch_used() - base - qb) / GIB
        t = time.perf_counter(); g.build_rabitq(bits=4); torch.cuda.synchronize()
        r["rabitq4_build_s"] = time.perf_counter() - t
        r["after_rabitq4_gib"] = (torch_used() - base - qb) / GIB
        r.update(R=64, alpha=1.2, distance="l2", workspace_budget="20GB")
        out(**r); return
    # gpipnn_jasper_resident: the GPiPNN graph in Jasper's layout, loaded and searched
    spec = importlib.util.spec_from_file_location("bench_jasper", BASE / "jasper.py")
    bj = importlib.util.module_from_spec(spec); sys.path.insert(0, str(BASE)); spec.loader.exec_module(bj)
    G = np.load(Path(a.data) / a.graph); R = G.shape[1]
    tmp = Path(a.scratch); tmp.mkdir(parents=True, exist_ok=True)
    p = tmp / f"{man['corpus']}_{Path(a.graph).stem}.jasper"
    try:
        bj.write_jasper(p, Xc, G, ip)
        g = jasper.Graph.load(str(p), d, n_neighbors=R, distance="ip" if ip else "l2")
        r.update(graph=a.graph, R=int(R), file_gib=p.stat().st_size / GIB,
                 resident_gib=(torch_used() - base - qb) / GIB)
        for _ in range(3):
            g.search(Qh, k=10, beam_width=64)
        r["after_search_gib"] = (torch_used() - base - qb) / GIB
        r["setting"] = dict(beam_width=64)
    finally:
        if p.exists():
            p.unlink()
    out(**r)


def swann_child(a):
    """SWANN's search-time memory, loaded as the size study searches it (corpus in host
    memory; 4-bit codes packed in pieces with one rotation and clip point; fp16 rerank
    copy, graph, degree array and P = 4096 seed pool on the GPU), then full-query-set
    searches at a few settings for the work space."""
    import torch
    from swann import engine as E, seeds as S
    E.set_scoring("mma")
    man = json.loads((a.data / "manifest.json").read_text())
    assert man["metric"].startswith("ip"), "the size study is inner-product only"
    metric = E.METRIC_IP
    Xc = np.load(a.data / "X.npy", mmap_mode="r")[:man["n"]]; Qc = np.load(a.data / "Q_test.npy")
    n, d = Xc.shape; nq = len(Qc)
    nb = lambda t: t.numel() * t.element_size()
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); a0 = torch.cuda.memory_allocated()
    Q = torch.from_numpy(Qc).cuda().contiguous()
    G = torch.from_numpy(np.ascontiguousarray(np.load(a.data / a.graph))).cuda()
    deg = E.graph_degrees(G)
    pool = np.sort(np.random.default_rng(0).choice(n, size=a.P, replace=False))
    pt = torch.from_numpy(pool.astype(np.int64)).cuda()
    Vp = torch.from_numpy(np.ascontiguousarray(Xc[pool])).cuda().contiguous()
    torch.cuda.empty_cache()
    t = time.perf_counter()
    PIECE = 250_000
    g = torch.Generator(device="cpu").manual_seed(0)
    rot = torch.linalg.qr(torch.randn(d, d, generator=g).cuda())[0]
    first = torch.from_numpy(np.ascontiguousarray(Xc[:min(n, 200_000)])).cuda()
    clip = E._best_clip(first, rot); del first
    Xs = torch.empty((n, d // 2), dtype=torch.uint8, device="cuda")
    xs = torch.empty(n, dtype=torch.float32, device="cuda")
    for s in range(0, n, PIECE):
        c = torch.from_numpy(np.ascontiguousarray(Xc[s:s + PIECE])).cuda()
        p, sc, _ = E.pack_narrow(c, 4, rot=rot, clip=clip)
        Xs[s:s + len(c)], xs[s:s + len(c)] = p, sc
        del c, p, sc
    torch.cuda.empty_cache()
    Xr = torch.empty((n, d), dtype=torch.float16, device="cuda")
    for s in range(0, n, PIECE):
        Xr[s:s + PIECE] = torch.from_numpy(np.asarray(Xc[s:s + PIECE], dtype=np.float16)).cuda()
    torch.cuda.synchronize(); load_s = time.perf_counter() - t
    torch.cuda.empty_cache()
    load_peak = torch.cuda.max_memory_allocated() - a0
    resident = torch.cuda.memory_allocated() - a0
    deg_b = 0 if deg is None else sum(nb(x) for x in deg if torch.is_tensor(x))
    comp = dict(graph=nb(G) + deg_b, codes=nb(Xs) + nb(xs), rotation=nb(rot), rerank_fp16=nb(Xr),
                catalogue=nb(Vp) + nb(pt), queries=nb(Q))
    rec = dict(corpus=man["corpus"], n=n, d=d, nq=nq, graph=a.graph, gpu=torch.cuda.get_device_name(),
               components_gib={k: v / GIB for k, v in comp.items()},
               index_gib=(comp["graph"] + comp["codes"] + comp["rotation"] + comp["rerank_fp16"]) / GIB,
               load_s=load_s, load_peak_gib=load_peak / GIB, resident_gib=resident / GIB,
               resident_without_queries_gib=(resident - comp["queries"]) / GIB, settings=[])
    for spec in a.settings:
        L, V, eps, depth = spec.split(":"); L, V, eps, depth = int(L), int(V), float(eps), int(depth)
        H = 1 if V > 1 else E.visited_size(64, G.shape[1])
        cq = max(1, min(nq, int(8e9 // (V * H * 4))))
        torch.cuda.reset_peak_memory_stats()
        try:
            for s in range(0, nq, cq):
                Qs = Q[s:s + cq]
                seeds = pt[S.select_nearest(Qs, Vp, V, metric=metric)].to(torch.int32)
                ids, _, st = E.search(Xs, G, E.rotate_queries(Qs, rot), seeds, k=10, L=L, B=64, metric=metric,
                                      stop_eps=eps, shared_cache=True, shared_bound=True, exclusive=True,
                                      elide_visited=True, deg=deg, xscale=xs, xbits=4)
                ids = E.rerank(st, Xr, Qs, k=10, depth=depth, metric=metric)
                del st, ids, seeds
            torch.cuda.synchronize()
            pk = torch.cuda.max_memory_allocated() - a0
            rec["settings"].append(dict(L=L, V=V, eps=eps, depth=depth, chunk=cq, search_peak_gib=pk / GIB,
                                        workspace_gib=(pk - resident) / GIB))
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache(); rec["settings"].append(dict(L=L, V=V, eps=eps, depth=depth, oom=True))
        print(rec["settings"][-1], flush=True)
    ok = [s["search_peak_gib"] for s in rec["settings"] if "search_peak_gib" in s]
    rec["search_peak_gib"] = max(ok) if ok else None
    f, tot = torch.cuda.mem_get_info()
    rec["device_used_gib"] = (tot - f) / GIB; rec["device_total_gib"] = tot / GIB
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(rec, indent=1))
    out(**rec)


# ================================================================= orchestration
def smi_used():
    o = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True).stdout.split()
    return int(o[0]) * 2**20


def gpu_busy():
    o = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                       capture_output=True, text=True).stdout.strip()
    return bool(o)


def polled(cmd, env_extra, log):
    """Run cmd with nvidia-smi polling: (peak minus idle bytes, idle bytes, MEMJSON dict, rc, seconds)."""
    while gpu_busy():
        time.sleep(10)
    idle = smi_used()
    fd, pf = tempfile.mkstemp(prefix="smi_", suffix=".csv"); os.close(fd)
    poll = subprocess.Popen(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits",
                             "-lms", "20", "-f", pf])
    env = dict(os.environ); env.update(env_extra)
    t = time.perf_counter()
    p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    s = time.perf_counter() - t
    time.sleep(0.2); poll.terminate(); poll.wait()
    vals = [int(x) for x in open(pf).read().split() if x.strip().isdigit()]
    os.unlink(pf)
    with open(log, "a") as f:
        f.write(f"\n### {' '.join(cmd)}\nrc={p.returncode} {s:.1f}s\n{p.stdout[-4000:]}\n{p.stderr[-4000:]}\n")
    js = None
    for line in p.stdout.splitlines():
        if line.startswith("MEMJSON "):
            js = json.loads(line[8:])
    peak = (max(vals) * 2**20 - idle) if vals else None
    return peak, idle, js, p.returncode, s


def cmd_run(a):
    D = str(a.data)
    c = json.loads((a.data / "manifest.json").read_text()).get("corpus", a.data.name)
    scratch = Path(a.scratch or tempfile.mkdtemp(prefix=f"swann_mem_{c}_")); scratch.mkdir(parents=True, exist_ok=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    log = str(a.out.with_suffix(".log"))
    res = json.loads(a.out.read_text()) if a.out.exists() else {}
    res.setdefault("corpus", c); res.setdefault("jobs", {})
    py, cv = sys.executable, a.cuvs_python or sys.executable
    me = str(HERE / "memory.py")
    jenv = {"PYTHONPATH": a.jasper_pythonpath} if a.jasper_pythonpath else {}

    def job(name, cmd, env=None, post=None):
        if a.only and name not in a.only:
            return
        peak, idle, js, rc, s = polled(cmd, env or {}, log)
        r = dict(cmd=" ".join(cmd), rc=rc, seconds=s, idle_gib=idle / GIB,
                 poll_peak_gib=(peak / GIB if peak is not None else None), child=js)
        if post:
            post(r)
        res["jobs"][name] = r
        a.out.write_text(json.dumps(res, indent=1))
        print(name, "rc", rc, f"{s:.0f}s", "peak", r["poll_peak_gib"], flush=True)

    # ---------------- builds
    def swann_post(r):
        f = scratch / "build.json"
        if f.exists():
            r["build_json"] = json.loads(f.read_text()); f.unlink()
        g = scratch / "G_memtest.npy"
        if g.exists():
            g.unlink()
    job("swann_build", [py, str(HERE / "build_graph.py"), "--data", D, "--graph", str(scratch / "G_memtest.npy"),
                        "--out", str(scratch / "build.json")], post=swann_post)
    job("cagra_build", [cv, me, "child", "cagra_build", "--data", D])
    job("vpq_build", [cv, me, "child", "vpq_build", "--data", D])
    job("rabitq7", [py, me, "child", "rabitq", "--data", D, "--bits", "7", "--probes", "1024"])
    job("jasper_build", [py, me, "child", "jasper_build", "--data", D], jenv)

    def gp_post(tag):
        def f(r):
            for suf in (".npy", "_acc.npy", ".json"):
                p = Path(str(scratch / f"G_gpipnn_{tag}_memtest") + suf)
                if p.exists():
                    if suf == ".json":
                        r["gpipnn_json"] = json.loads(p.read_text())
                    p.unlink()
        return f
    gb = str(BASE / "gpipnn_build.py")
    job("gpipnn_paper_build", [py, gb, "--data", D, "--C", "512", "--alpha", str(a.gpipnn_alpha), "--R",
                               str(a.gpipnn_R), "--rounds", "1", "--out", str(scratch / "G_gpipnn_paper_memtest")],
        post=gp_post("paper"))
    job("gpipnn_1.2_r4_build", [py, gb, "--data", D, "--C", "512", "--L0", "1024", "--alpha", "1.2", "--R", "64",
                                "--pc", "64", "--rounds", "4", "--out", str(scratch / "G_gpipnn_1.2_r4_memtest")],
        post=gp_post("1.2_r4"))
    # ---------------- search-time residency
    job("swann_resident", [py, me, "child", "swann_resident", "--data", D, "--graph", a.graph])
    if a.cagra_pins and a.cagra_pins.exists():
        pins = json.loads(a.cagra_pins.read_text())
        for name, key, graph in (("cagra16_resident", a.cagra_key, "G_cagra64.npy"),
                                 ("gpipnn_cagra16_resident", a.gpipnn_key, "G_gpipnn_1.2_r4.npy")):
            if key in pins:
                p = pins[key]
                job(name, [cv, me, "child", "cagra_resident", "--data", D, "--graph", graph, "--fmt", "fp16",
                           "--algo", p["algo"], "--itopk", str(p["itopk"]), "--width", str(p["width"])])
    job("gpipnn_jasper_resident", [py, me, "child", "gpipnn_jasper_resident", "--data", D,
                                   "--graph", "G_gpipnn_paper.npy", "--scratch", str(scratch)], jenv)

    # ---------------- summary
    J = res["jobs"]
    ch = lambda k, f: (J.get(k, {}).get("child") or {}).get(f)
    pk = lambda k: J.get(k, {}).get("poll_peak_gib")
    vcfg = {}
    if a.vpq_json and a.vpq_json.exists():
        vcfg = {x["config"]: x for x in json.loads(a.vpq_json.read_text()).get("configs", [])}
    jm = json.loads(a.jasper_json.read_text()) if a.jasper_json and a.jasper_json.exists() else {}
    res["summary"] = {
        "SWANN": dict(resident_gib=ch("swann_resident", "resident_without_queries_gib"),
                      resident_components_gib=ch("swann_resident", "components_gib"),
                      build_peak_gib=pk("swann_build")),
        "CAGRA fp16": dict(resident_gib=ch("cagra16_resident", "resident_gib"), build_peak_gib=pk("cagra_build"),
                           setting=ch("cagra16_resident", "setting")),
        "CAGRA-VPQ": dict(resident_gib=vcfg.get(a.vpq_config, {}).get("resident_index_gib"),
                          build_peak_gib=pk("vpq_build"), config=a.vpq_config),
        "IVF-RaBitQ": dict(resident_gib=ch("rabitq7", "resident_gib"), build_peak_gib=pk("rabitq7"),
                           bits=7, lists=4096),
        "Jasper": dict(resident_gib=jm.get("graph_fp16_gib"), resident_gib_with_rabitq4=jm.get("fp16_plus_rabitq_gib"),
                       build_peak_gib=pk("jasper_build")),
        "GPiPNN": dict(resident_gib_jasper_layout=ch("gpipnn_jasper_resident", "resident_gib"),
                       resident_gib_cagra_kernel_fp16=ch("gpipnn_cagra16_resident", "resident_gib"),
                       build_peak_gib_paper_settings=pk("gpipnn_paper_build"),
                       **{"build_peak_gib_1.2_r4": pk("gpipnn_1.2_r4_build")}),
    }
    a.out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res["summary"], indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="measure every system on one corpus (Table build)")
    r.add_argument("--data", type=Path, required=True)
    r.add_argument("--graph", default="G_swann.npy", help="our graph, for the SWANN resident measurement")
    r.add_argument("--cuvs-python", default=None, help="python with cuvs/pylibraft/cupy (default: this one)")
    r.add_argument("--jasper-pythonpath", default=None, help="PYTHONPATH that makes `import jasper` work")
    r.add_argument("--cagra-pins", type=Path, default=None, help="pin file with the CAGRA/GPiPNN search settings")
    r.add_argument("--cagra-key", default="CAGRA fp16|0.99")
    r.add_argument("--gpipnn-key", default="GPiPNN fp16|0.99")
    r.add_argument("--gpipnn-alpha", type=float, default=0.9, help="GPiPNN paper setting (0.9 on MS MARCO-OpenAI)")
    r.add_argument("--gpipnn-R", type=int, default=32)
    r.add_argument("--vpq-json", type=Path, default=None, help="cagra_vpq_rerank.py output (resident sizes)")
    r.add_argument("--vpq-config", default=None, help="VPQ config tag (default pq<d/4>b8)")
    r.add_argument("--jasper-json", type=Path, default=None, help="jasper.py mem output (resident sizes)")
    r.add_argument("--scratch", default=None, help="scratch directory for throw-away graphs")
    r.add_argument("--only", nargs="+", default=None, help="job names to run")
    r.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("child", help="one measurement (run by `run`, or alone)")
    c.add_argument("mode", choices=["swann_resident", "cagra_build", "vpq_build", "cagra_resident", "rabitq",
                                    "jasper_build", "gpipnn_jasper_resident"])
    c.add_argument("--data", type=Path, required=True)
    c.add_argument("--graph", default="G_swann.npy")
    c.add_argument("--P", type=int, default=4096)
    c.add_argument("--settings", nargs="+", default=["16:8:0.05:64", "32:1:0.0:128", "10:32:0.1:32"],
                   help="swann_resident: L:V:eps:depth searches for the work space")
    c.add_argument("--fmt", choices=["fp16", "fp32"], default="fp16")
    c.add_argument("--algo", default="single_cta")
    c.add_argument("--itopk", type=int, default=64)
    c.add_argument("--width", type=int, default=1)
    c.add_argument("--pq-dim", type=int, default=0, help="vpq_build: 0 = d/4")
    c.add_argument("--bits", type=int, default=7)
    c.add_argument("--probes", type=int, default=1024)
    c.add_argument("--scratch", default=tempfile.gettempdir())
    c.add_argument("--out", type=Path, default=None, help="swann_resident: also write the record here")
    a = ap.parse_args()
    if a.cmd == "run":
        if a.vpq_config is None:
            d = json.loads((a.data / "manifest.json").read_text())["d"]
            a.vpq_config = f"pq{d // 4}b8"
        cmd_run(a)
    elif a.mode == "swann_resident":
        swann_child(a)
    elif a.mode in ("cagra_build", "vpq_build", "cagra_resident"):
        cuvs_child(a.mode, a)
    elif a.mode == "rabitq":
        rabitq_child(a)
    else:
        jasper_child(a.mode, a)


if __name__ == "__main__":
    main()
