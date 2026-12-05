"""Table "attr": throughput at recall 0.95 and 0.99 as SWANN's components are added to CAGRA.

Summarises sweep JSONs (no GPU). Per row and target: the best whole-query-set throughput over
every measured setting with tie-aware recall@10 >= target and L >= 10, the setting, and the
factor over the previous row.
  1 CAGRA fp16 on its own graph                      --cagra (baseline sweep JSON)
  2 random-seed walk: V = 1, random seed, CAGRA graph, fp16      <results>/attr_<c>_r2*.json, V = 1, B = 4096
  3 + seeds from the GEMM (nearest pool entry), V = 1           <results>/attr_<c>_r3*.json, V = 1, B = 4096
  4 + branches, claims, bound (V > 1)                           <results>/attr_<c>_r34*.json, V > 1, + row 3
  5 + our graph (fp16)                                          <results>/attr_<c>_r5*.json
  6 + 4-bit codes, float unpack (+ fp16 rerank)                 <results>/attr_<c>_r6*.json
  7 + SynQ with dp4a                                            <results>/attr_<c>_r7*.json
  8 + SynQ with MMAs (SWANN)                                    <results>/sweep_<c>_L*.json
  9 CAGRA fp16 on our graph                          --cagra-ours (baseline sweep JSON)
Every row's files can be overridden with --r2 .. --r8 (glob patterns), e.g. to summarise the
released raw measurements (see the README, "Table 2").
CAGRA rows are timed through cuVS's C++ API (bench/baselines/cagra_cpp.py sweep). Claims are at
evaluation (the whole-set mode).
The V = 1 rows 2 and 3 have no expansion budget (B = 4096: the queue is run out unless eps stops
it); rows 4-8 use B = 64 for V > 1. The swann_sweep.py runs that write these files
(S = python bench/swann_sweep.py --data $DATA/<c>, LF = "10 12 16 24 32 48 64",
LU = "10 12 16 24 32 48 64 96 128 192 256 384 512"):
  r2   $S --graph G_cagra64.npy --format fp16 --seeds random --V 1 --B 4096 --L $LU --out results/attr_<c>_r2.json
  r3   $S --graph G_cagra64.npy --format fp16 --V 1 --B 4096 --L $LU --out results/attr_<c>_r3.json
  r34  $S --graph G_cagra64.npy --format fp16 --V 2 3 4 6 8 12 16 32 64 128 --L $LF --out results/attr_<c>_r34.json
  r5   $S --graph G_swann.npy --format fp16 --L $LF --out results/attr_<c>_r5.json
       $S --graph G_swann.npy --format fp16 --V 1 --B 4096 --L 64 96 128 192 256 384 512 --out results/attr_<c>_r5_B4096.json
  r6   $S --graph G_swann.npy --format 4bit --scoring float --L $LF --out results/attr_<c>_r6.json
  r7   $S --graph G_swann.npy --format 4bit --scoring dp4a --L $LF --out results/attr_<c>_r7.json
  r8   the frontier runs of Figure 5 (results/sweep_<c>_L*.json)

usage: python bench/attribution.py --results results --corpus msmarco-oai3072 \
           --cagra results/cuvs16_msmarco-oai3072_G_cagra64_cpp.json \
           --cagra-ours results/cuvs16_msmarco-oai3072_G_swann_cpp.json --out results/attr_msmarco-oai3072.json
"""
import argparse
import glob
import json
from pathlib import Path

TS = [0.95, 0.99]
KEYS = ("prec", "scoring", "seeds", "V", "L", "B", "eps", "depth", "algo", "itopk", "width",
        "search_width", "team")


def rows(patterns, filt=None):
    out, files = [], []
    for pat in patterns:
        for f in sorted(glob.glob(str(pat))):
            j = json.loads(Path(f).read_text())
            files.append(f)
            for r in (j["rows"] if isinstance(j, dict) else j):
                if filt is None or filt(r):
                    out.append(dict(r, _file=f))
    return out, files


def best(R, T):
    ok = [r for r in R if r.get("recall_tie", 0) >= T and r.get("L", 10) >= 10]
    if not ok:
        return None
    b = max(ok, key=lambda r: r.get("qps_total", r.get("qps", 0)))
    return dict(qps=b.get("qps_total", b.get("qps")), recall_tie=b["recall_tie"],
                setting={k: b[k] for k in KEYS if k in b}, file=b["_file"])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=Path, required=True, help="directory of the sweep JSONs")
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--cagra", nargs="+", required=True, help="CAGRA fp16 sweep JSON(s), own graph")
    ap.add_argument("--cagra-ours", nargs="+", default=None, help="CAGRA fp16 sweep JSON(s), our graph")
    for r in ("r2", "r3", "r34", "r5", "r6", "r7", "r8"):
        ap.add_argument(f"--{r}", nargs="+", default=None, help=f"glob patterns of row {r} (default: see above)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    R, c = a.results, a.corpus
    pat = lambda r, default: a.__dict__[r] or [R / default]
    v1u = lambda r: r["V"] == 1 and r["B"] >= 4096          # the single walk: no budget
    spec = [
        ("CAGRA (fp16)", a.cagra, None),
        ("Random-seed walk", pat("r2", f"attr_{c}_r2*.json"), v1u),
        ("+ seeds from GEMM", pat("r3", f"attr_{c}_r3.json"), v1u),
        ("+ branches, claims, bound", pat("r34", f"attr_{c}_r34*.json"), lambda r: r["V"] > 1),
        ("+ our graph", pat("r5", f"attr_{c}_r5*.json"), None),
        ("+ 4-bit codes, float unpack", pat("r6", f"attr_{c}_r6*.json"), None),
        ("+ SynQ with dp4a", pat("r7", f"attr_{c}_r7*.json"), None),
        ("+ SynQ with MMAs (SWANN)", pat("r8", f"sweep_{c}_L*.json"), None),
    ]
    out = dict(corpus=c, targets=TS, rows=[])
    prev = {T: None for T in TS}
    for i, (name, pats, filt) in enumerate(spec):
        rs, files = rows(pats, filt)
        if i == 3:                                    # row 4 adds branches to row 3: V = 1 stays a choice
            r3, f3 = rows(spec[2][1], spec[2][2])
            rs, files = rs + r3, files + f3
        e = dict(row=name, files=files, n_settings=len(rs))
        for T in TS:
            b = best(rs, T)
            if b and prev[T]:
                b["x_prev"] = b["qps"] / prev[T]
            e[str(T)] = b
            prev[T] = b["qps"] if b else prev[T]
        out["rows"].append(e)
    if a.cagra_ours:                                  # row 9: not part of the cumulative chain
        rs, files = rows(a.cagra_ours)
        out["rows"].append(dict(row="CAGRA (fp16), our graph", files=files, n_settings=len(rs),
                                **{str(T): best(rs, T) for T in TS}))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    print(f"== {c}  (thousand QPS at recall {TS[0]} / {TS[1]})")
    for e in out["rows"]:
        cells = []
        for T in TS:
            b = e.get(str(T))
            cells.append("-" if not b else f"{b['qps'] / 1e3:9.1f}" + (f" ({b['x_prev']:.2f}x)" if b.get("x_prev") else ""))
        print(f"{e['row']:30s} | " + " | ".join(cells))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
