"""Throughput at recall targets, Pareto frontiers and speedups from result JSONs.

Every measurement script writes {"rows": [...]}, one row per setting, each with a
recall (recall_tie or recall) and a throughput (qps_total or qps; latency_ms is
shown when present). Rows are grouped into series by the first of system / algo /
arm / prec / format / scoring that a row carries (plus batch, when the file holds
several batch sizes); --by overrides the grouping.

  python bench/summarize.py results/swann_msmarco-oai3072.json
  python bench/summarize.py results/swann_msmarco-oai3072.json --vs results/cagra_msmarco-oai3072.json \\
         results/gpipnn_msmarco-oai3072.json --targets 0.95 0.99 0.995
  python bench/summarize.py results/swann_msmarco-oai3072_L*.json --merge --frontier

Throughput at a target is the best qps of any setting whose recall reaches it
(the Pareto frontier evaluated at the target). With --vs, each series of the
first files is compared with the fastest series of the --vs files.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

RECALL = ("recall_tie", "recall", "recall_at_k")
QPS = ("qps_total", "qps", "throughput")
SERIES = ("system", "algo", "arm", "prec", "format", "scoring")


def first(row, keys):
    for k in keys:
        if k in row and row[k] is not None:
            return k, row[k]
    return None, None


def load(path, by=None):
    """{series name: [(recall, qps, latency_ms or None, row), ...]} of one file."""
    d = json.loads(Path(path).read_text())
    rows = d["rows"] if isinstance(d, dict) and "rows" in d else d
    if isinstance(rows, dict):                     # {name: [rows]} layouts
        rows = [dict(r, system=r.get("system", name)) for name, rs in rows.items() for r in rs]
    batches = {r.get("batch") for r in rows if isinstance(r, dict)}
    out = defaultdict(list)
    for r in rows:
        if not isinstance(r, dict):
            continue
        _, rec = first(r, RECALL)
        _, qps = first(r, QPS)
        lat = r.get("latency_ms", r.get("p50_ms"))
        if rec is None or (qps is None and lat is None):
            continue
        if qps is None:
            qps = 1e3 * r.get("batch", 1) / lat
        if by:
            name = "/".join(f"{k}={r.get(k)}" for k in by)
        else:
            _, name = first(r, SERIES)
            name = str(name) if name is not None else Path(path).stem
            if len(batches) > 1:
                name += f" batch={r.get('batch')}"
        out[name].append((float(rec), float(qps), lat, r))
    return out


def frontier(pts):
    """Pareto frontier: settings no other setting beats in both recall and qps."""
    best, front = -1.0, []
    for p in sorted(pts, key=lambda p: (-p[0], -p[1])):
        if p[1] > best:
            front.append(p)
            best = p[1]
    return front[::-1]


def at(pts, target):
    ok = [p for p in pts if p[0] >= target]
    return max(ok, key=lambda p: p[1]) if ok else None


def fmt_q(q):
    return f"{q:,.0f}" if q >= 100 else f"{q:.3g}"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--vs", nargs="*", type=Path, default=[], help="baseline result files")
    ap.add_argument("--targets", nargs="+", type=float, default=[0.95, 0.99, 0.995])
    ap.add_argument("--by", nargs="+", help="row keys that name a series")
    ap.add_argument("--frontier", action="store_true", help="print each Pareto frontier")
    ap.add_argument("--merge", action="store_true",
                    help="treat the positional files as one result (e.g. one sweep split by L)")
    a = ap.parse_args()

    base = {}
    for f in a.vs:
        for name, pts in load(f, a.by).items():
            base[f"{f.stem}:{name}"] = pts

    if a.merge:
        merged = defaultdict(list)
        for f in a.files:
            for name, pts in load(f, a.by).items():
                merged[name] += pts
        groups = [(Path(f"{len(a.files)} files: {a.files[0].name} ..."), merged)]
    else:
        groups = [(f, load(f, a.by)) for f in a.files]
    head = "".join(f"{'@' + str(t):>18s}" for t in a.targets)
    for f, series in groups:
        print(f"\n== {f}")
        print(f"{'series':40s}{'max recall':>11s}{head}")
        for name, pts in sorted(series.items()):
            cells = []
            for t in a.targets:
                p = at(pts, t)
                cells.append(f"{'-':>18s}" if p is None else
                             f"{fmt_q(p[1]):>18s}" if p[2] is None else
                             f"{fmt_q(p[1]) + ' ' + format(p[2], '.2f') + 'ms':>18s}")
            print(f"{name[:40]:40s}{max(p[0] for p in pts):11.4f}{''.join(cells)}")
            if base:
                cells = []
                for t in a.targets:
                    p = at(pts, t)
                    ref = [(at(bp, t), bn) for bn, bp in base.items()]
                    ref = [(r, bn) for r, bn in ref if r is not None]
                    if p is None or not ref:
                        cells.append(f"{'-':>18s}")
                        continue
                    r, bn = max(ref, key=lambda x: x[0][1])
                    cells.append(f"{p[1] / r[1]:>17.2f}x")
                print(f"{'  speedup over fastest --vs':40s}{'':11s}{''.join(cells)}")
            if a.frontier:
                for p in frontier(pts):
                    keys = {k: v for k, v in p[3].items() if k in ("V", "L", "eps", "depth", "B", "itopk",
                                                                  "width", "probes", "bits", "batch", "refine")}
                    print(f"    recall {p[0]:.4f}  qps {fmt_q(p[1]):>12s}  {keys}")
    if base:
        print("\n--vs series at the targets (fastest marked *):")
        for t in a.targets:
            ref = sorted(((at(bp, t), bn) for bn, bp in base.items()), key=lambda x: -(x[0][1] if x[0] else 0))
            line = ", ".join(f"{bn} {fmt_q(r[1])}" + ("*" if i == 0 else "") for i, (r, bn) in enumerate(ref) if r)
            print(f"  @{t}: {line or '-'}")


if __name__ == "__main__":
    main()
