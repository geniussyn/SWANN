"""Pick each system's fastest whole-query-set setting at given recall targets ("pins").

Reads one or more sweep JSONs (swann_sweep.py, or any baseline script whose rows carry
"recall_tie" or "recall" and "qps_total" or "qps"), keeps the rows with tie-aware recall >= target and
L >= --min-L (the paper reports only settings with L >= k), and writes, per target, the row
with the highest throughput as {"<name>|<target>": row + {"target": target} + --set fields}.
The batch-size runs (swann_batch.py, baselines/cagra.py batch, baselines/rabitq.py batch, for
Figure "batch") read these pins; --append adds to an existing pin file.

usage: python bench/pick_settings.py --sweep results/sweep_msmarco-oai3072_L*.json \
           --targets 0.95 0.99 --name SWANN --out results/pins_swann_msmarco-oai3072.json
       python bench/pick_settings.py --sweep results/cagra16_<c>_G_cagra64.json --name "CAGRA fp16" \
           --set graph=G_cagra64.npy fp16=true --out results/pins_cagra_<c>.json
"""
import argparse
import glob
import json
from pathlib import Path


def load_rows(patterns, where):
    rows = []
    for pat in patterns:
        files = sorted(glob.glob(pat)) or [pat]
        for f in files:
            j = json.loads(Path(f).read_text())
            for r in (j["rows"] if isinstance(j, dict) else j):
                if all(str(r.get(k)) == v for k, v in where):
                    rows.append(r)
    return rows


def best(rows, T, min_L):
    ok = [r for r in rows if r.get("recall_tie", r.get("recall", 0)) >= T and r.get("L", min_L) >= min_L]
    return max(ok, key=lambda r: r.get("qps_total", r.get("qps", 0))) if ok else None


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sweep", nargs="+", required=True, help="sweep JSON files or glob patterns")
    ap.add_argument("--targets", type=float, nargs="+", default=[0.95, 0.99])
    ap.add_argument("--name", default="SWANN", help="pin name (prefix of the keys)")
    ap.add_argument("--where", nargs="*", default=[], metavar="KEY=VALUE",
                    help="keep only rows with these field values (e.g. algo=IVF-FLAT)")
    ap.add_argument("--min-L", type=int, default=10, help="ignore rows with a queue width below this")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="extra fields stored in every pin (JSON values, e.g. graph=G_cagra64.npy fp16=true)")
    ap.add_argument("--append", action="store_true", help="add to the pins already in --out")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    where = [tuple(w.split("=", 1)) for w in a.where]
    rows = load_rows(a.sweep, where)
    extra = {}
    for kv in a.set:
        key, v = kv.split("=", 1)
        try:
            extra[key] = json.loads(v)
        except json.JSONDecodeError:
            extra[key] = v
    pins = json.loads(a.out.read_text()) if a.append and a.out.exists() else {}
    for T in a.targets:
        b = best(rows, T, a.min_L)
        if b is None:
            print(f"{a.name}: no setting reaches {T}")
            continue
        pins[f"{a.name}|{T}"] = dict(b, target=T, **extra)
        rec = b.get("recall_tie", b.get("recall"))
        print(f"{a.name}|{T}: {b.get('qps_total', b.get('qps')):,.0f} QPS at recall {rec:.4f}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(pins, indent=1))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
