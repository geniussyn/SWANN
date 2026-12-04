"""Time of the 4-bit codes: rotation, fitted clip, per-vector scale and nibble packing
(swann.engine.pack_narrow), plus the fp16 rerank copy the 4-bit index keeps beside them.

Paper: Table 3, row "+ 4-bit codes". Same call and settings as swann_sweep.py's 4-bit format
(an L2 corpus is lifted to inner product first, timed separately as lift_s). Each part is timed
between torch.cuda.synchronize() calls; one warm-up on a slice, then best and median of
--repeats. The host-to-device upload of the fp32 corpus is reported separately (upload_s).

usage: python bench/pack_time.py --data $DATA/msmarco-oai3072 --out results/pack_time_msmarco-oai3072.json
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

from common import Dataset, write_json
from swann import engine as E

LS = 0.5


def timed(fn):
    torch.cuda.synchronize(); t = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return time.perf_counter() - t, out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    ds = Dataset(a.data)
    n = int(ds.man.get("n", ds.n)); d = ds.d
    Xc = np.ascontiguousarray(ds.Xc[:n], dtype=np.float32)
    upload_s, X = timed(lambda: torch.from_numpy(Xc).cuda().contiguous())

    def lift():
        if ds.ip:
            return X
        dl = (d + 1 + 127) // 128 * 128
        mu = X.mean(0); Xm = X - mu; n2 = (Xm * Xm).sum(1)
        Xl = torch.zeros((n, dl), device="cuda")
        s = min(LS, float(1.0 / torch.sqrt(2 * n2.std())))
        Xl[:, :d] = Xm; Xl[:, d] = s * (n2 - n2.mean())
        return Xl.contiguous()

    rec = dict(corpus=ds.name, n=n, d=d, metric=ds.metric, upload_s=upload_s, runs=[])
    E.pack_narrow(lift()[:20000].contiguous(), 4); torch.cuda.synchronize(); torch.cuda.empty_cache()
    for r in range(a.repeats + 1):
        lift_s, Xl = timed(lift)
        pack_s, (Xs, xs, rot) = timed(lambda: E.pack_narrow(Xl, 4))
        half_s, Xr = timed(lambda: X.half().contiguous())
        if r:
            rec["runs"].append(dict(lift_s=lift_s, pack_s=pack_s, fp16_copy_s=half_s))
        rec.update(code_gib=(Xs.numel() * Xs.element_size() + xs.numel() * 4) / 2**30,
                   rot_gib=rot.numel() * rot.element_size() / 2**30, fp16_copy_gib=Xr.numel() * 2 / 2**30)
        del Xs, xs, rot, Xr
        if Xl is not X:
            del Xl
        torch.cuda.empty_cache()
    for key in ("lift_s", "pack_s", "fp16_copy_s"):
        v = [x[key] for x in rec["runs"]]
        rec[key + "_best"] = min(v); rec[key + "_median"] = float(np.median(v))
    rec["pack_total_s_best"] = min(x["lift_s"] + x["pack_s"] + x["fp16_copy_s"] for x in rec["runs"])
    write_json(a.out, **rec)


if __name__ == "__main__":
    main()
