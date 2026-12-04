"""Shared helpers of the reproduction scripts: datasets, ground truth, recall, output.

A dataset is a directory (see prepare/README in the main README):

    X.npy             (n, d) float32 corpus (L2-normalised for inner-product corpora)
    Q_test.npy        (nq, d) float32 queries
    gt_test_ids.npy   (nq, >= 10) int exact neighbours (fp64)
    manifest.json     {"corpus": name, "n", "d", "metric": "ip_on_l2_normalised" | "sqeuclidean", ...}
    G_<name>.npy      graphs written by build_graph.py / baselines/cagra_build.py / ...

Recall is tie-aware, as in the paper: a returned id counts when its exact (fp64)
score is at least the k-th true score minus a floating-point tolerance, so
duplicate vectors (NYTimes) do not count as misses.
"""
from __future__ import annotations

import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch


# ----------------------------------------------------------------- datasets
class Dataset:
    def __init__(self, root, queries="Q_test.npy", gt="gt_test_ids.npy"):
        self.root = Path(root)
        self.qname = Path(queries).stem
        self.man = json.loads((self.root / "manifest.json").read_text())
        self.name = self.man.get("corpus", self.root.name)
        self.ip = self.man["metric"].startswith("ip")
        self.metric = "ip" if self.ip else "l2"
        self.Xc = np.load(self.root / "X.npy", mmap_mode="r")
        self.Qc = np.ascontiguousarray(np.load(self.root / queries), dtype=np.float32)
        gtp = self.root / gt
        self.gt = np.load(gtp) if gtp.exists() else None
        self.n, self.d = self.Xc.shape
        self.nq = self.Qc.shape[0]

    def X(self, device="cuda", dtype=torch.float32):
        """The corpus on the GPU, copied in slices (never a second host copy)."""
        out = torch.empty((self.n, self.d), dtype=dtype, device=device)
        for s in range(0, self.n, 262144):
            out[s:s + 262144] = torch.from_numpy(np.ascontiguousarray(self.Xc[s:s + 262144])).to(device, dtype)
        return out

    def Q(self, device="cuda"):
        return torch.from_numpy(self.Qc).to(device).contiguous()

    def graph(self, name, device="cuda"):
        p = self.root / (name if name.endswith(".npy") else name + ".npy")
        return torch.from_numpy(np.ascontiguousarray(np.load(p))).to(device).to(torch.int32).contiguous()

    def kth(self, k=10, X=None, Q=None):
        """fp64 k-th best score per query, cached as kth_k<k>_<queries>.npy."""
        p = self.root / f"kth_k{k}_{self.qname}.npy"
        if p.exists():
            v = np.load(p)
            if v.shape[0] == self.nq:
                return v
        X = self.X() if X is None else X
        Q = self.Q() if Q is None else Q
        v = kth_true(Q, X, self.Qc, self.Xc, k, self.ip)
        try:
            np.save(p, v)
        except OSError:
            pass
        return v


# ----------------------------------------------------------------- recall
def exact_scores_fp64(Qc, Xc, ids, ip):
    """fp64 score (larger = better) of every returned id; -inf for -1."""
    q = Qc.astype(np.float64)[:, None, :]
    x = np.asarray(Xc[np.clip(ids, 0, None).ravel()], dtype=np.float64).reshape(ids.shape + (-1,))
    s = (q * x).sum(-1) if ip else -((q - x) ** 2).sum(-1)
    s[ids < 0] = -np.inf
    return s


def kth_true(Qg, Xg, Qc, Xc, k, ip, extra=64):
    """fp64 k-th best score per query: fp32 candidates on the GPU, fp64 rescoring."""
    out = np.empty(Qg.shape[0])
    xn = None if ip else (Xg * Xg).sum(1)[None]
    for s in range(0, Qg.shape[0], 512):
        q = Qg[s:s + 512]
        sc = q @ Xg.T if ip else -(xn - 2 * q @ Xg.T)
        _, i = torch.topk(sc, k + extra, dim=1)
        f = exact_scores_fp64(Qc[s:s + 512], Xc, i.cpu().numpy(), ip)
        out[s:s + 512] = -np.sort(-f, axis=1)[:, k - 1]
    return out


def recall(ds: Dataset, ids, kth, k=10):
    """Tie-aware recall@k of returned ids (nq, >= k) against kth = ds.kth(k)."""
    ids = np.asarray(ids)[:, :k]
    out = 0.0
    for s in range(0, ids.shape[0], 1024):
        f = exact_scores_fp64(ds.Qc[s:s + 1024], ds.Xc, ids[s:s + 1024], ds.ip)
        tol = 1e-9 + 1e-7 * np.abs(kth[s:s + 1024])
        out += float((f >= (kth[s:s + 1024] - tol)[:, None]).sum())
    return out / (ids.shape[0] * k)


# ----------------------------------------------------------------- timing / output
def timed(fn, repeats=3):
    """Best wall time of `repeats` runs after one warm-up; returns (seconds, last result)."""
    out = fn()
    best = float("inf")
    for _ in range(repeats):
        torch.cuda.synchronize()
        t = time.perf_counter()
        out = fn()
        torch.cuda.synchronize()
        best = min(best, time.perf_counter() - t)
    return best, out


def environment():
    env = {"python": sys.version.split()[0], "torch": torch.__version__,
           "cuda": torch.version.cuda, "host": platform.processor() or platform.machine()}
    if torch.cuda.is_available():
        env["gpu"] = torch.cuda.get_device_name()
    try:
        env["commit"] = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=Path(__file__).parent,
                                       capture_output=True, text=True).stdout.strip()
    except OSError:
        pass
    return env


def write_json(path, **payload):
    """Write the result with the environment it was measured in."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload.setdefault("env", environment())
    path.write_text(json.dumps(payload, indent=1))
    print("wrote", path)
