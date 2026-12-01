"""The public interface: build an index over vectors, then search it.

    import swann
    index = swann.Index.build(X, metric="ip")            # X: (n, d) float32
    ids, dist = index.search(Q, k=10)

Three storage formats, chosen with `storage=`:

  "fp16" (default)  vectors in half precision. For inner product a 1-bit sign
                    code of every vector is kept beside them (d/8 bytes), and an
                    expansion estimates each fresh neighbour from its code on the
                    Tensor Cores before deciding whether to read the vector.
  "fp32"            the same, at full precision.
  "4bit"            a fixed random rotation, then 16 levels with a per-vector
                    scale, two values a byte. The traversal reads only these
                    codes -- on the Tensor Cores, int4 or int8 MMA chosen for the
                    GPU -- and the best `rescore` entries are re-ranked against
                    an fp16 copy. The fastest format on embedding corpora.

Everything runs on the GPU the vectors live on. Tensor Core use is chosen per
GPU (see `tensor_cores` and `code_engine` in `swann.engine`); every engine
computes the same integers, so the choice changes speed, never results.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict, replace
from pathlib import Path

import numpy as np
import torch

from . import engine as E
from . import select_a as S

METRICS = {"ip": E.METRIC_IP, "l2": E.METRIC_L2}
STORAGES = ("fp16", "fp32", "4bit")


@dataclass
class SearchConfig:
    """Search knobs.

    branches   V: trajectories one query is split into, one thread block each.
               More branches reach more of a fragmented answer; on embedding
               corpora 4-16 is typical, on hard corpora 32-128.
    queue      L: width of each branch's candidate queue.
    budget     B: cap on expansions per branch; stop_eps usually binds first.
    stop_eps   stop a branch once its best unexpanded candidate is worse than
               the query's current k-th answer by this fraction. The main
               accuracy/throughput dial. Negative disables it.
    team       threads cooperating on one exact distance (fp16/fp32).
    rescore    4-bit storage: queue entries re-ranked against the fp16 copy.
    margin     fp16/fp32 sign-code filter: skip a neighbour whose estimate lies
               beyond the frontier limit by more than this (distance units).
    cinit      the filter's slack for a branch's first expansion, which has no
               radius yet; negative disables that part.
    """
    branches: int = 8
    queue: int = 12
    budget: int = 64
    stop_eps: float = 0.05
    team: int = 16
    rescore: int = 32
    margin: float = 0.02
    cinit: float = 0.0


def _cuda(a, dtype=torch.float32) -> torch.Tensor:
    if isinstance(a, np.ndarray):
        a = torch.from_numpy(np.ascontiguousarray(a))
    return a.to(device="cuda", dtype=dtype).contiguous()


def _sign_codes(X32: torch.Tensor, chunk: int = 100_000):
    """1-bit codes of x - mu (bit b of word w = dimension 32w + b), the scale
    ||x - mu||^2 / ||x - mu||_1 and mu, for the two-phase filter."""
    n, d = X32.shape
    if d % 32:
        return None
    mu = X32.mean(0)
    cw = d // 32
    codes = torch.empty((n, cw), dtype=torch.int32, device=X32.device)
    alpha = torch.empty(n, device=X32.device)
    sh = torch.arange(32, device=X32.device)
    for s in range(0, n, chunk):
        R = X32[s:s + chunk] - mu
        c = ((R > 0).to(torch.int64).view(R.shape[0], cw, 32) << sh).sum(-1)
        codes[s:s + chunk] = torch.where(c >= 2 ** 31, c - 2 ** 32, c).to(torch.int32)
        alpha[s:s + chunk] = (R * R).sum(1) / R.abs().sum(1).clamp(min=1e-12)
    return codes.contiguous(), alpha.contiguous(), mu.contiguous()


class Index:
    """A proximity graph plus the vectors it indexes, resident on one GPU."""

    def __init__(self, vectors, graph, metric: str = "ip", storage: str = "fp16",
                 catalogue_size: int = 4096, seed: int = 0, filter: bool = True,
                 catalogue=None):
        if metric not in METRICS:
            raise ValueError(f"metric must be one of {sorted(METRICS)}")
        if storage not in STORAGES:
            raise ValueError(f"storage must be one of {STORAGES}")
        if storage == "4bit" and metric != "ip":
            raise ValueError("4-bit storage is inner product only; normalise the vectors")
        X32 = _cuda(vectors)
        if metric == "ip":
            X32 = X32 / X32.norm(dim=1, keepdim=True).clamp(min=1e-12)
        self.metric, self.storage, self._m = metric, storage, METRICS[metric]
        self.n, self.dim = X32.shape
        self.G = _cuda(graph, torch.int32)
        self.deg = E.graph_degrees(self.G)
        if catalogue is None:
            g = torch.Generator().manual_seed(seed)
            catalogue = torch.randperm(self.n, generator=g)[:min(catalogue_size, self.n)].sort().values
        self.catalogue = _cuda(catalogue, torch.int64)
        # the catalogue is scored in fp32 (TF32): only which nodes start the search
        # depends on it, never a distance the search computes
        self._cat = S.pool_vectors(X32, self.catalogue)
        self._codes = None
        if storage == "4bit":
            self._X, self._xs, self._rot = E.pack4(X32)
            self._Xf = X32.half().contiguous()               # the rescore copy
        else:
            self._X = X32 if storage == "fp32" else X32.half().contiguous()
            if filter and metric == "ip":
                self._codes = _sign_codes(X32)
        del X32

    # -- construction ----------------------------------------------------
    @classmethod
    def build(cls, vectors, metric: str = "ip", storage: str = "fp16", degree: int = 64,
              candidates: int = 128, alpha: float = 1.2, min_in: int = 8,
              verbose: bool = False, **kw) -> "Index":
        """Build the graph over `vectors` (exact candidates: minutes at 10^6)."""
        from .build import build_graph
        X32 = _cuda(vectors)
        if metric == "ip":
            X32 = X32 / X32.norm(dim=1, keepdim=True).clamp(min=1e-12)
        G = build_graph(X32, metric=metric, degree=degree, candidates=candidates,
                        alpha=alpha, min_in=min_in, verbose=verbose)
        return cls(X32, G, metric=metric, storage=storage, **kw)

    # -- search ----------------------------------------------------------
    @torch.no_grad()
    def search(self, queries, k: int = 10, config: SearchConfig | None = None,
               numpy: bool = True, **overrides):
        """(ids, distances), each (nq, k). Distances are 1 - <q, x> for "ip"
        and squared L2 for "l2". Batches above 65535 queries are split."""
        cfg = replace(config or SearchConfig(), **overrides)
        Q = _cuda(queries)
        if self.metric == "ip":
            Q = Q / Q.norm(dim=1, keepdim=True).clamp(min=1e-12)
        outs = [self._search(Q[s:s + 65535], k, cfg) for s in range(0, Q.shape[0], 65535)]
        ids = torch.cat([o[0] for o in outs]); dist = torch.cat([o[1] for o in outs])
        return (ids.cpu().numpy(), dist.cpu().numpy()) if numpy else (ids, dist)

    def _search(self, Q, k, cfg):
        ent = S.select_nearest(Q, self._cat, cfg.branches, metric=self._m)
        seeds = self.catalogue[ent].to(torch.int32)
        common = dict(k=k, L=cfg.queue, B=cfg.budget, metric=self._m, team_size=cfg.team,
                      policy=E.POLICY_BEST, stop_eps=cfg.stop_eps, deg=self.deg,
                      shared_cache=True, exclusive=True, shared_bound=True, elide_visited=True)
        if self.storage == "4bit":
            Qr = E.rotate_queries(Q, self._rot)
            ids, dist, st = E.search(self._X, self.G, Qr, seeds, xscale=self._xs, xbits=4, **common)
            if cfg.rescore:
                ids = E.rerank(st, self._Xf, Q, k=k, depth=max(cfg.rescore, k), metric=self._m)
                x = self._Xf[ids.clamp(min=0).long()].float()
                dist = 1.0 - (x * Q.unsqueeze(1)).sum(-1)
                dist = torch.where(ids >= 0, dist, torch.full_like(dist, float("inf")))
            return ids, dist
        codes = None
        if self._codes is not None:
            codes = (*self._codes, float(cfg.margin), float(cfg.cinit))
        ids, dist, _ = E.search(self._X, self.G, Q, seeds, codes=codes, **common)
        return ids, dist

    # -- persistence -----------------------------------------------------
    def save(self, path) -> None:
        """Write the graph, the catalogue and the settings. The vectors are yours."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        np.save(path / "graph.npy", self.G.cpu().numpy())
        np.save(path / "catalogue.npy", self.catalogue.cpu().numpy())
        (path / "index.json").write_text(json.dumps(
            {"metric": self.metric, "storage": self.storage, "n": int(self.n),
             "d": int(self.dim), "degree": int(self.G.shape[1]),
             "filter": self._codes is not None}, indent=2))

    @classmethod
    def load(cls, path, vectors, **kw) -> "Index":
        path = Path(path)
        meta = json.loads((path / "index.json").read_text())
        kw.setdefault("storage", meta.get("storage", "fp16"))
        kw.setdefault("filter", meta.get("filter", True))
        return cls(vectors, np.load(path / "graph.npy"), metric=meta["metric"],
                   catalogue=np.load(path / "catalogue.npy"), **kw)

    def __repr__(self) -> str:
        tc = ""
        if self.storage == "4bit":
            tc = {0: ", TC off", 1: ", TC int4", 2: ", TC int8"}.get(int(E.ext().tc4_mode()), "")
        elif self._codes is not None:
            tc = ", TC sign-code filter"
        return (f"Index(n={self.n:,}, d={self.dim}, degree={self.G.shape[1]}, "
                f"metric={self.metric!r}, storage={self.storage!r}{tc})")
