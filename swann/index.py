"""The public interface: build an index over vectors, then search it.

    import swann
    index = swann.Index.build(X, metric="ip")     # X: (n, d) float32
    ids, dist = index.search(Q, k=10)

This is the configuration the paper calls SWANN: a graph from our builder
(degree 64), 4-bit codes of the rotated vectors scored with SynQ on int8 Tensor
Core MMAs, the best `rerank` queue entries re-ranked against an fp16 copy, and V
coordinated branches per query whose seeds are the V nearest entries of a fixed
random pool of P = 4096 nodes. The CUDA-core variants of the paper's ablations
are reachable through `scoring=` ("dp4a", "float") and `format=` ("fp16",
"fp32").
"""
from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch

from . import engine as E
from . import seeds as S

METRICS = {"ip": E.METRIC_IP, "l2": E.METRIC_L2}
FORMATS = ("4bit", "fp16", "fp32")
LIFT_S = 0.5          # cap on the scale of the L2 -> IP lift coordinate


@dataclass
class SearchConfig:
    """Search knobs. V, L and stop_eps set the recall/throughput trade-off and
    are swept per corpus in the paper (V 1..128, L k..128, eps 0..inf);
    budget = 64 and pool size 4096 are fixed there.

    branches  V: branches one query is split into, one thread block each.
    queue     L: width of each branch's candidate queue (L >= k).
    budget    B: cap on expansions per branch.
    stop_eps  stop a branch once its best unexpanded candidate is worse than the
              query's current k-th distance by this fraction; < 0 disables.
    rerank    queue entries re-ranked against the fp16 copy (4-bit format; 32,
              64 or 128 in the paper). 0 returns the 4-bit distances' order.
    scoring   4-bit format: "mma" (SynQ on int8 Tensor Cores, the default),
              "dp4a" (the same integer score on CUDA cores), "float" (codes
              unpacked to floats on CUDA cores), "int4" (int4 MMAs, sm_80-sm_90),
              "fp16mma" (the same integer score on FP16 Tensor Core MMAs).
    claim     when a branch claims a node in the query's shared table:
              "evaluation" (when it starts to evaluate it: evaluations are
              shared, the table is probed once per neighbour), "expansion"
              (when it selects it for expansion: one lookup per expansion,
              evaluations not shared), or "auto" (default): "expansion" for a
              search call of at most AUTO_EXPANSION_MAX_BATCH queries and
              "evaluation" for larger batches. This is the paper's choice:
              claims at expansion are faster at batches of 1 and 10 (Table 3),
              claims at evaluation on the whole query set (Figure 5, Table 2).
              The coordination ablation (Table 5) adds "share" (the table shares
              distances, no claims) and "none" (independent branches, no table).
    bound     the shared bound tau on the query's k-th distance (default on; off
              only for the coordination ablation).
    format    "4bit" (default), or "fp16" / "fp32" vectors with exact distances
              on CUDA cores (the paper's fp16 and fp32 variants; fp16 is always
              available, fp32 needs formats=(..., "fp32")).
    """
    branches: int = 8
    queue: int = 16
    budget: int = 64
    stop_eps: float = 0.05
    rerank: int = 32
    scoring: str = "mma"
    format: str = "4bit"
    claim: str = "auto"
    bound: bool = True


AUTO_EXPANSION_MAX_BATCH = 10     # claim="auto": batches up to this size claim at expansion
CLAIMS = ("auto", "evaluation", "expansion", "share", "none")


def claim_mode(claim: str, batch: int) -> str:
    """The claim mode a search of `batch` queries uses (resolves "auto")."""
    if claim not in CLAIMS:
        raise ValueError(f"claim must be one of {CLAIMS}")
    if claim == "auto":
        return "expansion" if batch <= AUTO_EXPANSION_MAX_BATCH else "evaluation"
    return claim


def _cuda(a, dtype=torch.float32) -> torch.Tensor:
    if isinstance(a, np.ndarray):
        a = torch.from_numpy(np.ascontiguousarray(a))
    return a.to(device="cuda", dtype=dtype).contiguous()


def _normalise(X):
    return X / X.norm(dim=1, keepdim=True).clamp(min=1e-12)


def random_pool(n: int, size: int = 4096, seed: int = 0) -> np.ndarray:
    """The seed pool of the paper: `size` distinct node ids, sorted."""
    return np.sort(np.random.default_rng(seed).choice(n, size=min(size, n), replace=False))


class Index:
    """A proximity graph plus the vectors it indexes, resident on one GPU.

    vectors   (n, d) float array or tensor. For metric "ip" the rows are
              L2-normalised here.
    graph     (n, D) int32 neighbour table, -1 padded at row ends (`build_graph`).
    metric    "ip" (distance 1 - <q, x>) or "l2" (squared L2).
    formats   stored formats to prepare: "4bit" (codes + fp16 rerank copy) and
              optionally "fp16" / "fp32" for the CUDA-core variants.
    pool_size, seed   the random seed pool (or pass `pool`, an id array).

    Attributes used by the reproduction scripts: `G`, `deg`, `pool`,
    `pool_vectors`, `X16` (fp16 copy), `X32` (if prepared), `codes` (dict with
    "codes", "scale", "rot"), `lift_queries(Q)`.
    """

    def __init__(self, vectors, graph, metric: str = "ip", formats=("4bit",),
                 pool_size: int = 4096, seed: int = 0, pool=None):
        if metric not in METRICS:
            raise ValueError(f"metric must be one of {sorted(METRICS)}")
        if any(f not in FORMATS for f in formats):
            raise ValueError(f"formats must be among {FORMATS}")
        X32 = _cuda(vectors)
        if metric == "ip":
            X32 = _normalise(X32)
        self.metric, self._m = metric, METRICS[metric]
        self.n, self.dim = X32.shape
        self.G = _cuda(graph, torch.int32)
        if self.G.shape[0] != self.n:
            raise ValueError(f"graph has {self.G.shape[0]} rows for {self.n} vectors")
        self.deg = E.graph_degrees(self.G)
        self.pool = _cuda(random_pool(self.n, pool_size, seed) if pool is None else pool, torch.int64)
        self.pool_vectors = S.pool_vectors(X32, self.pool)
        self.X16 = X32.half().contiguous()            # fp16 format and the rerank copy
        self.X32 = X32 if "fp32" in formats else None
        self.codes = self._pack4(X32) if "4bit" in formats else None
        self.formats = tuple(formats)
        del X32
        torch.cuda.empty_cache()

    # -- 4-bit codes -------------------------------------------------------
    def _pack4(self, X):
        """Rotated 4-bit codes, padded to d % 128 == 0 for the Tensor Core tiles.

        An L2 corpus is lifted to inner product first: with x and q centred on
        the corpus mean, x'' = [x, s (|x|^2 - c), 0...] and q'' = [2q, -1/s, 0...]
        / (|q|^2 + c), so 1 - <q'', x''> = |q - x|^2 / (|q|^2 + c), a positive
        multiple of the L2 distance per query (order kept, distance >= 0). The
        scale s balances the extra coordinate against the others,
        s = min(0.5, 1 / sqrt(2 std(|x|^2))). The rerank uses plain L2.
        """
        n, d = X.shape
        l2 = self.metric == "l2"
        dl = -(-(d + int(l2)) // 128) * 128
        Xl = torch.zeros((n, dl), device=X.device)
        lift = None
        if l2:
            mu = X.mean(0)
            Xm = X - mu
            n2 = (Xm * Xm).sum(1)
            c = n2.mean()
            s = min(LIFT_S, float(1.0 / torch.sqrt(2 * n2.std())))
            Xl[:, :d] = Xm
            Xl[:, d] = s * (n2 - c)
            lift = (mu, c, s)
            del Xm, n2
        else:
            Xl[:, :d] = X
        codes, scale, rot = E.pack_narrow(Xl.contiguous(), 4)
        del Xl
        return {"codes": codes, "scale": scale, "rot": rot, "dl": dl, "lift": lift}

    def lift_queries(self, Q):
        """Queries into the coordinates the 4-bit codes were packed in (before the
        rotation): zero-padded, and for an L2 corpus lifted to inner product."""
        t = self.codes
        Ql = torch.zeros((Q.shape[0], t["dl"]), device=Q.device)
        if t["lift"] is None:
            Ql[:, :self.dim] = Q
            return Ql
        mu, c, s = t["lift"]
        Qm = Q - mu
        Ql[:, :self.dim] = 2 * Qm
        Ql[:, self.dim] = -1.0 / s
        return (Ql / ((Qm * Qm).sum(1, keepdim=True) + c)).contiguous()

    # -- construction ------------------------------------------------------
    @classmethod
    def build(cls, vectors, metric: str = "ip", degree: int = 64,
              build_options: dict | None = None, **kw) -> "Index":
        """Build the graph over `vectors` with the paper's builder (swann.build),
        then the index. `build_options` go to `build_graph` (C, ladder, cap, sym,
        engine, dp4a, timings); other keywords go to the constructor."""
        from .build import build_graph
        X32 = _cuda(vectors)
        if metric == "ip":
            X32 = _normalise(X32)
        G = build_graph(X32, metric=metric, degree=degree, **(build_options or {}))
        return cls(X32, G, metric=metric, **kw)

    # -- search ------------------------------------------------------------
    @torch.no_grad()
    def search(self, queries, k: int = 10, config: SearchConfig | None = None,
               numpy: bool = True, **overrides):
        """(ids, distances), each (nq, k). Distances are 1 - <q, x> for "ip" and
        squared L2 for "l2" (from the fp16 copy for the 4-bit format).

        Runs on the current CUDA stream. The per-query claim tables are kept between
        calls per (batch size, table size, device, stream), so calls on different
        streams (e.g. one stream per thread) never share them and may run
        concurrently; calls on one stream are ordered by it. See engine.py, "Call
        model"."""
        cfg = replace(config or SearchConfig(), **overrides)
        if cfg.format not in self.formats and cfg.format != "fp16":
            raise ValueError(f"format {cfg.format!r} was not prepared (formats={self.formats})")
        if cfg.queue < k:
            raise ValueError("queue (L) must be >= k")
        Q = _cuda(queries)
        if Q.shape[1] != self.dim:
            raise ValueError(f"queries have d = {Q.shape[1]}, the index d = {self.dim}")
        if self.metric == "ip":
            Q = _normalise(Q)
        if cfg.format == "4bit":
            E.set_scoring(cfg.scoring)
        cfg = replace(cfg, claim=claim_mode(cfg.claim, Q.shape[0]))
        # bound the per-query visited tables of a batch (V = 1 and claims at
        # expansion keep a private one per branch)
        shared = cfg.branches > 1 and cfg.claim == "evaluation"
        H = 1 if shared else E.visited_size(cfg.budget, self.G.shape[1])
        step = max(1, min(65535, int(8e9 // (cfg.branches * H * 4))))
        outs = [self._search(Q[s:s + step], k, cfg) for s in range(0, Q.shape[0], step)]
        ids = torch.cat([o[0] for o in outs]); dist = torch.cat([o[1] for o in outs])
        return (ids.cpu().numpy(), dist.cpu().numpy()) if numpy else (ids, dist)

    def _search(self, Q, k, cfg):
        ent = S.select_nearest(Q, self.pool_vectors, cfg.branches, metric=self._m)
        seeds = self.pool[ent].to(torch.int32)
        common = dict(k=k, L=cfg.queue, B=cfg.budget, stop_eps=cfg.stop_eps, deg=self.deg,
                      shared_cache=True, shared_bound=bool(cfg.bound), exclusive=True,
                      elide_visited=True, claim=cfg.claim)
        if cfg.format != "4bit":
            X = self.X32 if cfg.format == "fp32" else self.X16
            ids, dist, _ = E.search(X, self.G, Q, seeds, metric=self._m, **common)
            return ids, dist
        t = self.codes
        Qr = E.rotate_queries(self.lift_queries(Q), t["rot"])
        ids, dist, st = E.search(t["codes"], self.G, Qr, seeds, metric=E.METRIC_IP,
                                 xscale=t["scale"], xbits=4, merge=not cfg.rerank, **common)
        if not cfg.rerank:
            return ids, dist
        ids = E.rerank(st, self.X16, Q, k=k, depth=max(cfg.rerank, k), metric=self._m)
        x = self.X16[ids.clamp(min=0).long()].float()
        if self.metric == "ip":
            dist = 1.0 - (x * Q.unsqueeze(1)).sum(-1)
        else:
            dist = ((x - Q.unsqueeze(1)) ** 2).sum(-1)
        dist = torch.where(ids >= 0, dist, torch.full_like(dist, float("inf")))
        return ids, dist

    # -- persistence -------------------------------------------------------
    def save(self, path) -> None:
        """Write the graph, the seed pool and the settings. The vectors are yours."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        np.save(path / "graph.npy", self.G.cpu().numpy())
        np.save(path / "pool.npy", self.pool.cpu().numpy())
        (path / "index.json").write_text(json.dumps(
            {"metric": self.metric, "formats": list(self.formats), "n": int(self.n),
             "d": int(self.dim), "degree": int(self.G.shape[1])}, indent=2))

    @classmethod
    def load(cls, path, vectors, **kw) -> "Index":
        path = Path(path)
        meta = json.loads((path / "index.json").read_text())
        kw.setdefault("formats", tuple(meta.get("formats", ("4bit",))))
        return cls(vectors, np.load(path / "graph.npy"), metric=meta["metric"],
                   pool=np.load(path / "pool.npy"), **kw)

    def __repr__(self) -> str:
        return (f"Index(n={self.n:,}, d={self.dim}, degree={self.G.shape[1]}, "
                f"metric={self.metric!r}, formats={self.formats})")
