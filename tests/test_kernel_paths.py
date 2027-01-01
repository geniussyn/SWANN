"""Every kernel path computes the same answer, bit for bit.

  tile configurations  the 4-bit int8-MMA traversal has four instantiations (TcCfg 0..3:
                       8-block plain loop, 4- and 3-block pipelined loops, the 8-warp
                       split-K block) and two control loops (advance_body and the
                       restructured fast loops). Forced one after another on the same
                       inputs, they return the same queues, distances, flags and counters:
                       one branch per query, and several branches run one after another
                       (claims, shared distances, shared bound, eps stop).
  rerank               the tensor path's exact distance kernel (rerank_dd) equals torch's
                       arithmetic bit for bit, and the CUDA-graph replay of the tensor
                       path returns what the eager path returns.

Run: pytest tests/test_kernel_paths.py        (needs an sm_80+ GPU; skipped without one)
"""

import numpy as np
import pytest
import torch

from swann import engine as E                                        # noqa: E402

pytestmark = pytest.mark.skipif(not (torch.cuda.is_available()
                                     and torch.cuda.get_device_capability() >= (8, 0)),
                                reason="needs an sm_80+ CUDA device")
DEV = "cuda"


def corpus(n, d, deg=32, nq=24, seed=0):
    rng = np.random.default_rng(seed)
    cent = rng.standard_normal((40, d), dtype=np.float32)
    X = cent[rng.integers(0, 40, n)] + 0.7 * rng.standard_normal((n, d), dtype=np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    Q = cent[rng.integers(0, 40, nq)] + 0.7 * rng.standard_normal((nq, d), dtype=np.float32)
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    Xg = torch.from_numpy(X).to(DEV)
    sim = Xg @ Xg.T
    sim.fill_diagonal_(-float("inf"))
    G = torch.topk(sim, deg, dim=1).indices.to(torch.int32).contiguous()
    P, sc, rot = E.pack_narrow(Xg, 4)
    Qr = E.rotate_queries(torch.from_numpy(Q).to(DEV), rot)
    return dict(P=P, sc=sc, Qr=Qr, G=G, n=n)


@pytest.fixture(scope="module", params=[(256, 8), (256, 16), (2048, 8), (2048, 16), (4096, 16)])
def C(request):
    d, bits = request.param
    E.set_scoring("mma")
    E.set_query_bits(bits)
    yield corpus(3000, d)
    E.set_query_bits(8)
    E.ext().set_tccfg(-1)


def run(C, cfg, J, claim, eps, L=24, B=24):
    E.ext().set_tccfg(cfg)
    nq = C["Qr"].shape[0]
    rng = np.random.default_rng(3)
    seeds = torch.from_numpy(np.stack([rng.choice(C["n"], J, replace=False) for _ in range(nq)])
                             .astype(np.int32)).to(DEV)
    st = E.init_states(C["P"], C["Qr"], seeds, L=L, B=B, D=C["G"].shape[1], metric=E.METRIC_IP,
                       team_size=16, stop_eps=eps, kstop=10, shared_cache=True, shared_bound=True,
                       exclusive=True, xscale=C["sc"], xbits=4, claim=claim)
    deg = E.graph_degrees(C["G"])
    for j in range(J):           # branches of a query one after another: a deterministic schedule
        act = torch.tensor([q * J + j for q in range(nq)], dtype=torch.int32, device=DEV)
        E.advance(C["P"], C["G"], C["Qr"], st, B, active=act, deg=deg, xscale=C["sc"], xbits=4)
    torch.cuda.synchronize()
    return [t.cpu().numpy() for t in (st.ids, st.dist.view(torch.int32), st.expanded, st.counters)]


@pytest.mark.parametrize("J,claim,eps", [(1, "expansion", -1.0), (1, "expansion", 0.05),
                                         (4, "expansion", -1.0), (4, "expansion", 0.1),
                                         (4, "share", -1.0), (4, "share", 0.1)])
def test_tile_configs_agree(C, J, claim, eps):
    ref = run(C, 0, J, claim, eps)
    for cfg in (1, 2, 3, 4, 5, 6):
        got = run(C, cfg, J, claim, eps)
        for name, a, b in zip(("ids", "dist", "expanded", "counters"), ref, got):
            assert np.array_equal(a, b), f"cfg {cfg} differs from cfg 0 in {name}"


@pytest.fixture(scope="module", params=[(d, kind) for d in (128, 256, 1024, 2048, 3072, 4096)
                                        for kind in ("data", "random", "max")])
def F(request):
    """Inputs of the FP8 comparison: a packed corpus, uniformly random codes, and the largest counts there
    are (codes 15 but for a few rows' worth of noise, queries at 255 but for one coordinate that sets the
    range)."""
    if torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("FP8 MMAs need compute capability 8.9")
    d, kind = request.param
    E.set_query_bits(8)
    c = corpus(3000, d)
    g = torch.Generator(device=DEV).manual_seed(d)
    if kind != "data":
        c["P"] = torch.randint(0, 256, c["P"].shape, device=DEV, generator=g, dtype=torch.uint8).contiguous()
    if kind == "max":
        c["P"][torch.rand(c["P"].shape, device=DEV, generator=g) > 0.02] = 255
        q = torch.ones_like(c["Qr"]); q[:, 0] = 0.0
        q[torch.rand(q.shape, device=DEV, generator=g) < 0.02] = 0.5
        c["Qr"] = q.contiguous()
    yield c
    E.set_scoring("mma")
    E.ext().set_tccfg(-1)


@pytest.mark.parametrize("J,claim,eps", [(1, "expansion", -1.0), (4, "expansion", 0.1),
                                         (4, "share", 0.1)])
def test_fp8_is_bitwise_int8(F, J, claim, eps):
    """Every tile configuration on FP8 (E4M3) MMAs returns the bits of the int8 MMAs: queues, distances,
    flags and counters. The fp32 accumulation of the Tensor Core is not specified as IEEE, so this is what
    the exactness of the FP8 path rests on."""
    E.set_scoring("mma")
    ref = run(F, 0, J, claim, eps)
    E.set_scoring("fp8mma")
    for cfg in range(7):
        got = run(F, cfg, J, claim, eps)
        for name, a, b in zip(("ids", "dist", "expanded", "counters"), ref, got):
            assert np.array_equal(a, b), f"FP8 cfg {cfg} differs from int8 in {name}"


@pytest.mark.parametrize("d", [128, 132, 960, 1024, 4096])
@pytest.mark.parametrize("metric", [E.METRIC_IP, E.METRIC_L2])
@pytest.mark.parametrize("rows,nd", [(1, 16), (3, 10), (256, 32), (232, 128), (768, 128)])
def test_rerank_dd_is_torch(d, metric, rows, nd):
    g = torch.Generator(device=DEV).manual_seed(d + rows)
    Xf = torch.randn((5000, d), device=DEV, generator=g).half()
    q = torch.randn((rows, d), device=DEV, generator=g)
    Ik = torch.randint(0, 5000, (rows, nd), device=DEV, generator=g)
    alive = torch.rand((rows, nd), device=DEV, generator=g) > 0.1
    Ik = torch.where(alive, Ik, torch.full_like(Ik, -1))
    want = E._rerank_dists_torch(Ik, alive, Xf, q, metric)
    got = E._rerank_dists(Ik, alive, Xf, q, metric)
    assert torch.equal(got.view(torch.int32), want.view(torch.int32))
    if (d == 128 or 128 < d <= 8160) and rows * nd >= 16:   # where the kernel is taken, compare it directly
        dd = E.ext().rerank_dd(Ik.contiguous(), alive.contiguous(), Xf, q.contiguous(), metric)
        assert torch.equal(dd.view(torch.int32), want.view(torch.int32))


@pytest.mark.parametrize("metric", [E.METRIC_IP, E.METRIC_L2])
def test_rerank_graph_equals_eager(metric):
    g = torch.Generator(device=DEV).manual_seed(1)
    n, d, Q, J, L = 4000, 960, 300, 3, 24
    Xf = torch.randn((n, d), device=DEV, generator=g).half()
    Qv = torch.randn((Q, d), device=DEV, generator=g)
    ids = torch.randint(-1, n, (Q, J, L), device=DEV, generator=g, dtype=torch.int32)
    dist = torch.rand((Q, J, L), device=DEV, generator=g)
    st = E.SearchState(ids=ids, dist=dist, expanded=None, lineage=None, visited=None, counters=None,
                       B=1, metric=metric, team_size=16)
    was = E.rerank_graphs(False)
    try:
        eager = E.rerank(st, Xf, Qv, k=10, depth=64, metric=metric, fused=False)
        E.rerank_graphs(True)
        for _ in range(3):                         # capture, then replays
            got = E.rerank(st, Xf, Qv, k=10, depth=64, metric=metric, fused=False)
            assert torch.equal(got, eager)
    finally:
        E.rerank_graphs(was)


@pytest.mark.parametrize("d", [128, 960])
@pytest.mark.parametrize("metric", [E.METRIC_IP, E.METRIC_L2])
@pytest.mark.parametrize("Q,J,L,depth", [(5000, 1, 10, 32), (1000, 8, 64, 128), (2100, 32, 128, 64)])
def test_rerank_grouped_chunks_equal_256(d, metric, Q, J, L, depth):
    """The grouped chunks (<= 768 rows) return the bits of 256-row chunks, ties included:
    narrow scores drawn from a few levels, so equal keys are everywhere."""
    g = torch.Generator(device=DEV).manual_seed(Q + J)
    n = 3000
    Xf = torch.randn((n, d), device=DEV, generator=g).half()
    Xf[1::7] = Xf[0::7][: Xf[1::7].shape[0]]                 # duplicate vectors: exact-distance ties
    Qv = torch.randn((Q, d), device=DEV, generator=g)
    ids = torch.randint(-1, n, (Q, J * L), device=DEV, generator=g, dtype=torch.int32)
    dist = torch.randint(0, 6, (Q, J * L), device=DEV, generator=g).float() / 8
    ref = torch.cat([E._rerank_tensor(ids[s:s + 256], dist[s:s + 256], Xf, Qv[s:s + 256], 10, depth, metric, 256)
                     for s in range(0, Q, 256)])
    got = E._rerank_tensor(ids, dist, Xf, Qv, 10, depth, metric, 256)
    assert torch.equal(got, ref)
