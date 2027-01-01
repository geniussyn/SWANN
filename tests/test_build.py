"""The graph builder: exact candidates, and graphs that obey the table's contract.

The candidate stage is checked against a torch brute force on synthetic data and,
when SWANN_TEST_L2 / SWANN_TEST_IP point at an X.npy, on a slice of a real corpus,
at recall@128 >= 0.9999. Every graph is
checked for what the search kernel relies on: ids in range, no self loops, no
duplicate edges, -1 only as trailing padding, and in-degree within the cap.

Run: pytest tests/test_build.py      (SWANN_BUILD_N sets the real-corpus slice size)
"""
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from swann import _ext as E                                            # noqa: E402
from swann import build as B                                           # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
needs_sm80 = pytest.mark.skipif(not (torch.cuda.is_available() and E.has_build_ext()),
                                reason="the Tensor Core build needs sm_80+")

N_REAL = int(os.environ.get("SWANN_BUILD_N", "100000"))
CORPORA = {    # optional real-corpus slices: an X.npy (e.g. GIST and an embedding corpus)
    "l2": (os.environ.get("SWANN_TEST_L2", ""), "l2"),
    "ip": (os.environ.get("SWANN_TEST_IP", ""), "ip"),
}


def real(name, n=N_REAL):
    path, metric = CORPORA[name]
    if not path or not Path(path).exists():
        pytest.skip(f"set SWANN_TEST_{name.upper()} to an X.npy to run this test")
    return torch.from_numpy(np.ascontiguousarray(np.load(path, mmap_mode="r")[:n])).cuda(), metric


def synthetic(n, d, metric, dtype=torch.float32, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    # a clustered corpus, so that neighbourhoods are not all alike
    cent = torch.randn(max(4, n // 200), d, device="cuda", generator=g)
    X = cent[torch.randint(0, cent.shape[0], (n,), device="cuda", generator=g)]
    X = X + 0.5 * torch.randn(n, d, device="cuda", generator=g)
    if metric == "ip":
        X = X / X.norm(dim=1, keepdim=True)
    return X.to(dtype).contiguous()


def brute(X, C, metric):
    """Exact top-C ids by fp32 distances on the stored values, self excluded."""
    n = X.shape[0]
    xn = torch.cat([(X[s:s + 65536].float() ** 2).sum(1) for s in range(0, n, 65536)])
    out = []
    for s in range(0, n, 2048):
        A = X[s:s + 2048].float()
        S = torch.cat([A @ X[c:c + 65536].float().T for c in range(0, n, 65536)], 1)
        d = 1 - S if metric == "ip" else xn[s:s + 2048, None] - 2 * S + xn[None]
        d[torch.arange(d.shape[0]), torch.arange(s, s + d.shape[0])] = float("inf")
        out.append(torch.topk(d, C, dim=1, largest=False).indices)
        del S, d
    return torch.cat(out)


def recall(got, truth):
    hit = 0
    for s in range(0, got.shape[0], 4096):
        a, b = got[s:s + 4096].long(), truth[s:s + 4096].long()
        hit += int((a[:, :, None] == b[:, None, :]).any(2).sum())
    return hit / truth.numel()


def check_graph(G, n, degree, cap):
    assert G.shape == (n, degree) and G.dtype == torch.int32
    Gc = G.long()
    valid = Gc >= 0
    assert bool((Gc[valid] < n).all()), "id out of range"
    assert bool(((Gc == -1) | valid).all()), "only -1 may pad"
    # -1 only at the end of a row: once a row is invalid it stays invalid
    assert bool((valid[:, 1:] <= valid[:, :-1]).all()), "padding inside a row"
    rows = torch.arange(n, device=G.device).view(-1, 1)
    assert not bool(((Gc == rows) & valid).any()), "self loop"
    big = torch.where(valid, Gc, torch.full_like(Gc, -1 - n) - torch.arange(degree, device=G.device))
    srt = torch.sort(big, dim=1).values
    assert not bool((srt[:, 1:] == srt[:, :-1]).any()), "duplicate edge"
    if cap:
        indeg = torch.bincount(Gc[valid], minlength=n)
        assert int(indeg.max()) <= cap, f"in-degree {int(indeg.max())} over cap {cap}"
    return valid.sum(1).float().mean().item()


# ---------------------------------------------------------------- candidates
@needs_sm80
@pytest.mark.parametrize("name", ["l2", "ip"])
def test_candidates_exact_real(name):
    from swann.filtered_gemm import knn_candidates_tc
    X, metric = real(name)
    truth = brute(X, 128, metric)
    for sym in (True, False):
        stats = {}
        idx, dst = knn_candidates_tc(X, 128, metric, sym=sym, stats=stats)
        r = recall(idx, truth)
        assert r >= 0.9999, (name, sym, r, stats)
        assert bool((dst[:, 1:] >= dst[:, :-1]).all()), "distances not ascending"


@needs_sm80
@pytest.mark.parametrize("n,d,metric,dtype", [
    (5003, 100, "l2", torch.float32),     # n off the 128-row tile, d off every padding
    (3001, 100, "ip", torch.float16),
    (4099, 2050, "ip", torch.float32),    # the packed-int4 path
])
def test_candidates_exact_odd_shapes(n, d, metric, dtype):
    from swann.filtered_gemm import knn_candidates_tc
    X = synthetic(n, d, metric, dtype)
    idx, _ = knn_candidates_tc(X, 64, metric)
    assert recall(idx, brute(X, 64, metric)) >= 0.9999


# ---------------------------------------------------------------- graphs
@needs_sm80
@pytest.mark.parametrize("name", ["l2", "ip"])
def test_phi_graph_real(name):
    X, metric = real(name)
    T = {}
    G = B.build_graph(X, metric, timings=T)
    deg = check_graph(G, X.shape[0], 64, 96)
    assert deg > 40, deg


@needs_sm80
@pytest.mark.parametrize("n,d,metric,dtype", [
    (5003, 100, "l2", torch.float32),
    (3001, 100, "ip", torch.float16),
    (777, 64, "l2", torch.float32),       # small enough for the plain sweep
    (40, 16, "ip", torch.float32),        # fewer rows than candidates
])
def test_phi_graph_odd_shapes(n, d, metric, dtype):
    X = synthetic(n, d, metric, dtype)
    G = B.build_graph(X, metric, degree=32)
    check_graph(G, n, 32, 48)


def test_torch_engine_matches_cuda():
    """The torch fallback: same contract, and (where the kernels exist to compare
    against) nearly the same graph -- they differ only by fp16 rounding in the prune."""
    n, d, metric = 3001, 100, "l2"
    X = synthetic(n, d, metric)
    Gt = B.build_graph(X, metric, degree=32, engine="torch")
    check_graph(Gt, n, 32, 48)
    if not E.has_build_ext():
        return
    Gc = B.build_graph(X, metric, degree=32, engine="cuda")
    a, b = Gt.long(), Gc.long()
    same = ((a[:, :, None] == b[:, None, :]) & (a[:, :, None] >= 0)).any(2).sum().item()
    assert same / max(1, int((b >= 0).sum())) > 0.97


def _ladder_fp16_offsets(X, cand, du, deg, metric, ladder=B.LADDER):
    """The ladder rule with the kernel's arithmetic: offsets (v - u) rounded to fp16, then
    an fp32-accumulated Gram (the WMMA path), keep order = admission order."""
    n, P = cand.shape
    scale = 0.5 if metric == "ip" else 1.0
    Xe = X.half().float()
    out = torch.full((n, deg), -1, dtype=torch.int32, device=X.device)
    for s in range(0, n, 512):
        e = min(s + 512, n)
        c, d = cand[s:e], du[s:e].float()
        valid = c >= 0
        V = (Xe[c.clamp(min=0).long()] - Xe[s:e].unsqueeze(1)).half().float()
        Gm = torch.bmm(V, V.transpose(1, 2))
        dg = torch.diagonal(Gm, dim1=1, dim2=2)
        pair = (dg.unsqueeze(2) + dg.unsqueeze(1) - 2.0 * Gm).clamp(min=0) * scale
        kept = torch.zeros_like(valid)
        rank = torch.full(c.shape, 1 << 20, dtype=torch.long, device=X.device)
        nk = torch.zeros(e - s, dtype=torch.long, device=X.device)
        for a in ladder:
            for i in range(P):
                viol = (kept & (a * pair[:, :, i] <= d[:, i:i + 1])).any(1)
                take = (nk < deg) & valid[:, i] & ~kept[:, i] & ~viol
                rank[:, i] = torch.where(take, nk, rank[:, i])
                kept[:, i] |= take
                nk += take.long()
        o = torch.argsort(rank, dim=1, stable=True)[:, :deg]
        out[s:e] = torch.where(torch.gather(kept, 1, o), torch.gather(c, 1, o),
                               torch.full_like(o, -1, dtype=c.dtype)).to(torch.int32)
    return out


@needs_sm80
def test_ladder_kernel_matches_torch():
    """The kernel rounds each candidate offset (v - u) to fp16 before its Tensor Core Gram
    (see build_prune.cu); the torch path forms the offsets in fp32. Near-tie decisions
    therefore differ, and one differing admission shifts the rest of the row, so whole
    rows agree only ~94% between the two although ~99.9% of the edges are shared. The
    kernel is checked row for row against the same rule with its own arithmetic, and edge
    for edge against the fp32 torch path."""
    n, d, metric = 4000, 96, "ip"
    X = synthetic(n, d, metric)
    cand, cdist = B.exact_candidates(X, 128, metric)
    Fk = B.ladder_prune(B._half_rows(X), cand, cdist, 48, metric=metric, cuda=True)
    Fe = _ladder_fp16_offsets(X, cand, cdist, 48, metric)
    agree = (Fk == Fe).all(1).float().mean().item()
    assert agree > 0.995, agree
    Ft = B.ladder_prune(X.half().float(), cand, cdist, 48, metric=metric, cuda=False)
    a, b = Fk.long(), Ft.long()
    same = ((a[:, :, None] == b[:, None, :]) & (a[:, :, None] >= 0)).any(2).sum().item()
    edges = same / max(1, int((b >= 0).sum()))
    assert edges > 0.995, edges


@needs_sm80
def test_dp4a_filter_matches_mma():
    """The build ablation's CUDA-core filter computes the same integers."""
    from swann.filtered_gemm import knn_candidates_tc
    X = synthetic(5003, 100, "ip")
    a, _ = knn_candidates_tc(X, 64, "ip", mode="int8")
    b, _ = knn_candidates_tc(X, 64, "ip", dp4a=True)
    assert recall(a, b) >= 0.99999


# ---------------------------------------------------------------- FP8 candidate filter
needs_fp8 = pytest.mark.skipif(not (torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 9)),
                               reason="the FP8 MMA needs sm_89+")


@needs_fp8
@pytest.mark.parametrize("name", ["l2", "ip"])
def test_fp8_candidates_exact_real(name):
    from swann.filtered_gemm import knn_candidates_tc
    X, metric = real(name)
    truth = brute(X, 128, metric)
    for sym in (True, False):
        stats = {}
        idx, dst = knn_candidates_tc(X, 128, metric, mode="fp8", sym=sym, stats=stats)
        r = recall(idx, truth)
        assert r >= 0.9999, (name, sym, r, stats)
        assert bool((dst[:, 1:] >= dst[:, :-1]).all()), "distances not ascending"


@needs_fp8
@pytest.mark.parametrize("sym", [True, False])
@pytest.mark.parametrize("n,d,metric,dtype", [
    (5003, 100, "l2", torch.float32),     # n off the 128-row tile, d off every padding
    (3001, 100, "ip", torch.float16),
    (4099, 2050, "ip", torch.float32),
])
def test_fp8_candidates_exact_odd_shapes(n, d, metric, dtype, sym):
    from swann.filtered_gemm import knn_candidates_tc
    X = synthetic(n, d, metric, dtype)
    idx, _ = knn_candidates_tc(X, 64, metric, mode="fp8", sym=sym)
    assert recall(idx, brute(X, 64, metric)) >= 0.9999


@needs_fp8
@pytest.mark.parametrize("metric", ["ip", "l2"])
@pytest.mark.parametrize("sym", [True, False])
def test_fp8_filter_returns_the_code_scores(metric, sym):
    """The kernel against the definition: every pair above the row's threshold is appended
    once, never the row itself, and its score is the fp64 dot product of the E4M3 codes up
    to fp32 rounding."""
    from swann import filtered_gemm as K
    n = 1000
    st = K._Codes(synthetic(n, 300, metric), metric, "fp8"); st.dp4a = False
    V = st.fp(slice(0, n), torch.float64) * 128
    assert bool(torch.isfinite(V).all())
    S = V @ V.T * st.gf
    if metric == "l2":
        S = 2 * S - st.bias[None, :].double()
    thr = torch.quantile(S, 0.9, dim=1).float()
    tol = 1e-5 * (V.norm(dim=1).max() ** 2 * st.gf).item() * 2
    nt, CAP = -(-n // K.TILE), n
    bufv = torch.empty((n, CAP), device="cuda"); bufi = torch.empty((n, CAP), dtype=torch.int32, device="cuda")
    cnt = torch.zeros(n, dtype=torch.int32, device="cuda")
    E.build_ext().knn_filter(st.Xq, st.Xq, st.bias, st.g, thr, n, n, 0, 0, nt, 1, bufv, bufi, cnt,
                             K._flags(st, sym=sym), torch.empty(0, dtype=torch.int32, device="cuda"))
    got = torch.full((n, n), float("nan"), dtype=torch.float64, device="cuda")
    for i in range(n):
        ids = bufi[i, :cnt[i]].long()
        assert ids.unique().numel() == ids.numel() and not bool((ids == i).any())
        got[i, ids] = bufv[i, :cnt[i]].double()
    have = ~got.isnan(); off = ~torch.eye(n, dtype=torch.bool, device="cuda")
    assert float((got - S)[have].abs().max()) <= tol
    assert bool(have[off & (S > thr[:, None] + tol)].all()), "a pair above the threshold is missing"
    assert not bool(have[S < thr[:, None] - tol].any()), "a pair below the threshold was appended"


@needs_fp8
def test_fp8_repair_and_gemm_fallback():
    """Duplicated rows overflow the survivor buffers; the repair path must still fill every row."""
    from swann.filtered_gemm import knn_candidates_tc
    X = synthetic(12000, 64, "ip"); X[:6000] = X[0].clone()
    s = {}
    idx, dst = knn_candidates_tc(X, 32, "ip", mode="fp8", stats=s)
    assert s["nbad"] > 0 and s["nfallback"] > 0, s
    assert bool(((idx >= 0) & (idx < len(X))).all()) and bool(torch.isfinite(dst).all())
    srt = idx.sort(1).values
    assert not bool((srt[:, 1:] == srt[:, :-1]).any()) and not bool((idx == torch.arange(len(X), device="cuda")[:, None]).any())
    assert recall(idx[6000:], brute(X, 32, "ip")[6000:]) >= 0.9999


@needs_fp8
@pytest.mark.parametrize("metric", ["ip", "l2"])
def test_fp8_gemm_fallback_is_exact(metric):
    from swann import filtered_gemm as K
    n = 3000
    st = K._Codes(synthetic(n, 200, metric), metric, "fp8")
    rows = torch.arange(5, n, 7, device="cuda"); out = torch.full((n, 40), -1, dtype=torch.int32, device="cuda")
    K._gemm_topk(st, rows, 40, out)
    V = st.fp(slice(0, n), torch.float64) * 128
    S = V[rows] @ V.T * st.gf
    if metric == "l2":
        S = 2 * S - st.bias[None, :].double()
    S[torch.arange(len(rows)), rows] = float("-inf")
    assert recall(out[rows], S.topk(40, dim=1).indices) >= 0.9999


@needs_fp8
@pytest.mark.parametrize("metric", ["ip", "l2"])
def test_fp8_graph_matches_int8(metric):
    X = synthetic(6000, 96, metric)
    T = {}
    a = B.build_graph(X, metric=metric, degree=32, mode="int8"); b = B.build_graph(X, metric=metric, degree=32, mode="fp8", timings=T)
    check_graph(b, 6000, 32, 48)
    same = ((a[:, :, None] == b[:, None, :]) & (a[:, :, None] >= 0)).any(2).sum().item()
    assert same / int((a >= 0).sum()) > 0.999 and "knn" in T


def test_filter_mode_is_checked():
    from swann.filtered_gemm import resolve_mode
    with pytest.raises(ValueError):
        resolve_mode("fp4", 128)
    for m in ("int4", "fp8"):
        with pytest.raises(ValueError):
            resolve_mode(m, 128, dp4a=True)
    X = synthetic(3000, 64, "ip")
    with pytest.raises(ValueError):
        B.build_graph(X, degree=32, engine="torch", mode="fp8")
    assert resolve_mode("auto", 128) == "int8"
