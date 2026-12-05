"""The Index API end to end on a small clustered corpus: recall of every format,
scoring mode and claim mode, SynQ on int8 MMAs, with __dp4a and on FP16 MMAs
returning the same lists, duplicate-free branch lists, L2 corpora through the
inner-product lift, and save/load.

Run: pytest tests/test_index.py
"""
import numpy as np
import pytest
import torch

import swann

pytestmark = pytest.mark.skipif(not (torch.cuda.is_available()
                                     and torch.cuda.get_device_capability() >= (8, 0)),
                                reason="needs an sm_80+ CUDA device")
K = 10


def corpus(n=20000, d=256, nq=500, metric="ip", seed=0):
    rng = np.random.default_rng(seed)
    cent = rng.standard_normal((200, d), dtype=np.float32)
    X = cent[rng.integers(0, 200, n)] + 0.6 * rng.standard_normal((n, d), dtype=np.float32)
    Q = cent[rng.integers(0, 200, nq)] + 0.6 * rng.standard_normal((nq, d), dtype=np.float32)
    if metric == "ip":
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        Q /= np.linalg.norm(Q, axis=1, keepdims=True)
        truth = np.argsort(-(Q @ X.T), axis=1)[:, :K]
    else:
        d2 = (Q * Q).sum(1)[:, None] - 2 * Q @ X.T + (X * X).sum(1)[None]
        truth = np.argsort(d2, axis=1)[:, :K]
    return X, Q, truth


def recall(ids, truth):
    return np.mean([len(set(a) & set(b)) / K for a, b in zip(ids, truth)])


@pytest.fixture(scope="module")
def ip_index():
    X, Q, truth = corpus()
    return swann.Index.build(X, metric="ip", formats=("4bit", "fp16", "fp32")), Q, truth


@pytest.mark.parametrize("fmt,scoring", [("4bit", "mma"), ("4bit", "dp4a"), ("4bit", "float"),
                                         ("fp16", "mma"), ("fp32", "mma")])
def test_recall(ip_index, fmt, scoring):
    index, Q, truth = ip_index
    ids, dist = index.search(Q, k=K, branches=8, queue=32, stop_eps=0.1, format=fmt, scoring=scoring)
    assert ids.shape == (len(Q), K) and dist.shape == (len(Q), K)
    assert recall(ids, truth) > 0.95


def test_dp4a_is_bitwise_mma(ip_index):
    """SynQ computes the same integers on Tensor Cores and with __dp4a. One branch
    per query, so no claim races between branches can reorder the work."""
    index, Q, _ = ip_index
    a, _ = index.search(Q, k=K, branches=1, queue=16, scoring="mma", rerank=0)
    b, _ = index.search(Q, k=K, branches=1, queue=16, scoring="dp4a", rerank=0)
    assert np.array_equal(a, b)


def test_fp16mma_is_bitwise_mma(ip_index):
    """SynQ on FP16 MMAs (fp32 accumulation of exact 2^-24 multiples) returns the
    integer counts of the int8 MMAs."""
    index, Q, _ = ip_index
    a, _ = index.search(Q, k=K, branches=1, queue=16, scoring="mma", rerank=0)
    b, _ = index.search(Q, k=K, branches=1, queue=16, scoring="fp16mma", rerank=0)
    assert np.array_equal(a, b)


@pytest.mark.parametrize("claim", ["evaluation", "expansion"])
@pytest.mark.parametrize("batch", [1, 10, 500])
def test_claim_modes(ip_index, claim, batch):
    index, Q, truth = ip_index
    ids = np.concatenate([index.search(Q[s:s + batch], k=K, branches=8, queue=32, stop_eps=0.1,
                                       claim=claim)[0] for s in range(0, 100 if batch < 500 else len(Q), batch)])
    assert recall(ids, truth[:len(ids)]) > 0.95
    assert all(len(set(r[r >= 0])) == len(r[r >= 0]) for r in ids)


def test_claim_auto():
    assert swann.index.claim_mode("auto", 1) == "expansion"
    assert swann.index.claim_mode("auto", swann.index.AUTO_EXPANSION_MAX_BATCH) == "expansion"
    assert swann.index.claim_mode("auto", swann.index.AUTO_EXPANSION_MAX_BATCH + 1) == "evaluation"
    assert swann.index.claim_mode("evaluation", 1) == "evaluation"


@pytest.mark.parametrize("claim", ["evaluation", "expansion"])
def test_branch_lists_are_duplicate_free(ip_index, claim):
    """No branch keeps a node twice: with the visited table elided (claims at
    evaluation) a node queued after a failed claim probe is checked against the
    list; with claims at expansion each branch has its own visited table."""
    index, Q, _ = ip_index
    E = swann.engine
    t = index.codes
    Qt = torch.from_numpy(Q[:64]).cuda().contiguous()
    ent = swann.seeds.select_nearest(Qt, index.pool_vectors, 16, metric=E.METRIC_IP)
    seeds = index.pool[ent].to(torch.int32)
    E.set_scoring("mma")
    Qr = E.rotate_queries(index.lift_queries(Qt), t["rot"])
    _, _, st = E.search(t["codes"], index.G, Qr, seeds, k=K, L=32, B=64, metric=E.METRIC_IP, stop_eps=-1,
                        shared_cache=True, shared_bound=True, exclusive=True, elide_visited=True,
                        deg=index.deg, xscale=t["scale"], xbits=4, claim=claim)
    ids = st.ids.cpu().numpy().reshape(-1, st.ids.shape[-1])
    assert all(len(set(r[r >= 0])) == len(r[r >= 0]) for r in ids)


def test_l2_corpus():
    X, Q, truth = corpus(metric="l2")
    index = swann.Index.build(X, metric="l2")
    ids, _ = index.search(Q, k=K, branches=8, queue=32, stop_eps=0.1)
    assert recall(ids, truth) > 0.95


def test_save_load(ip_index, tmp_path):
    index, Q, _ = ip_index
    index.save(tmp_path)
    X, _, _ = corpus()
    again = swann.Index.load(tmp_path, X)
    a, _ = index.search(Q, k=K, branches=1)
    b, _ = again.search(Q, k=K, branches=1)
    assert np.array_equal(a, b)
