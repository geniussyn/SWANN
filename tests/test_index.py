"""The public API end to end, and the engines that must agree to the bit."""
import numpy as np
import pytest
import torch

import swann

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(1)
    c = rng.standard_normal((300, 512), dtype=np.float32)
    X = c[rng.integers(0, 300, 30_000)] + 1.0 * rng.standard_normal((30_000, 512), dtype=np.float32)
    Q = c[rng.integers(0, 300, 300)] + 1.0 * rng.standard_normal((300, 512), dtype=np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True); Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    Xg, Qg = torch.from_numpy(X).cuda(), torch.from_numpy(Q).cuda()
    gt = torch.topk(Qg @ Xg.T, 10, dim=1).indices.cpu().numpy()
    G = swann.build_graph(Xg, metric="ip", degree=32, candidates=64)
    return X, Q, gt, G


def recall(ids, gt):
    return np.mean([len(set(a) & set(b)) / gt.shape[1] for a, b in zip(ids, gt)])


@pytest.mark.parametrize("storage", ["fp16", "fp32", "4bit"])
def test_index_recall(data, storage):
    X, Q, gt, G = data
    index = swann.Index(X, G, metric="ip", storage=storage)
    ids, dist = index.search(Q, k=10, branches=16, stop_eps=0.1)
    assert ids.shape == (len(Q), 10) and np.all(np.diff(dist, axis=1) >= -1e-5)
    assert recall(ids, gt) > 0.95, (storage, recall(ids, gt))


def test_code_engines_agree(data):
    """Binary MMA and CUDA-core popc compute the same integers (fp16 filter)."""
    X, Q, gt, G = data
    index = swann.Index(X, G, metric="ip", storage="fp16")
    out = []
    for eng in ["mma", "popc"]:
        swann.code_engine(eng)
        Qg = torch.from_numpy(Q).cuda()
        ent = swann.select_a.select_nearest(Qg, index._cat, 8, metric=index._m)
        seeds = index.catalogue[ent].to(torch.int32)
        out.append(swann.engine.search(index._X, index.G, Qg, seeds, k=10, L=12, B=64, team_size=16,
                                       stop_eps=0.05, deg=index.deg, codes=(*index._codes, 0.02, 0.0)))
    swann.code_engine("auto")
    assert torch.equal(out[0][0], out[1][0]) and torch.equal(out[0][1], out[1][1])


def test_tensor_core_modes_agree(data):
    """int4 and int8 MMA forms give the same 4-bit distances; the CUDA-core path
    differs only by the query's rounding (fp16 copy vs 12-bit)."""
    X, Q, gt, G = data
    index = swann.Index(X, G, metric="ip", storage="4bit")
    major = torch.cuda.get_device_capability()[0]
    modes = ["off"] + (["int4", "int8"] if major >= 8 else [])
    res = {}
    for m in modes:
        swann.tensor_cores(m)
        res[m] = index.search(Q, k=10, branches=1, stop_eps=0.05, rescore=0)
    swann.tensor_cores("auto")
    if "int8" in res:
        np.testing.assert_array_equal(res["int4"][0], res["int8"][0])
        np.testing.assert_allclose(res["int4"][1], res["int8"][1], atol=1e-6)
        assert np.mean(res["int8"][0] == res["off"][0]) > 0.97


def test_save_load(data, tmp_path):
    X, Q, gt, G = data
    a = swann.Index(X, G, metric="ip", storage="fp16")
    a.save(tmp_path / "idx")
    b = swann.Index.load(tmp_path / "idx", X)
    ia, _ = a.search(Q[:50], k=10, branches=4)
    ib, _ = b.search(Q[:50], k=10, branches=4)
    assert recall(ia, ib) > 0.99
