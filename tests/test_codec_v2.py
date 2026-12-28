"""Codec v2 invariants of gpu/foveakv_gpu.py that need no kernels (CPU): the exact regions through prefill and appends,
the fixed log gain grid, and the global-mean ablation's prefill statistics. The CUDA checks are gpu/test_*.py."""
import os
import sys

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gpu.foveakv_gpu import BLK, D, G, W, make  # noqa: E402

HKV = 2


def _kv(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, HKV, D, generator=g).to(torch.bfloat16), torch.randn(n, HKV, D, generator=g).to(torch.bfloat16)


@pytest.mark.parametrize("t0", [50, 200, 256, 257, 700])
def test_exact_regions_are_first_block_and_window(t0):
    K, V = _kv(t0 + 140)
    c = make("dyn5", HKV, t0 + 256, device="cpu")
    c.prefill(K[:t0], V[:t0])
    for t in range(t0, t0 + 140):
        n = c.n
        w0 = max(0, n - W)
        kt, vt = c.tail()
        assert c.comp_range() == (BLK, max(BLK, n - W))
        assert torch.equal(kt, torch.cat([K[:min(BLK, w0)], K[w0:n]]))
        assert torch.equal(vt, torch.cat([V[:min(BLK, w0)], V[w0:n]]))
        c.append(K[t:t + 1], V[t:t + 1])


def test_fixed_gain_grid_does_not_depend_on_the_prefill():
    (K, V), (K2, V2) = _kv(600), _kv(600, seed=1)
    a, b = make("dyn5", HKV, 700, device="cpu"), make("dyn5", HKV, 700, device="cpu")
    a.prefill(K, V)
    b.prefill(K2 * 8, V2 * 8)
    assert a.gain_mode == "fixed10" and a.gain_clipped == 0
    assert torch.equal(a.glut["k"], b.glut["k"]) and a.glut_stride == 0


@pytest.mark.parametrize("name", ["dyn5", "dyn5-gmean"])
def test_reference_runs_on_cpu(name):
    K, V = _kv(900)
    c = make(name, HKV, 1000, device="cpu")
    c.prefill(K[:600], V[:600])
    for t in range(600, 900):
        c.append(K[t:t + 1], V[t:t + 1])
    out = c.reference(torch.randn(HKV * G, D, generator=torch.Generator().manual_seed(2)))
    assert out.shape == (HKV * G, D) and torch.isfinite(out).all()
