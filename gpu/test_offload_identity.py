"""Offloaded variants (residual planes / exact copies in pinned host memory) must give bit-identical attention outputs to
their on-GPU twins: the offload changes where bytes live, not the arithmetic. Exit 1 on any difference."""
import os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gpu.foveakv_gpu import make, ext, D, G
torch.manual_seed(0); ext()
Hkv, T = 4, 3000
K = torch.randn(T + 64, Hkv, D, device="cuda"); V = torch.randn_like(K); K[..., :4] *= 8
bad = 0
for a, b in (("dyn5", "dyn5-off"), ("dyn5-2stage", "dyn5-2stage-off"), ("specache5", "specache5-off"),
             ("specache5-eqtraffic", "specache5-eqtraffic-off")):
    ca, cb = make(a, Hkv, T + 64), make(b, Hkv, T + 64)
    ca.prefill(K[:T], V[:T]); cb.prefill(K[:T], V[:T])
    diff = 0.0
    for t in range(T, T + 40):
        ca.append(K[t:t + 1], V[t:t + 1]); cb.append(K[t:t + 1], V[t:t + 1])
        q = torch.randn(Hkv * G, D, device="cuda")
        diff = max(diff, float((ca.attend(q) - cb.attend(q)).abs().max()))
    bad += diff != 0
    print(f"{'OK  ' if diff == 0 else 'FAIL'} D={D} G={G} {a} vs {b}: max abs diff {diff:.3e}", flush=True)
print("OFFLOAD_IDENTITY", "PASS" if bad == 0 else f"FAIL {bad}")
sys.exit(1 if bad else 0)
