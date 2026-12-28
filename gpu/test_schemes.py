"""Every cache scheme's CUDA attend() vs its own fp32 dequantized reference, at the head size of this process
(FOVEAKV_HEAD_DIM=128 or 256) and GQA group (FOVEAKV_GQA_GROUP=4..8; G > 4 exercises the padded-group kernels).
Usage: FOVEAKV_HEAD_DIM=128 FOVEAKV_GQA_GROUP=6 python gpu/test_schemes.py"""
import os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gpu.foveakv_gpu import make, ext, D, G

torch.manual_seed(0)
ext()
Hkv, T = 4, 3000
chan = torch.ones(D, device="cuda"); chan[:4] = 8.0                       # a few outlier channels, as in real keys
K = (torch.randn(T + 40, Hkv, D, device="cuda") * chan + 0.5).to(torch.bfloat16)
V = torch.randn(T + 40, Hkv, D, device="cuda").to(torch.bfloat16)
schemes = sys.argv[1:] or ["bf16", "bf16-kernel", "tq4", "gs4", "kivi2", "kivi4", "dyn5", "specache5", "specache5-eqtraffic",
                           "quest5", "kivi2-g128"]
bad = 0
cases = [(sc, T) for sc in schemes] + [(sc, t0) for sc in schemes if sc.startswith(("kivi", "specache", "tq", "quest"))
                                         for t0 in (20, 50, 100)]   # n < R, n crossing R, short caches
for sc, T in cases:
    c = make(sc, Hkv, T + 64)
    c.prefill(K[:T], V[:T])
    errs = []
    for t in range(T, T + 40):
        c.append(K[t:t + 1], V[t:t + 1])
        if t % 8 == 0 or t == T + 39:
            q = torch.randn(Hkv * G, D, device="cuda")
            o, r = c.attend(q), c.reference(q)
            errs.append(float((o - r).abs().max() / r.abs().max()))
    e = max(errs)
    ok = e < 2e-2 if sc.startswith("bf16") else e < 2e-3
    bad += not ok
    extra = f" gain_clipped={c.gain_clipped}" if hasattr(c, "gain_clipped") else ""
    print(f"D={D} T={T:5d} {sc:22s} max rel err {e:.2e} bits {c.read_bits():.3f} {'OK' if ok else 'FAIL'}{extra}", flush=True)
sys.exit(bad)
