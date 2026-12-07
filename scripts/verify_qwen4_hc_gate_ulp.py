import os
import torch

from vllm.models.qwen4_exp.amd.ops.hc import _hc_gate_mix

HC, H = 4, 2048
DIM = HC * H


def true_ulp(a, b):
    """max |b-a| expressed in units of ulp(a) (bf16, 8 mantissa bits)."""
    af = a.float()
    bf = b.float()
    exp = torch.floor(torch.log2(torch.clamp(af.abs(), min=1e-38)))
    ulp = torch.pow(2.0, exp - 7.0)  # bf16: 7 fraction bits + implicit -> 2^-8 rel
    d = (bf - af).abs() / ulp
    d = torch.where(af == 0, torch.zeros_like(d), d)
    return d


for M in (64, 256, 976, 2112, 7392):
    torch.manual_seed(M)
    x = torch.randn(M, DIM, device="cuda", dtype=torch.bfloat16)
    gate = torch.randn(M, DIM, device="cuda", dtype=torch.bfloat16)
    os.environ["QWEN4_HC_FAST"] = "0"
    g0 = _hc_gate_mix(x, gate, HC)
    os.environ["QWEN4_HC_FAST"] = "1"
    g1 = _hc_gate_mix(x, gate, HC)
    d = true_ulp(g0, g1)
    n1 = int((d > 0).sum())
    n2 = int((d > 1.0).sum())
    print(f"M={M}: max_ulp={float(d.max()):.3f} ndiff={n1}/{d.numel()} "
          f"n_gt_1ulp={n2} maxabs={float((g1.float()-g0.float()).abs().max()):.3e}")
    del x, gate, g0, g1
    torch.cuda.empty_cache()
