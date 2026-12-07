"""Operator-level equivalence: fused vs production two-op path."""
import sys

import torch

SL = "/home/magicdian/vllm033/lib/python3.12/site-packages"
sys.path.insert(0, SL)
from vllm.model_executor.layers.quantization.utils.int8_utils import (  # noqa: E402
    per_token_quant_int8,
    silu_and_mul_per_token_quant_int8,
)
from vllm.model_executor.layers.fused_moe.utils import (  # noqa: E402
    moe_kernel_quantize_input,
)


def ref_pair(x):
    rows, n2 = x.shape
    d = n2 // 2
    y = torch.empty((rows, d), dtype=x.dtype, device=x.device)
    torch.ops._C.silu_and_mul(y, x)
    yq, sc = per_token_quant_int8(y)
    return yq, sc


def ref_prod(x):
    rows, n2 = x.shape
    d = n2 // 2
    y = torch.empty((rows, d), dtype=x.dtype, device=x.device)
    torch.ops._C.silu_and_mul(y, x)
    return moe_kernel_quantize_input(
        y, None, torch.int8, True, None
    )


def check(name, x):
    rq, rs = ref_pair(x)
    fq, fs = silu_and_mul_per_token_quant_int8(x)
    pq, ps = ref_prod(x)
    dq = (rq.to(torch.int16) - fq.to(torch.int16)).abs()
    dpro = (pq.to(torch.int16) - fq.to(torch.int16)).abs()
    print(
        f"{name:28s} shape={tuple(x.shape)} dtype={x.dtype} "
        f"int8(max={int(dq.max())},n={int((dq>0).sum())}) "
        f"prod(max={int(dpro.max())},n={int((dpro>0).sum())}) "
        f"scale(max={float((rs-fs).abs().max()):.0e}) "
        f"finite={bool(torch.isfinite(fs).all())}"
    )


def main():
    torch.manual_seed(0)
    cases = [
        ("real-shape randn*3", (59136, 1024), 3.0),
        ("real-shape randn*0.01", (59136, 1024), 0.01),
        ("real-shape randn*30", (59136, 1024), 30.0),
        ("tail rows", (7392, 1024), 3.0),
        ("tail rows 2112", (2112, 1024), 3.0),
        ("tail rows 980", (980, 1024), 3.0),
        ("single row", (1, 1024), 3.0),
        ("three rows", (3, 1024), 3.0),
        ("d=256", (1000, 512), 3.0),
    ]
    for name, shape, scale in cases:
        x = (torch.randn(*shape, device="cuda") * scale).to(torch.bfloat16)
        check(name, x)
    # pathological: all zeros -> absmax clamp
    check("zeros", torch.zeros((64, 1024), device="cuda", dtype=torch.bfloat16))
    # exactly -inf in gate: silu -> nan? compare behaviour
    x = torch.randn(64, 1024, device="cuda").to(torch.bfloat16)
    x[:, :8] = -65000.0
    x[:, 512:520] = 65000.0
    check("extreme", x)


if __name__ == "__main__":
    main()
