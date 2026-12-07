"""Microbench v2: bit-exact fused silu_and_mul + per-token int8 quant.

Silu must be rounded to bf16 BEFORE the multiply (matches _C::silu_and_mul).
Long warmup so the GPU reaches boost clocks.
"""
import sys
import time

import torch
import triton
import triton.language as tl

SL = "/home/magicdian/vllm033/lib/python3.12/site-packages"
sys.path.insert(0, SL)
from vllm.model_executor.layers.quantization.utils.int8_utils import (  # noqa: E402
    per_token_quant_int8,
)


@triton.jit
def round_int8(x):
    return tl.extra.hip.libdevice.round(x).to(tl.int8)


@triton.jit
def _fused_kernel(
    x_ptr, xq_ptr, scale_ptr, D: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    base = x_ptr + row * (2 * D)
    g = tl.load(base + cols, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(base + D + cols, mask=mask, other=0.0).to(tl.float32)
    s = (g / (1.0 + tl.exp(-g))).to(tl.bfloat16).to(tl.float32)
    y = (s * u).to(tl.bfloat16).to(tl.float32)
    absmax = tl.maximum(tl.max(tl.abs(y)), 1e-10)
    scale = absmax / 127
    q = round_int8(y * (127.0 / absmax))
    tl.store(xq_ptr + row * D + cols, q, mask=mask)
    tl.store(scale_ptr + row, scale)


@triton.jit
def _act_kernel(x_ptr, y_ptr, D: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    base = x_ptr + row * (2 * D)
    g = tl.load(base + cols, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(base + D + cols, mask=mask, other=0.0).to(tl.float32)
    s = (g / (1.0 + tl.exp(-g))).to(tl.bfloat16).to(tl.float32)
    y = (s * u).to(tl.bfloat16)
    tl.store(y_ptr + row * D + cols, y, mask=mask)


def fused(x, warps=None):
    rows, n2 = x.shape
    d = n2 // 2
    yq = torch.empty((rows, d), device=x.device, dtype=torch.int8)
    sc = torch.empty((rows, 1), device=x.device, dtype=torch.float32)
    BLOCK = triton.next_power_of_2(d)
    nw = warps or min(max(BLOCK // 256, 1), 8)
    _fused_kernel[(rows,)](x, yq, sc, D=d, BLOCK=BLOCK, num_warps=nw, num_stages=1)
    return yq, sc


def act_triton(x):
    rows, n2 = x.shape
    d = n2 // 2
    y = torch.empty((rows, d), device=x.device, dtype=torch.bfloat16)
    BLOCK = triton.next_power_of_2(d)
    _act_kernel[(rows,)](x, y, D=d, BLOCK=BLOCK,
                         num_warps=min(max(BLOCK // 256, 1), 8), num_stages=1)
    return y


def ref(x):
    rows, n2 = x.shape
    d = n2 // 2
    y = torch.empty((rows, d), dtype=x.dtype, device=x.device)
    torch.ops._C.silu_and_mul(y, x)
    yq, sc = per_token_quant_int8(y)
    return yq, sc


def bench(fn, iters):
    for _ in range(50):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e3


def main():
    torch.manual_seed(0)
    rows, d = 59136, 512
    x = torch.randn(rows, 2 * d, device="cuda", dtype=torch.bfloat16) * 3.0
    yq_r, sc_r = ref(x)
    yq_f, sc_f = fused(x)
    dq = (yq_r.to(torch.int16) - yq_f.to(torch.int16)).abs()
    print("bit-exact check: int8 maxdiff =", int(dq.max()),
          " n_diff =", int((dq > 0).sum()), " scale maxdiff =",
          float((sc_r - sc_f).abs().max()))
    y_act = act_triton(x)
    y_ref = torch.empty((rows, d), device="cuda", dtype=torch.bfloat16)
    torch.ops._C.silu_and_mul(y_ref, x)
    print("activation maxulp/int8-bit-diff:", int((y_act.view(torch.int16) != y_ref.view(torch.int16)).sum()))
    iters = 1500
    for name, fn in [
        ("act_C", lambda: torch.ops._C.silu_and_mul(y_ref, x)),
        ("act_triton", lambda: act_triton(x)),
        ("quant", lambda: per_token_quant_int8(y_ref)),
        ("ref_pair", lambda: ref(x)),
        ("fused w1", lambda: fused(x, 1)),
        ("fused w2", lambda: fused(x, 2)),
        ("fused w4", lambda: fused(x, 4)),
    ]:
        t = bench(fn, iters)
        bank = (2 * rows * d * 2 + rows * d) / 1e6  # MB touched by pair-act+quant
        print(f"{name:12s} {t:7.3f} ms")
    # per-op bytes for clarity
    print("act bytes MB", (rows*d*2*2 + rows*d*2)/1e6, "quant bytes MB", (rows*d*2 + rows*d)/1e6)


if __name__ == "__main__":
    main()
