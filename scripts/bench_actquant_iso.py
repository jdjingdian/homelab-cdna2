#!/usr/bin/env python3
"""Isolate what limits the fused actquant kernel."""
import torch
import triton
import triton.language as tl
from vllm.model_executor.layers.quantization.utils.int8_utils import round_int8


@triton.jit
def k_copy_int8(x_ptr, xq_ptr, D, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    base = x_ptr + row * (2 * D)
    x1 = tl.load(base + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(xq_ptr + row * D + cols, x1.to(tl.int8), mask=mask)


@triton.jit
def k_read_only(x_ptr, out_ptr, D, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    base = x_ptr + row * (2 * D)
    x1 = tl.load(base + cols, mask=mask, other=0.0).to(tl.float32)
    x2 = tl.load(base + D + cols, mask=mask, other=0.0).to(tl.float32)
    acc = tl.sum(x1 * x2)
    tl.store(out_ptr + row, acc)


@triton.jit
def k_math_bf16out(x_ptr, xq_ptr, scale_ptr, D, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    base = x_ptr + row * (2 * D)
    x1 = tl.load(base + cols, mask=mask, other=0.0).to(tl.float32)
    x2 = tl.load(base + D + cols, mask=mask, other=0.0).to(tl.float32)
    act = (x1 / (1.0 + tl.exp(-x1))).to(tl.bfloat16).to(tl.float32)
    y = (act * x2).to(tl.bfloat16).to(tl.float32)
    absmax = tl.maximum(tl.max(tl.abs(y)), 1e-10)
    scale = absmax / 127
    tl.store(xq_ptr + row * D + cols, (y * (127.0 / absmax)).to(tl.bfloat16), mask=mask)
    tl.store(scale_ptr + row, scale)


@triton.jit
def k_no_round(x_ptr, xq_ptr, scale_ptr, D, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    base = x_ptr + row * (2 * D)
    x1 = tl.load(base + cols, mask=mask, other=0.0).to(tl.float32)
    x2 = tl.load(base + D + cols, mask=mask, other=0.0).to(tl.float32)
    act = (x1 / (1.0 + tl.exp(-x1))).to(tl.bfloat16).to(tl.float32)
    y = (act * x2).to(tl.bfloat16).to(tl.float32)
    absmax = tl.maximum(tl.max(tl.abs(y)), 1e-10)
    scale = absmax / 127
    tl.store(xq_ptr + row * D + cols, (y * (127.0 / absmax)).to(tl.int8), mask=mask)
    tl.store(scale_ptr + row, scale)


@triton.jit
def k_full_pack2(x_ptr, xq_ptr, scale_ptr, D, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    base = x_ptr + row * (2 * D)
    x1 = tl.load(base + cols, mask=mask, other=0.0).to(tl.float32)
    x2 = tl.load(base + D + cols, mask=mask, other=0.0).to(tl.float32)
    act = (x1 / (1.0 + tl.exp(-x1))).to(tl.bfloat16).to(tl.float32)
    y = (act * x2).to(tl.bfloat16).to(tl.float32)
    absmax = tl.maximum(tl.max(tl.abs(y)), 1e-10)
    scale = absmax / 127
    yq = round_int8(y * (127.0 / absmax))
    tl.store(xq_ptr + row * D + cols, yq, mask=mask)
    tl.store(scale_ptr + row, scale)


def timeit(fn, iters=200, warmup=20):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(iters):
        fn()
    e1.record(); torch.cuda.synchronize()
    return e0.elapsed_time(e1) / iters


def main():
    torch.manual_seed(0)
    rows, D = 59136, 512
    x = (torch.randn(rows, 2 * D, device="cuda", dtype=torch.float32) * 0.1).to(torch.bfloat16)
    xq = torch.empty(rows, D, device="cuda", dtype=torch.int8)
    o = torch.empty(rows, device="cuda", dtype=torch.float32)
    sc = torch.empty(rows, device="cuda", dtype=torch.float32)
    rd = rows * 2 * D * 2
    for name, fn, nbytes in (
        ("read-only (2 streams)", lambda: k_read_only[(rows,)](x, o, D, BLOCK=D, num_warps=1), rd),
        ("copy 1 stream -> int8", lambda: k_copy_int8[(rows,)](x, xq, D, BLOCK=D, num_warps=1), rows * D * 2 + rows * D),
        ("math, bf16 out", lambda: k_math_bf16out[(rows,)](x, xq, sc, D, BLOCK=D, num_warps=1), rows * 2 * D * 2 + rows * D * 2),
        ("math, int8 truncate", lambda: k_no_round[(rows,)](x, xq, sc, D, BLOCK=D, num_warps=1), rd + rows * D),
        ("full w/ round_int8", lambda: k_full_pack2[(rows,)](x, xq, sc, D, BLOCK=D, num_warps=1), rd + rows * D),
    ):
        t = timeit(fn)
        print(f"{name:28s}: {t*1e3:7.1f} us  {nbytes/(t*1e-3)/1e9:6.0f} GB/s")


if __name__ == "__main__":
    main()
