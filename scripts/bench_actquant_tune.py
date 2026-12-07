#!/usr/bin/env python3
"""Tune the #17 fused silu_and_mul+int8-quant kernel (bit-exact variants).

Real shape: x [59136, 1024] bf16 (rows=7392*8, d=512).
Also tune upstream per_token_quant_int8 for [7392, 2048].
"""
import torch
import triton
import triton.language as tl

from vllm.model_executor.layers.quantization.utils.int8_utils import (
    per_token_quant_int8,
    round_int8,
)


@triton.jit
def k_fused(x_ptr, xq_ptr, scale_ptr, D, BLOCK_M: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    base = x_ptr + rows[:, None].to(tl.int64) * (2 * D)
    x1 = tl.load(base + cols[None, :], mask=mask[None, :], other=0.0).to(tl.float32)
    x2 = tl.load(base + D + cols[None, :], mask=mask[None, :], other=0.0).to(tl.float32)
    act = (x1 / (1.0 + tl.exp(-x1))).to(tl.bfloat16).to(tl.float32)
    y = (act * x2).to(tl.bfloat16).to(tl.float32)
    absmax = tl.maximum(tl.max(tl.abs(y), axis=1), 1e-10)
    scale = absmax / 127
    yq = round_int8(y * (127.0 / absmax)[:, None])
    tl.store(xq_ptr + rows[:, None] * D + cols[None, :], yq, mask=mask[None, :])
    tl.store(scale_ptr + rows, scale)


def fused(x, BM=1, warps=1):
    rows, n2 = x.shape
    d = n2 // 2
    xq = torch.empty((rows, d), device=x.device, dtype=torch.int8)
    scales = torch.empty((rows, 1), device=x.device, dtype=torch.float32)
    BLOCK = triton.next_power_of_2(d)
    k_fused[(triton.cdiv(rows, BM),)](x, xq, scales, d, BLOCK_M=BM, BLOCK=BLOCK,
                                      num_warps=warps, num_stages=1)
    return xq, scales


def ref(x):
    y = torch.empty((x.shape[0], x.shape[1] // 2), dtype=x.dtype, device=x.device)
    torch.ops._C.silu_and_mul(y, x)
    return per_token_quant_int8(y)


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
    rows, n2 = 59136, 1024
    x = (torch.randn(rows, n2, device="cuda", dtype=torch.float32) * 0.1).to(torch.bfloat16)
    x = x * (torch.randn(rows, 1, device="cuda").abs() + 0.1).to(torch.bfloat16)
    rq, rs = ref(x)
    print("== fused variants (bit-exact check + time) ==")
    best = None
    for BM in (1, 2, 4, 8):
        for w in (1, 2, 4, 8):
            try:
                t = timeit(lambda: fused(x, BM, w))
                q, s = fused(x, BM, w)
                torch.cuda.synchronize()
                neq = int((q.to(torch.int16) - rq.to(torch.int16)).abs().max())
                ds = float((s - rs).abs().max())
                gbs = (rows * n2 * 2 + rows * (n2 // 2)) / (t * 1e-3) / 1e9
                print(f"  BM={BM} w={w}: {t*1e3:7.1f} us  {gbs:6.0f} GB/s  int8max={neq} scl={ds:.2e}")
                if neq == 0 and ds == 0 and (best is None or t < best[0]):
                    best = (t, BM, w)
            except Exception as e:
                print(f"  BM={BM} w={w}: FAIL {type(e).__name__} {str(e)[:60]}")
    print("BEST", best)

    # a1 quant: upstream per_token_quant_int8 on [7392, 2048]
    print("== a1 quant upstream timing ==")
    x1 = (torch.randn(7392, 2048, device="cuda", dtype=torch.float32) * 0.1).to(torch.bfloat16)
    t = timeit(lambda: per_token_quant_int8(x1))
    mb = (7392 * 2048 * 2 + 7392 * 2048) / (t * 1e-3) / 1e9
    print(f"  per_token_quant_int8 [7392,2048]: {t*1e3:.1f} us  {mb:.0f} GB/s")


if __name__ == "__main__":
    main()
