#!/usr/bin/env python3
"""Bench + bit-exact verify a Triton moe_sum vs vllm._moe_C::moe_sum.

Real shape: input [M, top_k, hidden] bf16, output [M, hidden] bf16.
"""
import os
import torch
import triton
import triton.language as tl

import vllm._custom_ops as ops


@triton.jit
def _moe_sum_kernel(
    inp_ptr,
    out_ptr,
    n_rows,
    hidden,
    top_k: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = rows < n_rows
    n_mask = cols < hidden
    mask = m_mask[:, None] & n_mask[None, :]
    base = inp_ptr + rows[:, None] * (top_k * hidden) + cols[None, :]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in tl.static_range(top_k):
        x = tl.load(base + k * hidden, mask=mask, other=0.0)
        acc += x.to(tl.float32)
    tl.store(out_ptr + rows[:, None] * hidden + cols[None, :], acc.to(tl.bfloat16), mask=mask)


def triton_moe_sum(inp, out, BLOCK_M=1, BLOCK_N=2048, warps=8):
    M, top_k, hidden = inp.shape
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(hidden, BLOCK_N))
    _moe_sum_kernel[grid](
        inp, out, M, hidden, top_k=top_k, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        num_warps=warps,
    )
    return out


def ref(inp, out):
    ops.moe_sum(inp, out)
    return out


def timeit(fn, iters=200, warmup=20):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(iters):
        fn()
    ev1.record()
    torch.cuda.synchronize()
    return ev0.elapsed_time(ev1) / iters


def main():
    torch.manual_seed(0)
    shapes = [(7392, 8, 2048), (2112, 8, 2048), (980, 8, 2048), (3, 8, 2048), (1, 8, 2048)]
    print("== bit-exactness ==")
    ok_all = True
    for M, K, H in shapes:
        for scale in (0.01, 1.0, 30.0):
            inp = (torch.randn(M, K, H, device="cuda", dtype=torch.float32) * scale).to(torch.bfloat16)
            o_ref = torch.empty(M, H, device="cuda", dtype=torch.bfloat16)
            o_tri = torch.empty(M, H, device="cuda", dtype=torch.bfloat16)
            ref(inp, o_ref)
            triton_moe_sum(inp, o_tri)
            torch.cuda.synchronize()
            diff = (o_ref.float() - o_tri.float()).abs().max().item()
            neq = (o_ref != o_tri).sum().item()
            ok_all &= (neq == 0)
            print(f"  M={M} scale={scale}: maxabs={diff:.3e} neq={neq}")
    # extremes
    inp = torch.zeros(7392, 8, 2048, device="cuda", dtype=torch.bfloat16)
    o_ref = torch.empty(7392, 2048, device="cuda", dtype=torch.bfloat16)
    o_tri = torch.empty(7392, 2048, device="cuda", dtype=torch.bfloat16)
    ref(inp, o_ref); triton_moe_sum(inp, o_tri)
    print("  zeros neq:", (o_ref != o_tri).sum().item())
    inp = torch.full((100, 8, 2048), 65000.0, device="cuda", dtype=torch.bfloat16)
    o_ref = torch.empty(100, 2048, device="cuda", dtype=torch.bfloat16)
    o_tri = torch.empty(100, 2048, device="cuda", dtype=torch.bfloat16)
    ref(inp, o_ref); triton_moe_sum(inp, o_tri)
    print("  +65000 neq:", (o_ref != o_tri).sum().item())

    print("== speed (M=7392, top_k=8, H=2048) ==")
    M, K, H = 7392, 8, 2048
    inp = (torch.randn(M, K, H, device="cuda", dtype=torch.float32) * 0.1).to(torch.bfloat16)
    out = torch.empty(M, H, device="cuda", dtype=torch.bfloat16)
    t_ref = timeit(lambda: ref(inp, out))
    print(f"  C++ ops.moe_sum        : {t_ref*1e3:.1f} us  ({M*K*H*2/M/1e9:.0f})")
    best = None
    for BM in (1, 2, 4, 8):
        for BN in (512, 1024, 2048):
            for w in (4, 8):
                try:
                    t = timeit(lambda: triton_moe_sum(inp, out, BM, BN, w))
                except Exception as e:
                    print(f"  BM={BM} BN={BN} w={w}: {type(e).__name__}")
                    continue
                print(f"  Triton BM={BM} BN={BN} w={w}: {t*1e3:.1f} us")
                if best is None or t < best[0]:
                    best = (t, BM, BN, w)
    print(f"  BEST {best[1:]} {best[0]*1e3:.1f} us  speedup {t_ref/best[0]:.3f}x")
    print("ALL_BITEXACT", ok_all)


if __name__ == "__main__":
    main()
