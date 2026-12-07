#!/usr/bin/env python3
"""Sweep FLA GDN kernel tiles directly (bypassing autotune) on real shapes.

Covers chunk_fwd_o (BK/BV), recompute_w_u (BK/BV), chunk_gated_delta_rule_fwd_h
(BV/warps) with warps/stages variations.
"""
import itertools
import os

import torch
import triton

torch.manual_seed(0)
dev = torch.device("cuda")
B, T, Hg, H, K, V = 1, int(os.environ.get("T", "8192")), 16, 32, 128, 128
BT = 64
SCALE = float(K) ** -0.5

from vllm.third_party.flash_linear_attention.ops.chunk_delta_h import (  # noqa: E402
    chunk_gated_delta_rule_fwd_kernel_h_blockdim64 as h_kernel,
)
from vllm.third_party.flash_linear_attention.ops.chunk_o import (  # noqa: E402
    chunk_fwd_kernel_o as o_kernel,
)
from vllm.third_party.flash_linear_attention.ops.chunk_scaled_dot_kkt import (  # noqa: E402
    chunk_scaled_dot_kkt_fwd as fla_kkt,
)
from vllm.third_party.flash_linear_attention.ops.cumsum import (  # noqa: E402
    chunk_local_cumsum as fla_cumsum,
)
from vllm.third_party.flash_linear_attention.ops.index import (  # noqa: E402
    prepare_chunk_indices,
    prepare_chunk_offsets,
)
from vllm.third_party.flash_linear_attention.ops.solve_tril import (  # noqa: E402
    solve_tril as fla_solve_tril,
)
from vllm.third_party.flash_linear_attention.ops.wy_fast import (  # noqa: E402
    recompute_w_u_fwd_kernel as rw_kernel,
)

q = torch.nn.functional.normalize(
    torch.randn(B, T, Hg, K, device=dev, dtype=torch.bfloat16).float(), dim=-1
).to(torch.bfloat16)
k = torch.nn.functional.normalize(
    torch.randn(B, T, Hg, K, device=dev, dtype=torch.bfloat16).float(), dim=-1
).to(torch.bfloat16)
v = torch.randn(B, T, H, V, device=dev, dtype=torch.bfloat16)
g_raw = torch.nn.functional.logsigmoid(
    torch.randn(B, T, H, device=dev, dtype=torch.float32)
)
beta = torch.rand(B, T, H, device=dev).sigmoid().to(torch.bfloat16)
h0 = torch.randn(B, H, V, K, device=dev, dtype=torch.float32) * 0.1

cu = torch.tensor([0, T], device=dev, dtype=torch.int32)
ci = prepare_chunk_indices(cu, BT)
co = prepare_chunk_offsets(cu, BT)
NT = ci.shape[0]
print(f"T={T} NT={NT}")

h_kernel_jit = h_kernel.fn.fn
o_kernel_jit = o_kernel.fn.fn
rw_kernel_jit = rw_kernel.fn.fn

g = fla_cumsum(g_raw, chunk_size=BT, cu_seqlens=cu, chunk_indices=ci)
A_raw = fla_kkt(k=k, beta=beta, g=g, cu_seqlens=cu, chunk_indices=ci,
                output_dtype=torch.float32)
A = fla_solve_tril(A=A_raw, cu_seqlens=cu, chunk_indices=ci,
                   output_dtype=k.dtype)


def bench(fn):
    fn()
    torch.cuda.synchronize()
    return triton.testing.do_bench(fn, warmup=15, rep=50, return_mode="median")


def run_rw(BK, BV, warps, stages):
    u = torch.empty_like(v)
    w = k.new_empty(B, T, H, K)
    rw_kernel_jit[(NT, B * H)](
        k=k, v=v, beta=beta, w=w, u=u, A=A, g=g, cu_seqlens=cu,
        chunk_indices=ci, T=T, H=H, Hg=Hg, K=K, V=V, BT=BT, BK=BK, BV=BV,
        IS_VARLEN=True, num_warps=warps, num_stages=stages,
    )
    return w, u


def run_o(BK, BV, warps, stages, w=None):
    o = torch.empty_like(v)
    h = _h
    grid = (triton.cdiv(V, BV), NT, B * H)
    o_kernel_jit[grid](
        q, k, vn, h, g, o, cu, ci, SCALE, T,
        H=H, Hg=Hg, K=K, V=V, BT=BT, BK=BK, BV=BV, USE_G=True,
        IS_VARLEN=True, num_warps=warps, num_stages=stages,
    )
    return o


def run_h(BV, warps, stages):
    h = k.new_empty(B, NT, H, V, K)
    v_new = torch.empty_like(v)
    ht = torch.empty(B, H, V, K, device=dev, dtype=torch.float32)
    grid = (triton.cdiv(V, BV), B * H)
    h_kernel_jit[grid](
        k, v_u, w_d, v_new, g, None, h, h0, ht, cu, co, T,
        H=H, Hg=Hg, K=K, V=V, BT=BT, BV=BV, USE_G=True, USE_GK=False,
        USE_INITIAL_STATE=True, STORE_FINAL_STATE=True, SAVE_NEW_VALUE=True,
        IS_VARLEN=True, USE_EXP2=False, num_warps=warps, num_stages=stages,
    )
    return h, v_new, ht


print("\n== recompute_w_u (baseline BK=BV=64) ==")
SKIP_RW = os.environ.get("SKIP_RW") == "1"
w_d, v_u = run_rw(64, 64, 4, 3)
if SKIP_RW:
    print("  (skipped sweep)")
    ref_w, ref_u = run_rw(64, 64, 4, 3)
    rw_loop = []
else:
    rw_loop = list(itertools.product([32, 64, 128], [32, 64, 128], [2, 4, 8], [2, 3]))
base = bench(lambda: run_rw(64, 64, 4, 3))
print(f"  64/64 w4 s3  {base:.4f} ms")
best_rw = (base, (64, 64, 4, 3))
ref_w, ref_u = run_rw(64, 64, 4, 3)
for BK, BV, warps, stages in rw_loop:
    try:
        ms = bench(lambda: run_rw(BK, BV, warps, stages))
    except Exception as e:
        print(f"  {BK}/{BV} w{warps} s{stages}  FAIL {type(e).__name__}")
        continue
    print(f"  {BK}/{BV} w{warps} s{stages}  {ms:.4f} ms  ({base / ms:.3f}x)")
    if ms < best_rw[0]:
        best_rw = (ms, (BK, BV, warps, stages))
print("  best rw:", best_rw)
w2, u2 = run_rw(*best_rw[1])
print("  rw bit-exact w:", bool((w2 == ref_w).all()), " u:",
      bool((u2 == ref_u).all()), " maxabs u",
      (u2.float() - ref_u.float()).abs().max().item())

# h/output reference with the shipped autotune-selected path (BV=64)
_h, vn, _ = run_h(64, 4, 2)
print("\n== chunk_fwd_o (baseline BK=BV=64) ==")
base_o = bench(lambda: run_o(64, 64, 4, 3))
print(f"  64/64 w4 s3  {base_o:.4f} ms")
ref_o = run_o(64, 64, 4, 3)
best_o = (base_o, (64, 64, 4, 3))
for BK, BV, warps, stages in itertools.product([64, 128], [64, 128],
                                               [2, 4, 8], [2, 3]):
    try:
        ms = bench(lambda: run_o(BK, BV, warps, stages))
    except Exception as e:
        print(f"  {BK}/{BV} w{warps} s{stages}  FAIL {type(e).__name__}")
        continue
    print(f"  {BK}/{BV} w{warps} s{stages}  {ms:.4f} ms  ({base_o / ms:.3f}x)")
    if ms < best_o[0]:
        best_o = (ms, (BK, BV, warps, stages))
print("  best o:", best_o)
o2 = run_o(*best_o[1])
print("  o maxabs vs ref:", (o2.float() - ref_o.float()).abs().max().item())

print("\n== chunk_gated_delta_rule_fwd_h ==")
base_h = bench(lambda: run_h(64, 4, 2))
print(f"  BV64 w4 s2  {base_h:.4f} ms")
ref_h, ref_vn, ref_ht = run_h(64, 4, 2)
best_h = (base_h, (64, 4, 2))
for BV, warps, stages in itertools.product([16, 32, 64], [2, 4, 8], [2, 3]):
    try:
        ms = bench(lambda: run_h(BV, warps, stages))
    except Exception as e:
        print(f"  BV{BV} w{warps} s{stages}  FAIL {type(e).__name__}")
        continue
    print(f"  BV{BV} w{warps} s{stages}  {ms:.4f} ms  ({base_h / ms:.3f}x)")
    if ms < best_h[0]:
        best_h = (ms, (BV, warps, stages))
print("  best h:", best_h)
h2, vn2, ht2 = run_h(*best_h[1])
print("  h maxabs:", (h2.float() - ref_h.float()).abs().max().item(),
      " v_new maxabs:", (vn2.float() - ref_vn.float()).abs().max().item(),
      " state maxabs:", (ht2.float() - ref_ht.float()).abs().max().item())
