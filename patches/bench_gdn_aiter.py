#!/usr/bin/env python3
"""Benchmark FLA GDN prefill chain vs AITER fused (opt / opt_vk) chains.

Real Qwen4 GDN shapes: B=1, T=8192, Hg=16, H=32, K=V=128, chunk 64, bf16.
Env: T=8192 to change seq len; GATED_DELTA_RULE_TRITON_AUTOTUNE=1 to let
aiter autotune its GDN kernel configs (off by default).
"""
import os

import torch
import triton

torch.manual_seed(0)
dev = torch.device("cuda")

B, T, Hg, H, K, V = 1, int(os.environ.get("T", "8192")), 16, 32, 128, 128
BT = 64
SCALE = float(K) ** -0.5

print("torch", torch.__version__, "T", T,
      "aiter_autotune", os.environ.get("GATED_DELTA_RULE_TRITON_AUTOTUNE", "0"))


def mk_inputs():
    q = torch.randn(B, T, Hg, K, device=dev, dtype=torch.bfloat16)
    k = torch.randn(B, T, Hg, K, device=dev, dtype=torch.bfloat16)
    v = torch.randn(B, T, H, V, device=dev, dtype=torch.bfloat16)
    q = torch.nn.functional.normalize(q.float(), dim=-1).to(torch.bfloat16)
    k = torch.nn.functional.normalize(k.float(), dim=-1).to(torch.bfloat16)
    g = torch.nn.functional.logsigmoid(
        torch.randn(B, T, H, device=dev, dtype=torch.float32)
    )
    beta = torch.rand(B, T, H, device=dev, dtype=torch.float32).sigmoid().to(torch.bfloat16)
    h0 = torch.randn(B, H, V, K, device=dev, dtype=torch.float32) * 0.1
    return q, k, v, g, beta, h0


q, k, v, g, beta, h0 = mk_inputs()
cu32 = torch.tensor([0, T], device=dev, dtype=torch.int32)
cu64 = cu32.to(torch.int64)

# ---------------------------------------------------------------- FLA chain
from vllm.third_party.flash_linear_attention.ops.chunk import (  # noqa: E402
    chunk_gated_delta_rule as fla_chunk_gdr,
)
from vllm.third_party.flash_linear_attention.ops.chunk_delta_h import (  # noqa: E402
    chunk_gated_delta_rule_fwd_h as fla_fwd_h,
)
from vllm.third_party.flash_linear_attention.ops.chunk_o import (  # noqa: E402
    chunk_fwd_o as fla_fwd_o,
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
    recompute_w_u_fwd as fla_recompute_w_u,
)

ci = prepare_chunk_indices(cu32, BT)
co = prepare_chunk_offsets(cu32, BT)


def fla_full():
    return fla_chunk_gdr(q, k, v, g, beta, scale=SCALE, initial_state=h0,
                         output_final_state=True, cu_seqlens=cu32,
                         chunk_indices=ci, chunk_offsets=co,
                         use_qk_l2norm_in_kernel=False)


# -------------------------------------------------------------- AITER chain
from aiter.ops.triton._triton_kernels.gated_delta_net.prefill.chunk_delta_h import (  # noqa: E402
    chunk_gated_delta_rule_fwd_h_opt as ai_h_opt,
    chunk_gated_delta_rule_fwd_h_opt_vk as ai_h_vk,
)
from aiter.ops.triton._triton_kernels.gated_delta_net.prefill.chunk_o import (  # noqa: E402
    chunk_fwd_o_opt as ai_o_opt,
    chunk_fwd_o_opt_vk as ai_o_vk,
)
from aiter.ops.triton._triton_kernels.gated_delta_net.prefill.fused_cumsum_kkt import (  # noqa: E402
    fused_chunk_local_cumsum_scaled_dot_kkt_fwd as ai_cumsum_kkt,
)
from aiter.ops.triton._triton_kernels.gated_delta_net.prefill.fused_solve_tril_recompute import (  # noqa: E402
    fused_solve_tril_recompute_w_u as ai_solve_rw,
)
from aiter.ops.triton.gated_delta_net.gated_delta_rule import (  # noqa: E402
    chunk_gated_delta_rule_fwd_opt as ai_fwd_opt,
    chunk_gated_delta_rule_fwd_opt_vk as ai_fwd_opt_vk,
)

g_c, A_raw = ai_cumsum_kkt(k=k, beta=beta, g=g, cu_seqlens=cu64, use_exp2=True)
w_hm, u_hm = ai_solve_rw(A_raw=A_raw, k=k, v=v, beta=beta, g_cumsum=g_c,
                         cu_seqlens=cu64, use_exp2=True,
                         execution_mode="split")


def ai_stages(exec_mode):
    gc, A = ai_cumsum_kkt(k=k, beta=beta, g=g, cu_seqlens=cu64, use_exp2=True)
    w, u = ai_solve_rw(A_raw=A, k=k, v=v, beta=beta, g_cumsum=gc,
                       cu_seqlens=cu64, use_exp2=True, execution_mode=exec_mode)
    h, vn, fs = ai_h_vk(k=k, w=w, u=u, g=gc, initial_state=h0,
                        output_final_state=True, cu_seqlens=cu64, use_exp2=True)
    o = torch.empty_like(v)
    ai_o_vk(q=q, k=k, v=vn, o=o, h=h, g=gc, scale=SCALE, cu_seqlens=cu64,
            use_exp2=True)
    return o, fs


def ai_full_vk(use_exp2=True):
    _gc, o, fs = ai_fwd_opt_vk(q=q, k=k, v=v, g=g, beta=beta, scale=SCALE,
                               initial_state=h0, output_final_state=True,
                               cu_seqlens=cu64, use_exp2=use_exp2)
    return o, fs


def ai_full_opt():
    _gc, o, fs = ai_fwd_opt(q=q, k=k, v=v, g=g, beta=beta, scale=SCALE,
                            initial_state=h0.to(torch.float32),
                            output_final_state=True, cu_seqlens=cu64)
    return o, fs


def bench(fn, name):
    fn()
    torch.cuda.synchronize()
    ms = triton.testing.do_bench(fn, warmup=20, rep=60, return_mode="median")
    print(f"  {name:26s} {ms:8.3f} ms", flush=True)
    return ms


def cmp(name, a, b):
    if a is None or b is None:
        print(f"  {name}: one is None")
        return
    d = (a.float() - b.float()).abs()
    print(f"  {name}: maxabs {d.max().item():.6g}  mean {d.mean().item():.3g}")


print("\n== full-chain outputs vs FLA ==")
o_f, fs_f = fla_full()
o_a, fs_a = ai_full_vk(False)
cmp("o vk(exp=False)", o_a, o_f)
cmp("state vk(exp=False)", fs_a, fs_f)
o_a2, fs_a2 = ai_full_vk(True)
cmp("o vk(exp=True)", o_a2, o_f)
cmp("state vk(exp=True)", fs_a2, fs_f)
o_p, fs_p = ai_full_opt()
cmp("o opt(K,V state)", o_p, o_f)
# opt state is [N,H,K,V]; compare transposed
cmp("state opt(K,V state)", fs_p.transpose(-1, -2), fs_f)

print("\n== FLA ==")
fla_full_ms = bench(fla_full, "FULL chain")

print("\n== AITER opt_vk stages (h layout V,K) ==")
vk = {}
vk["split"] = bench(lambda: ai_stages("split"), "stages split")
vk["fused"] = bench(lambda: ai_stages("fused"), "stages fused")
vk["full"] = bench(lambda: ai_full_vk(True), "FULL opt_vk")
print("\n== AITER opt (h layout K,V) ==")
opt_full = bench(ai_full_opt, "FULL opt")

print("\n== per-stage detail (autotune-aware) ==")
bench(lambda: fla_cumsum(g, chunk_size=BT, cu_seqlens=cu32, chunk_indices=ci), "fla cumsum")
gc_f, A_f = None, None
def fla_prep():
    global gc_f, A_f
    gc_f = fla_cumsum(g, chunk_size=BT, cu_seqlens=cu32, chunk_indices=ci)
    A = fla_kkt(k=k, beta=beta, g=gc_f, cu_seqlens=cu32, chunk_indices=ci,
                output_dtype=torch.float32)
    A_f = fla_solve_tril(A=A, cu_seqlens=cu32, chunk_indices=ci,
                         output_dtype=k.dtype)
    return fla_recompute_w_u(k=k, v=v, beta=beta, A=A_f, g_cumsum=gc_f,
                             cu_seqlens=cu32, chunk_indices=ci)
fla_prep()
w_f, u_f = fla_recompute_w_u(k=k, v=v, beta=beta, A=A_f, g_cumsum=gc_f,
                             cu_seqlens=cu32, chunk_indices=ci)
bench(lambda: fla_recompute_w_u(k=k, v=v, beta=beta, A=A_f, g_cumsum=gc_f,
                                cu_seqlens=cu32, chunk_indices=ci), "fla recompute_w_u")
h_f, vn_f, _ = fla_fwd_h(k=k, w=w_f, u=u_f, g=gc_f, initial_state=h0,
                         output_final_state=True, cu_seqlens=cu32,
                         chunk_indices=ci, chunk_offsets=co)
bench(lambda: fla_fwd_h(k=k, w=w_f, u=u_f, g=gc_f, initial_state=h0,
                        output_final_state=True, cu_seqlens=cu32,
                        chunk_indices=ci, chunk_offsets=co), "fla fwd_h")
bench(lambda: fla_fwd_o(q=q, k=k, v=vn_f, h=h_f, g=gc_f, scale=SCALE,
                        cu_seqlens=cu32, chunk_indices=ci), "fla fwd_o")
bench(lambda: ai_cumsum_kkt(k=k, beta=beta, g=g, cu_seqlens=cu64, use_exp2=True),
      "ai fused cumsum+kkt")
bench(lambda: ai_solve_rw(A_raw=A_raw, k=k, v=v, beta=beta, g_cumsum=g_c,
                          cu_seqlens=cu64, use_exp2=True, execution_mode="fused"),
      "ai fused solve+rw_u")
_h, _vn, _ = ai_h_vk(k=k, w=w_hm, u=u_hm, g=g_c, initial_state=h0,
                     output_final_state=True, cu_seqlens=cu64, use_exp2=True)
bench(lambda: ai_h_vk(k=k, w=w_hm, u=u_hm, g=g_c, initial_state=h0,
                      output_final_state=True, cu_seqlens=cu64, use_exp2=True),
      "ai h_opt_vk")
_o = torch.empty_like(v)
bench(lambda: ai_o_vk(q=q, k=k, v=_vn, o=_o, h=_h, g=g_c, scale=SCALE,
                      cu_seqlens=cu64, use_exp2=True), "ai o_opt_vk")

print("\n== summary ==")
print(f"  FLA full          {fla_full_ms:.3f} ms")
print(f"  AITER opt_vk full {vk['full']:.3f} ms  ({fla_full_ms / vk['full']:.3f}x)")
print(f"  AITER opt full    {opt_full:.3f} ms  ({fla_full_ms / opt_full:.3f}x)")
