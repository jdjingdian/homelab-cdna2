import os

ROOT = "/home/magicdian/vllm033/lib/python3.12/site-packages/vllm"
B = ROOT + "/third_party/flash_linear_attention/ops"

# ---- chunk.py: env-gated aiter fused prepare
p = B + "/chunk.py"
s = open(p).read()
if "VLLM_GDN_AITER_PREP" not in s:
    s = s.replace("""import torch

from .chunk_delta_h import""", """import os

import torch

from .chunk_delta_h import""", 1)
    old = """    g = chunk_local_cumsum(
        g, chunk_size=FLA_CHUNK_SIZE, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices
    )
    # obtain WY representation. u is actually the new v.
    A = chunk_scaled_dot_kkt_fwd(
        k=k,
        beta=beta,
        g=g,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        output_dtype=torch.float32,
    )
    A = solve_tril(
        A=A, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices, output_dtype=k.dtype
    )
    w, u = recompute_w_u_fwd(
        k=k,
        v=v,
        beta=beta,
        A=A,
        g_cumsum=g,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )"""
    new = """    if os.environ.get("VLLM_GDN_AITER_PREP", "0") == "1":
        # AITER fused prepare pair (cumsum+KKT, solve_triangular+recompute_w_u).
        # use_exp2=False reproduces the FLA (exp-based) numerics bit-exactly and
        # wu_token_major=True writes w/u in FLA's [B, T, H, *] layout, so the
        # rest of the FLA chain (chunk_delta_h / chunk_o) is unchanged.
        from aiter.ops.triton._triton_kernels.gated_delta_net.prefill.fused_cumsum_kkt import (  # noqa: E501
            fused_chunk_local_cumsum_scaled_dot_kkt_fwd as _ai_cumsum_kkt,
        )
        from aiter.ops.triton._triton_kernels.gated_delta_net.prefill.fused_solve_tril_recompute import (  # noqa: E501
            fused_solve_tril_recompute_w_u as _ai_solve_rw,
        )

        g_head_major, A = _ai_cumsum_kkt(
            k=k, beta=beta, g=g, cu_seqlens=cu_seqlens, use_exp2=False
        )
        w, u = _ai_solve_rw(
            A_raw=A,
            k=k,
            v=v,
            beta=beta,
            g_cumsum=g_head_major,
            cu_seqlens=cu_seqlens,
            use_exp2=False,
            execution_mode="fused",
            wu_token_major=True,
        )
        # The FLA h/o kernels index g token-major with stride H.
        g = g_head_major.transpose(1, 2).contiguous()
    else:
        g = chunk_local_cumsum(
            g, chunk_size=FLA_CHUNK_SIZE, cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices
        )
        # obtain WY representation. u is actually the new v.
        A = chunk_scaled_dot_kkt_fwd(
            k=k,
            beta=beta,
            g=g,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            output_dtype=torch.float32,
        )
        A = solve_tril(
            A=A, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices,
            output_dtype=k.dtype
        )
        w, u = recompute_w_u_fwd(
            k=k,
            v=v,
            beta=beta,
            A=A,
            g_cumsum=g,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )"""
    assert s.count(old) == 1
    s = s.replace(old, new, 1)
    open(p, "w").write(s)
    print("chunk.py patched")

# ---- chunk_o.py: widen AMD tile search to BV=128
p = B + "/chunk_o.py"
s = open(p).read()
if "BV=128" not in s:
    old = "BKV_LIST = [64, 128] if check_shared_mem() else [32, 64]"
    new = """BKV_LIST = [64, 128] if check_shared_mem() else [32, 64]
if torch.version.hip:
    # MI2xx has 64 KiB LDS; a BK/BV=128 tile still fits and is faster than 64.
    BKV_LIST = [64, 128]"""
    assert s.count(old) == 1
    s = s.replace(old, new, 1)
    open(p, "w").write(s)
    print("chunk_o.py patched")

# ---- wy_fast.py: BK/BV=128 (bit-exact)
p = B + "/wy_fast.py"
s = open(p).read()
if "    BK = 128\n    BV = 128" not in s:
    old = "    BK = 64\n    BV = 64"
    new = "    BK = 128\n    BV = 128"
    assert s.count(old) == 1
    s = s.replace(old, new, 1)
    open(p, "w").write(s)
    print("wy_fast.py patched")

# ---- conv1d defaults
p = ROOT + "/model_executor/layers/mamba/ops/causal_conv1d.py"
s = open(p).read()
s = s.replace(
    'BLOCK_M = int(os.environ.get("VLLM_CONV1D_BLOCK_M", "8"))',
    'BLOCK_M = int(os.environ.get("VLLM_CONV1D_BLOCK_M", "32"))', 1)
s = s.replace(
    'BLOCK_N=int(os.environ.get("VLLM_CONV1D_BLOCK_N", "256")),',
    'BLOCK_N=int(os.environ.get("VLLM_CONV1D_BLOCK_N", "512")),', 1)
s = s.replace(
    'num_warps=int(os.environ.get("VLLM_CONV1D_NUM_WARPS", "4")),',
    'num_warps=int(os.environ.get("VLLM_CONV1D_NUM_WARPS", "2")),', 1)
open(p, "w").write(s)
print("conv1d defaults patched")

p = ROOT + "/v1/attention/backends/utils.py"
s = open(p).read()
s = s.replace("    for BLOCK_M in [8]:  # cover all BLOCK_M values",
              "    for BLOCK_M in [8, 32]:  # cover all BLOCK_M values", 1)
open(p, "w").write(s)
print("metadata patched")
