#!/usr/bin/env python3
"""Sweep GDN conv1d + post-conv kernel tiles (env-overridden launch params)."""
import os

import torch
import triton

torch.manual_seed(0)
dev = torch.device("cuda")
T = int(os.environ.get("T", "8192"))
dim = 8192
H, HV, K, V = 16, 32, 128, 128

from vllm.model_executor.layers.mamba.ops.causal_conv1d import (  # noqa: E402
    PAD_SLOT_ID,
    causal_conv1d_fn,
)
from vllm.third_party.flash_linear_attention.ops.fused_gdn_prefill_post_conv import (  # noqa: E402
    fused_post_conv_prep,
)

x = torch.randn(T, dim, device=dev, dtype=torch.bfloat16)
weight = torch.randn(dim, 4, device=dev, dtype=torch.bfloat16) * 0.1
bias = torch.randn(dim, device=dev, dtype=torch.float32).to(torch.bfloat16)
conv_states = torch.randn(2, dim, 3, device=dev, dtype=torch.bfloat16) * 0.1
cache_indices = torch.ones(1, device=dev, dtype=torch.int32)
has_initial_state = torch.ones(1, device=dev, dtype=torch.bool)
qsl = torch.tensor([0, T], device=dev, dtype=torch.int32)


class MD:
    pass


def make_md():
    md = MD()
    nums_dict = {}
    for BM in [4, 8, 16, 32, 64]:
        n = (T + BM - 1) // BM
        bp = torch.full((max(1024, n) * 2,), PAD_SLOT_ID, dtype=torch.int32, device=dev)
        tc = torch.full((max(1024, n) * 2,), PAD_SLOT_ID, dtype=torch.int32, device=dev)
        bp[:n] = 0
        tc[:n] = torch.arange(n, device=dev, dtype=torch.int32)
        nums_dict[BM] = dict(nums=n, tot=n, mlist=[0] * n, mlist_len=n,
                             offsetlist=list(range(n)), batch_ptr=bp,
                             token_chunk_offset_ptr=tc)
    md.nums_dict = nums_dict
    md.batch_ptr = nums_dict[8]["batch_ptr"]
    md.token_chunk_offset_ptr = nums_dict[8]["token_chunk_offset_ptr"]
    return md


md = make_md()


def bench(fn, name):
    fn()
    torch.cuda.synchronize()
    ms = triton.testing.do_bench(fn, warmup=15, rep=50, return_mode="median")
    print(f"  {name:24s} {ms:8.4f} ms", flush=True)
    return ms


def conv():
    return causal_conv1d_fn(x.transpose(0, 1), weight, bias, activation="silu",
                            conv_states=conv_states, has_initial_state=has_initial_state,
                            cache_indices=cache_indices, query_start_loc=qsl,
                            metadata=md).transpose(0, 1)


os.environ["VLLM_CONV1D_BLOCK_M"] = "8"
os.environ["VLLM_CONV1D_BLOCK_N"] = "256"
os.environ["VLLM_CONV1D_NUM_WARPS"] = "4"
os.environ["VLLM_CONV1D_NUM_STAGES"] = "2"
ref = conv().clone()
base = bench(conv, "BM8 BN256 w4 s2")
best = (base, dict(M=8, N=256, W=4, S=2))
for M in [8, 16, 32]:
    for N in [128, 256, 512]:
        for W in [2, 4, 8]:
            os.environ["VLLM_CONV1D_BLOCK_M"] = str(M)
            os.environ["VLLM_CONV1D_BLOCK_N"] = str(N)
            os.environ["VLLM_CONV1D_NUM_WARPS"] = str(W)
            if M * N > 16384 and W == 8:
                continue
            try:
                ms = bench(conv, f"BM{M} BN{N} w{W} s2")
            except Exception as e:
                print(f"  BM{M} BN{N} w{W} FAIL {type(e).__name__}")
                continue
            if ms < best[0]:
                best = (ms, dict(M=M, N=N, W=W, S=2))
print("  best conv:", best)
os.environ["VLLM_CONV1D_BLOCK_M"] = str(best[1]["M"])
os.environ["VLLM_CONV1D_BLOCK_N"] = str(best[1]["N"])
os.environ["VLLM_CONV1D_NUM_WARPS"] = str(best[1]["W"])
out = conv()
print("  conv maxabs vs default:", (out.float() - ref.float()).abs().max().item(),
      " bitexact:", bool((out == ref).all()))

# ---- post conv prep
os.environ["VLLM_CONV1D_BLOCK_M"] = "8"
os.environ["VLLM_CONV1D_BLOCK_N"] = "256"
os.environ["VLLM_CONV1D_NUM_WARPS"] = "4"
conv_out = ref.contiguous()
a = torch.randn(T, HV, device=dev, dtype=torch.bfloat16)
b = torch.randn(T, HV, device=dev, dtype=torch.bfloat16)
A_log = torch.randn(HV, device=dev, dtype=torch.float32) * 0.1
dt_bias = torch.randn(HV, device=dev, dtype=torch.float32) * 0.1


def post():
    return fused_post_conv_prep(conv_out, a, b, A_log, dt_bias,
                                num_k_heads=H, head_k_dim=K, head_v_dim=V,
                                apply_l2norm=True, output_g_exp=False)


os.environ["VLLM_POSTCONV_BLOCK_T"] = "16"
os.environ["VLLM_POSTCONV_NUM_WARPS"] = "4"
os.environ["VLLM_POSTCONV_NUM_STAGES"] = "2"
ref_p = post()
base_p = bench(post, "BT16 w4 s2")
best_p = (base_p, dict(T=16, W=4, S=2))
for BT in [8, 16, 32, 64]:
    for W in [2, 4, 8]:
        for S in [1, 2]:
            os.environ["VLLM_POSTCONV_BLOCK_T"] = str(BT)
            os.environ["VLLM_POSTCONV_NUM_WARPS"] = str(W)
            os.environ["VLLM_POSTCONV_NUM_STAGES"] = str(S)
            try:
                ms = bench(post, f"BT{BT} w{W} s{S}")
            except Exception as e:
                print(f"  BT{BT} w{W} s{S} FAIL {type(e).__name__}")
                continue
            if ms < best_p[0]:
                best_p = (ms, dict(T=BT, W=W, S=S))
print("  best postconv:", best_p)
os.environ["VLLM_POSTCONV_BLOCK_T"] = str(best_p[1]["T"])
os.environ["VLLM_POSTCONV_NUM_WARPS"] = str(best_p[1]["W"])
os.environ["VLLM_POSTCONV_NUM_STAGES"] = str(best_p[1]["S"])
out_p = post()
for i, name in enumerate(["q", "k", "v", "g", "beta"]):
    o, r = out_p[i], ref_p[i]
    print(f"  {name} maxabs {(o.float()-r.float()).abs().max().item():.6g} "
          f"bitexact {bool((o == r).all())}")
