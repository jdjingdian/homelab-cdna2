#!/usr/bin/env python3
"""Verify + time the gated GDN tuning path (AITER fused prepare, o tiles)."""
import os

import torch
import triton

torch.manual_seed(0)
dev = torch.device("cuda")
B, T, Hg, H, K, V = 1, 8192, 16, 32, 128, 128
BT = 64
SCALE = float(K) ** -0.5

from vllm.third_party.flash_linear_attention.ops.chunk import (  # noqa: E402
    chunk_gated_delta_rule_fwd,
)
from vllm.third_party.flash_linear_attention.ops.index import (  # noqa: E402
    prepare_chunk_indices,
    prepare_chunk_offsets,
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


def run(flag):
    os.environ["VLLM_GDN_AITER_PREP"] = flag
    return chunk_gated_delta_rule_fwd(
        q=q, k=k, v=v, g=g_raw, beta=beta, scale=SCALE, initial_state=h0,
        output_final_state=True, cu_seqlens=cu, chunk_indices=ci,
        chunk_offsets=co,
    )


os.environ["VLLM_GDN_AITER_PREP"] = "0"
ref = run("0")
os.environ["VLLM_GDN_AITER_PREP"] = "1"
new = run("1")


def cmp(name, a, b):
    d = (a.float() - b.float()).abs()
    print(f"  {name:10s} maxabs {d.max().item():.6g}  bitexact {bool((a == b).all())}")


print("== quality: new vs FLA ==")
names = ["g", "o", "A", "final_state", "w", "h", "v_new"]
print("  ref tuple None count:", sum(x is None for x in ref))
for n, a, b in zip(names, new, ref):
    if a is None or b is None:
        print(f"  {n}: None (a={a is None}, b={b is None})")
    else:
        cmp(n, a, b)


def bench(flag):
    os.environ["VLLM_GDN_AITER_PREP"] = flag
    run(flag)
    torch.cuda.synchronize()
    return triton.testing.do_bench(lambda: run(flag), warmup=20, rep=60,
                                   return_mode="median")


ms0 = bench("0")
ms1 = bench("1")
print(f"\n  FLA chain (prep off)   {ms0:.4f} ms")
print(f"  aiter prep (on)        {ms1:.4f} ms   {ms0 / ms1:.3f}x  "
      f"delta {ms0 - ms1:.4f} ms")
