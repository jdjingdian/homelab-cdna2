import torch

import vllm.models.qwen4_exp.amd.ops.qsa as qsa_mod
from vllm.models.qwen4_exp.amd.ops.qsa_union import (
    qsa_sparse_paged_attention_union,
)

dev = "cuda"
sel = torch.load("/tmp/qsa_l3.pt", map_location="cpu").to(dev).int().contiguous()
T = sel.shape[0]
NQ, NKV, D, G = 16, 2, 256, 8
PAGE, TW, NBLK = 1056, 64, 64
k = torch.randn(NBLK, PAGE, NKV, D, dtype=torch.bfloat16, device=dev)
v = torch.randn(NBLK, PAGE, NKV, D, dtype=torch.bfloat16, device=dev)
bt = torch.arange(TW, dtype=torch.int32, device=dev).reshape(1, TW)
t2r = torch.zeros(T, dtype=torch.int32, device=dev)
# Query is a slice of a wider qkv buffer, like the real fused projection.
qbase = torch.randn(T, NQ + 4, D, dtype=torch.bfloat16, device=dev)
q = qbase[:, :NQ, :]
print("q stride", q.stride())

o1 = torch.empty(T, NQ, D, dtype=torch.bfloat16, device=dev)
qsa_mod.qsa_sparse_paged_attention(q, k, v, sel, bt, t2r, o1)
torch.cuda.synchronize()

# Case 1: contiguous output (real attn_output).
o2 = torch.empty_like(o1)
qsa_sparse_paged_attention_union(q, k, v, sel, bt, t2r, o2, 2, 32, 2)
torch.cuda.synchronize()
print("contig out maxerr", (o1.float() - o2.float()).abs().max().item())

# Case 2: strided output (not used today, but the kernel must honor strides).
obase = torch.empty(T, NQ + 4, D, dtype=torch.bfloat16, device=dev)
o3 = obase[:, :NQ, :]
qsa_sparse_paged_attention_union(q, k, v, sel, bt, t2r, o3, 2, 32, 2)
torch.cuda.synchronize()
print("strided out maxerr", (o1.float() - o3.float()).abs().max().item())
