"""Check where the real-dump union/per-row delta comes from (tail slots)."""

import torch

import vllm.models.qwen4_exp.amd.ops.qsa as qsa_mod
import vllm.models.qwen4_exp.amd.ops.qsa_union as qu
from bench_qsa_union_longctx import (D, G, NBLK, NKV, NQ, PAGE, TABLE_W, k, v,
                                     bt, t2r, launch_perrow, launch_union,
                                     blocks_of)

dev = "cuda"
sel = torch.load("/tmp/qsa_l3.pt", map_location="cpu").to(dev).int().contiguous()
t = sel.shape[0]
q = torch.randn(t, NQ, D, dtype=torch.bfloat16, device=dev)
print("dump shape", tuple(sel.shape))
tail = sel[:, 2048:2051]
print("tail cols sample:", tail[:5].tolist(),
      "min", int(tail.min()), "max", int(tail.max()),
      "neg", int((tail < 0).sum()), flush=True)
print("block col max", int(sel[:, :2048].max()), "page", int(sel[:, :2048].max()) // 4 // PAGE, flush=True)

ref = launch_perrow(q, sel)
blocks = blocks_of(sel)
u, m, lens = qu._build_union(blocks, 2)
out_l = launch_union(q, sel, blocks, 2, 32, 2, 1, u, m, lens)
out_p = torch.empty_like(q)
qu.qsa_sparse_paged_attention_union(q, k, v, sel, bt, t2r[:t], out_p)
torch.cuda.synchronize()
print(f"launcher vs production wrapper: max={(out_l.float() - out_p.float()).abs().max().item():.6g}", flush=True)
print(f"union vs per-row (with tail):   max={(out_l.float() - ref.float()).abs().max().item():.5f}", flush=True)

sel_nt = sel.clone()
sel_nt[:, 2048:2051] = -1
ref_nt = launch_perrow(q, sel_nt)
u2, m2, l2 = qu._build_union(blocks_of(sel_nt), 2)
out_nt = launch_union(q, sel_nt, blocks_of(sel_nt), 2, 32, 2, 1, u2, m2, l2)
torch.cuda.synchronize()
d = (out_nt.float() - ref_nt.float()).abs()
print(f"union vs per-row (no tail):     max={d.max().item():.5f}", flush=True)

u3, m3, l3 = qu._build_union(blocks, 2)
d2 = (out_l.float() - ref.float()).abs()
pr = d2.max(dim=2).values.max(dim=1).values
worst = torch.argsort(pr, descending=True)[:5]
print("worst rows:", [(int(x), float(pr[x])) for x in worst], flush=True)
print("tail of worst rows:", [sel[int(x), 2048:2051].tolist() for x in worst], flush=True)
print("rows err>1e-3:", int((pr > 1e-3).sum()), "/", pr.numel(), flush=True)
