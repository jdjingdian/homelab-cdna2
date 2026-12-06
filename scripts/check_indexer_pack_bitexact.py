import os, torch
from vllm.models.qwen4_exp.amd.ops.qsa import qsa_mqa_paged
from vllm.models.qwen4_exp.amd.ops.qsa_indexer_gemm import qsa_indexer_gemm
from vllm.models.qwen4_exp.amd.ops.qsa_indexer_pack import (
    qsa_indexer_pack, qsa_indexer_gemm_packed,
)

d = torch.load("/tmp/qsa_indexer_dump.pt", map_location="cuda")
q = d["q"]; k = d["k_cache"]; bt = d["page_table"]
t2r = d["token_to_req"]; qpos = d["query_positions"]; seq = d["sequence_lengths"]
cr = d["compress_ratio"]; cols = d["columns"]
n = min(512, q.shape[0]); sl = slice(q.shape[0]-n, q.shape[0])
qs = q[sl].contiguous(); t2 = t2r[sl].contiguous(); qp = qpos[sl].contiguous()
print("case", tuple(qs.shape), tuple(k.shape), tuple(bt.shape), "cols", cols)

old, vis_o = qsa_indexer_gemm(qs, k, bt, t2, qp, seq, cr, num_columns=cols)
kp = qsa_indexer_pack(k, bt, cols)
new, vis_n = qsa_indexer_gemm_packed(qs, kp, t2, qp, seq, cr, num_columns=cols)
torch.cuda.synchronize()

# 1) pack buffer equals a direct reference gather (pure copy check)
ref = torch.empty_like(kp)
PAGE = k.shape[1]
logical = torch.arange(cols, device="cuda")
lpage = logical // PAGE; off = logical % PAGE
phys = bt[0, lpage].long()
ref.copy_(k[phys, off, 0])
print("pack_maxerr", (kp.float()-ref.float()).abs().max().item(),
      "pack_bitexact", bool(torch.equal(kp.view(torch.int16), ref.view(torch.int16))))
print("pack_mismatch_cols", int((phys < 0).sum()))

fo = torch.isfinite(old); fn = torch.isfinite(new)
print("visible_equal", bool((vis_o==vis_n).all()),
      "mask_bad", int((fo!=fn).sum()))
finite = fo & fn
maxerr = (old[finite]-new[finite]).abs().max().item()
print("logits_maxerr", maxerr)
print("logits_bitexact", bool(torch.equal(old.view(torch.int32), new.view(torch.int32))))
kk = min(512, cols)
to = old.topk(kk, dim=1).indices; tn = new.topk(kk, dim=1).indices
print("top_same_all", bool((to==tn).all()), "flip_entries", int((to!=tn).sum()))

# 2) end-to-end path: qsa_mqa_paged with packed arg vs without
old2, vo2 = qsa_mqa_paged(qs, k, bt, t2, qp, seq, cr, num_columns=cols)
new2, vn2 = qsa_mqa_paged(qs, k, bt, t2, qp, seq, cr, num_columns=cols, k_packed=kp)
torch.cuda.synchronize()
print("fullpath_bitexact", bool(torch.equal(old2.view(torch.int32), new2.view(torch.int32))),
      "visible_equal", bool((vo2==vn2).all()))
