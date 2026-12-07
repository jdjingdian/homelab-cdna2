"""Validate + time qsa_topk2 against top_k_per_row_decode on the real dump."""
import sys, math, torch

sys.path.insert(0, "/home/magicdian/vllm033/lib/python3.12/site-packages")
from vllm import _custom_ops as ops
from vllm.models.qwen4_exp.amd.ops.qsa import qsa_mqa_paged
from vllm.models.qwen4_exp.amd.ops.qsa_topk2 import qsa_topk2, TopK2Workspace

DEV = "cuda"
d = torch.load("/tmp/qsa_indexer_dump.pt", map_location="cpu")
q = d["q"].to(DEV)
k_cache = d["k_cache"].to(DEV)
page_table = d["page_table"].to(DEV)
token_to_req = d["token_to_req"].to(DEV)
qpos = d["query_positions"].to(DEV)
seqlens = d["sequence_lengths"].to(DEV)
cr = int(d["compress_ratio"])
columns = int(d["columns"])
rows = q.shape[0]
K = 512


def bench(fn, reps=5, warmup=2):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    ts = []
    for _ in range(reps):
        e0.record(); fn(); e1.record(); torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1))
    ts.sort()
    return ts[len(ts) // 2]


logits, vis = qsa_mqa_paged(q, k_cache, page_table, token_to_req, qpos, seqlens, cr, num_columns=columns)
torch.cuda.synchronize()

out_old = torch.empty((rows, K), dtype=torch.int32, device=DEV)
ops.top_k_per_row_decode(logits, 1, vis, out_old, rows, logits.stride(0), logits.stride(1), K)

out_new = torch.full((rows, K), -1, dtype=torch.int32, device=DEV)
ws = TopK2Workspace(rows, DEV)
qsa_topk2(logits, vis, out_new, K, ws)
torch.cuda.synchronize()

# set comparison
oo = out_old.cpu().numpy()
nn = out_new.cpu().numpy()
tot = 0.0
flips = 0
bad_extra = 0
for r in range(rows):
    a = set(oo[r].tolist())
    b = set(nn[r].tolist())
    a.discard(-1); b.discard(-1)
    tot += len(a & b) / max(len(a), 1)
    if a != b:
        flips += 1
    if len(b) != len(a):
        bad_extra += 1
print(f"set overlap {tot/rows:.6f} rows_differ {flips}/{rows} len_mismatch {bad_extra}")
print("count of -1 in old/new:", int((out_old == -1).sum()), int((out_new == -1).sum()))
print("row0 old[:8]", out_old[0, :8].tolist(), "new[:8]", out_new[0, :8].tolist())

# values of the selected sets should be identical scores
def set_scores(idx_row):
    m = idx_row >= 0
    return torch.sort(logits[0][idx_row[m].long()]).values

if flips:
    for r in range(rows):
        if set(oo[r].tolist()) != set(nn[r].tolist()):
            idx = r
            break
    a = logits[idx][out_old[idx].long()].sort().values
    b = logits[idx][out_new[idx].long()].sort().values
    print("first diff row", idx, "max |score set diff|", float((a - b).abs().max()))

t_old = bench(lambda: ops.top_k_per_row_decode(logits, 1, vis, out_old, rows, logits.stride(0), logits.stride(1), K))
t_new = bench(lambda: qsa_topk2(logits, vis, out_new, K, ws))
print(f"topk old {t_old:.3f} ms   new {t_new:.3f} ms   speedup {t_old/t_new:.2f}x")

# per-kernel breakdown
import torch.profiler as prof
with prof.profile(activities=[prof.ProfilerActivity.CUDA]) as p:
    qsa_topk2(logits, vis, out_new, K, ws)
    torch.cuda.synchronize()
print(p.key_averages().table(sort_by="self_cuda_time_total", row_limit=12))
