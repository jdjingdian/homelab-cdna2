"""torch.profiler breakdown of one full 256K indexer-selection pass (1 layer)."""
import sys, math, torch

sys.path.insert(0, "/home/magicdian/vllm033/lib/python3.12/site-packages")
from vllm.models.qwen4_exp.amd.ops.qsa import qsa_select_paged_tokens

DEV = "cuda"
d = torch.load("/tmp/qsa_indexer_dump.pt", map_location="cpu")
q = d["q"].to(DEV); kc = d["k_cache"].to(DEV); pt = d["page_table"].to(DEV)
t2r = d["token_to_req"].to(DEV); qpos = d["query_positions"].to(DEV); sl = d["sequence_lengths"].to(DEV)
cr = int(d["compress_ratio"]); rows = q.shape[0]
out = torch.empty((rows, 2048 + cr - 1), dtype=torch.int32, device=DEV)

args = []
for start in range(0, 260446, 8192):
    n = min(8192, 260446 - start)
    c = int(math.ceil((start + n) / cr / 128.0) * 128)
    args.append((c, qpos.clamp(max=c * 4 - 1).contiguous(), torch.tensor([c * 4], dtype=torch.int32, device=DEV)))


def one_pass():
    for c, qp2, sl2 in args:
        qsa_select_paged_tokens(q, kc, pt, t2r, qp2, sl2, 2048, cr, out=out, num_columns=c)


one_pass(); torch.cuda.synchronize()
import torch.profiler as prof
with prof.profile(activities=[prof.ProfilerActivity.CUDA]) as p:
    one_pass()
    torch.cuda.synchronize()
print(p.key_averages().table(sort_by="self_cuda_time_total", row_limit=14))
