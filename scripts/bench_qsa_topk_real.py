"""Microbench: QSA indexer logits + top-k at real 256K shapes (200W, no service)."""
import os, sys, time, math
import torch

sys.path.insert(0, "/home/magicdian/vllm033/lib/python3.12/site-packages")
from vllm import _custom_ops as ops
from vllm.models.qwen4_exp.amd.ops.qsa import qsa_mqa_paged

DEV = "cuda"
torch.cuda.init()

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
print(f"rows={rows} columns={columns} q={tuple(q.shape)} cr={cr}")

visible = torch.minimum((qpos + 1) // cr, seqlens[0] // cr).to(torch.int32)
print("visible min/max", int(visible.min()), int(visible.max()))


def bench(fn, reps=5, warmup=2):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
    ts = []
    for _ in range(reps):
        ev0.record(); fn(); ev1.record(); torch.cuda.synchronize()
        ts.append(ev0.elapsed_time(ev1))
    ts.sort()
    return ts[len(ts) // 2]


# ---- scorer ----
t_scorer = bench(
    lambda: qsa_mqa_paged(q, k_cache, page_table, token_to_req, qpos, seqlens, cr, num_columns=columns)
)
print(f"scorer  {t_scorer:.3f} ms  (writes {rows*columns*4/1e9:.2f} GB)")

logits, visible_blocks = qsa_mqa_paged(
    q, k_cache, page_table, token_to_req, qpos, seqlens, cr, num_columns=columns
)
torch.cuda.synchronize()
print("logits finite frac", float(torch.isfinite(logits).float().mean()))

# ---- old topk ----
block_topk = 512
blocks = torch.empty((rows, block_topk), dtype=torch.int32, device=DEV)
ws = torch.empty((1024 * 1024,), dtype=torch.uint8, device=DEV)


def old_topk():
    ops.top_k_per_row_decode(
        logits, 1, visible_blocks, blocks, rows,
        logits.stride(0), logits.stride(1), block_topk,
    )


t_old = bench(old_topk)
print(f"topk old  {t_old:.3f} ms  (reads {rows*columns*4/1e9:.2f} GB/pass)")
old_blocks = blocks.clone()

# ---- torch reference ----
cols = torch.arange(columns, device=DEV)
masked = logits.masked_fill(cols.unsqueeze(0) >= visible_blocks.unsqueeze(1), float("-inf"))
t_ref = bench(lambda: torch.topk(masked, block_topk, dim=-1), reps=2, warmup=1)
ref_idx = torch.topk(masked, block_topk, dim=-1).indices
print(f"torch topk {t_ref:.3f} ms")


def overlap(a, b):
    tot = 0.0
    flips = 0
    for i in range(0, a.shape[0], 512):
        aa = a[i:i + 512].cpu().numpy()
        bb = b[i:i + 512].cpu().numpy()
        for r in range(aa.shape[0]):
            sa = set(aa[r].tolist())
            sb = set(bb[r].tolist())
            inter = len(sa & sb)
            tot += inter / max(len(sa), 1)
            if inter != 512:
                flips += 1
    return tot / a.shape[0], flips


ov, fl = overlap(old_blocks, ref_idx.int())
print(f"old vs torch topk set overlap {ov:.6f} rows_with_diff {fl}/{rows}")
print("old row0 first8", old_blocks[0, :8].tolist())
print("ref row0 first8", ref_idx[0, :8].tolist())
print("visible row0", int(visible_blocks[0]), "row_last", int(visible_blocks[-1]))
print("rows visible<512", int((visible_blocks < 512).sum().item()))

# ---- full-request simulation (256K, chunk 8192) ----
print("\n--- simulated 256K topk cost ---")
tot = 0.0
samples = []
for start in range(0, 260446, 8192):
    n = min(8192, 260446 - start)
    c = int(math.ceil((start + n) / cr / 128.0) * 128)
    rr = n
    lg = torch.empty((rr, c), dtype=torch.float32, device=DEV).normal_()
    bs = torch.empty((rr, block_topk), dtype=torch.int32, device=DEV)
    vis = torch.full(
        (rr,), min((start + n) // cr, seqlens[0].item() // cr), dtype=torch.int32, device=DEV
    )
    t1 = bench(
        lambda: ops.top_k_per_row_decode(
            lg, 1, vis, bs, rr, lg.stride(0), lg.stride(1), block_topk
        ),
        reps=3, warmup=1,
    )
    tot += t1 * 10
    samples.append((c, rr, t1))
    del lg, bs, vis
    torch.cuda.empty_cache()
print(f"total topk over 10 layers = {tot/1000:.3f} s of 37.9s TTFT = {tot/1000/37.9*100:.2f}%")
for c, rr, t in samples[:2] + samples[-2:]:
    print(f"  cols={c} rows={rr} topk={t:.3f} ms")
