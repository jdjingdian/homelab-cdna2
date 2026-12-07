"""A/B: sequential vs pipelined QSA indexer selection at 256K shapes."""
import sys, math, torch

sys.path.insert(0, "/home/magicdian/vllm033/lib/python3.12/site-packages")
from vllm.models.qwen4_exp.amd.ops.qsa import qsa_select_paged_tokens
from vllm.models.qwen4_exp.amd.ops.qsa_topk_pipeline import qsa_select_paged_tokens_pipelined

DEV = "cuda"
d = torch.load("/tmp/qsa_indexer_dump.pt", map_location="cpu")
q = d["q"].to(DEV)
k_cache = d["k_cache"].to(DEV)
page_table = d["page_table"].to(DEV)
token_to_req = d["token_to_req"].to(DEV)
qpos = d["query_positions"].to(DEV)
seqlens = d["sequence_lengths"].to(DEV)
cr = int(d["compress_ratio"])
rows = q.shape[0]

CH = 8192
chunks = []
for start in range(0, 260446, CH):
    n = min(CH, 260446 - start)
    c = int(math.ceil((start + n) / cr / 128.0) * 128)
    chunks.append((n, c))
print("chunks", len(chunks), "max cols", max(c for _, c in chunks), "rows", rows)

out_a = torch.empty((rows, 2048 + cr - 1), dtype=torch.int32, device=DEV)
out_b = torch.empty((rows, 2048 + cr - 1), dtype=torch.int32, device=DEV)

# per-chunk synthetic positions: visible must stay within the scored columns
chunk_args = []
for n, c in chunks:
    qp2 = qpos.clamp(max=c * 4 - 1).contiguous()
    sl2 = torch.tensor([c * 4], dtype=torch.int32, device=DEV)
    chunk_args.append((n, c, qp2, sl2))


def seq(layers=10):
    for _ in range(layers):
        for n, c, qp2, sl2 in chunk_args:
            qsa_select_paged_tokens(
                q, k_cache, page_table, token_to_req, qp2, sl2,
                2048, cr, out=out_a, num_columns=c,
            )


def pipe(layers=10):
    for _ in range(layers):
        for n, c, qp2, sl2 in chunk_args:
            qsa_select_paged_tokens_pipelined(
                q, k_cache, page_table, token_to_req, qp2, sl2,
                2048, cr, out=out_b, num_columns=c,
            )


def bench(fn, reps=3, warmup=1):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        e0.record(); fn(); e1.record(); torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1))
    ts.sort()
    return ts[len(ts) // 2]


# correctness of the pipelined path (sets, any order)
out_a.zero_(); out_b.zero_()
n, c, qp2, sl2 = chunk_args[-1]
qsa_select_paged_tokens(q, k_cache, page_table, token_to_req, qp2, sl2, 2048, cr, out=out_a, num_columns=c)
qsa_select_paged_tokens_pipelined(q, k_cache, page_table, token_to_req, qp2, sl2, 2048, cr, out=out_b, num_columns=c)
torch.cuda.synchronize()
print("identical outputs:", bool(torch.equal(out_a, out_b)))

t_seq = bench(seq)
t_pipe = bench(pipe)
print(f"sequential 10 layers: {t_seq/1000:.3f} s")
print(f"pipelined  10 layers: {t_pipe/1000:.3f} s")
print(f"saving {t_seq - t_pipe:.1f} ms = {(t_seq-t_pipe)/t_seq*100:.1f}% of indexer selection")
print(f"as share of 37.9s TTFT: {(t_seq-t_pipe)/37900*100:.2f}%")
