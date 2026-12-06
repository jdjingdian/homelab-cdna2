import time, torch
from vllm.models.qwen4_exp.amd.ops.qsa_indexer_gemm import qsa_indexer_gemm
from vllm.models.qwen4_exp.amd.ops.qsa_indexer_pack import (
    qsa_indexer_pack, qsa_indexer_gemm_packed,
)

d = torch.load("/tmp/qsa_indexer_dump.pt", map_location="cuda")
q = d["q"]; k = d["k_cache"]; bt = d["page_table"]
t2r = d["token_to_req"]; qpos = d["query_positions"]; seq = d["sequence_lengths"]
cr = d["compress_ratio"]; cols = d["columns"]

def bench(fn, iters=20, warm=3):
    for _ in range(warm): fn()
    torch.cuda.synchronize(); t0=time.perf_counter()
    for _ in range(iters): fn()
    torch.cuda.synchronize()
    return (time.perf_counter()-t0)/iters*1000.0

for n in (512, 4096):
    sl = slice(q.shape[0]-n, q.shape[0])
    qs=q[sl].contiguous(); t2=t2r[sl].contiguous(); qp=qpos[sl].contiguous()
    kp = qsa_indexer_pack(k, bt, cols); torch.cuda.synchronize()
    cur = bench(lambda: qsa_indexer_gemm(qs,k,bt,t2,qp,seq,cr,num_columns=cols))
    pk  = bench(lambda: qsa_indexer_pack(k,bt,cols))
    ps  = bench(lambda: qsa_indexer_gemm_packed(qs,kp,t2,qp,seq,cr,num_columns=cols))
    for bn in (64,128):
        psb = bench(lambda: qsa_indexer_gemm_packed(qs,kp,t2,qp,seq,cr,num_columns=cols,block_n=bn))
        print(f"rows={n} cols={cols} BN={bn}: packed_scorer={psb:.3f} ms")
    print(f"rows={n} cols={cols}: current_tiled={cur:.3f} ms  pack={pk:.3f} ms  packed_scorer(BN64)={ps:.3f} ms  total={pk+ps:.3f} ms  scorer_speedup={cur/ps:.2f}x")
    # combined one-shot (pack+scorer) end to end
    tot = bench(lambda: qsa_indexer_gemm_packed(qs, qsa_indexer_pack(k,bt,cols), t2,qp,seq,cr,num_columns=cols))
    print(f"  pack+scorer_oneshot={tot:.3f} ms vs current={cur:.3f} ms  speedup={cur/tot:.2f}x")
print("TFLOPS note: flops = 2*rows*heads*dim*cols")
