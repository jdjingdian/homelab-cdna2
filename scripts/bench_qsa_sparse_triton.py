import torch, triton, itertools, sys
from triton.testing import do_bench
from vllm.models.qwen4_exp.amd.ops.qsa import _qsa_sparse_paged_gqa_splitk_kernel as kern

torch.manual_seed(0)
dev = "cuda"
T = 8192            # prefill chunk tokens
NKV = 2             # kv heads
NQ = 16             # query heads
D = 128
GS = NQ // NKV      # group size = 8
TOPK = 2051         # indexer_budget(2048) + compress_ratio(4) - 1
PAGE = 264          # 1056 / 4
TABLE_W = 1024
NBLK = 1024

q = torch.randn(T, NQ, D, dtype=torch.bfloat16, device=dev)
k = torch.randn(NBLK, PAGE, NKV, D, dtype=torch.bfloat16, device=dev)
v = torch.randn(NBLK, PAGE, NKV, D, dtype=torch.bfloat16, device=dev)
idx = torch.randint(0, TABLE_W * PAGE, (T, TOPK), dtype=torch.int32, device=dev)
bt = torch.arange(TABLE_W, dtype=torch.int32, device=dev).reshape(1, TABLE_W)
t2r = torch.zeros(T, dtype=torch.int32, device=dev)
out = torch.empty_like(q)

def launch(bm, bn, warps, stages):
    ntiles = triton.cdiv(TOPK, bn)
    grid = (T, NKV, 1)
    kern[grid](
        q, k, v, idx, bt, t2r, out, out, out,
        q.stride(0), q.stride(1),
        k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2),
        idx.stride(0), bt.stride(0), out.stride(0), out.stride(1),
        T, NBLK, bt.shape[0],
        TOPK=TOPK, PAGE_SIZE=PAGE, PAGE_TABLE_WIDTH=TABLE_W,
        GROUP_SIZE=GS, HEAD_DIM=D, NUM_QUERY_HEADS=NQ,
        NUM_SPLITS=1, NUM_TILES=ntiles, BLOCK_M=bm, BLOCK_N=bn,
        IS_FP8=False, num_warps=warps, num_stages=stages,
    )

configs = [
    (8,64,2,1), (8,64,4,1), (8,64,8,1), (8,64,2,2), (8,64,4,2),
    (8,32,2,1), (8,32,4,1), (8,32,4,2),
    (8,128,4,1), (8,128,8,1), (8,128,4,2),
    (16,64,4,1), (16,64,8,1), (16,128,4,1), (16,128,8,1),
]
print(f"T={T} heads={NQ} kv={NKV} group={GS} topk={TOPK} page={PAGE}", flush=True)
res=[]
for bm,bn,w,s in configs:
    try:
        launch(bm,bn,w,s); torch.cuda.synchronize()
        ms = do_bench(lambda: launch(bm,bn,w,s), warmup=50, rep=200)
        res.append((ms,bm,bn,w,s))
        print(f"BLOCK_M={bm:2d} BLOCK_N={bn:3d} warps={w} stages={s}: {ms:8.3f} ms", flush=True)
    except Exception as e:
        print(f"BLOCK_M={bm:2d} BLOCK_N={bn:3d} warps={w} stages={s}: FAIL {type(e).__name__}: {str(e)[:120]}", flush=True)
print("=== sorted ===", flush=True)
for ms,bm,bn,w,s in sorted(res):
    print(f"{ms:8.3f} ms  M={bm} N={bn} warps={w} stages={s}", flush=True)
