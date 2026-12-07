#!/usr/bin/env python3
"""QSA sparse decode M=2 kernel sweep (CUDA-graph timing, bit check).

MTP N=1 verify is M=2: q rows=2, TOPK=512, production branch is
base_programs<=8 -> BLOCK_N=16, target_splits=64 (capped by tiles), warps=2.
Sweeps BLOCK_N / warps (splits fixed as the wrapper computes it) and checks
bit-equality against the production config.
"""
import torch, triton
from vllm.models.qwen4_exp.amd.ops.qsa import (
    _qsa_sparse_paged_gqa_splitk_kernel as kern,
    _qsa_merge_splitk_kernel as mergek,
)

DEV = "cuda"
ROWS = 2
NQ, NKV, D = 16, 2, 128
GS = NQ // NKV
TOPK = 512
PAGE = 264
TABLE_W = 1024
NBLK = 1024

torch.manual_seed(0)
q = torch.randn(ROWS, NQ, D, dtype=torch.bfloat16, device=DEV)
k = torch.randn(NBLK, PAGE, NKV, D, dtype=torch.bfloat16, device=DEV)
v = torch.randn(NBLK, PAGE, NKV, D, dtype=torch.bfloat16, device=DEV)
idx = torch.randint(0, TABLE_W * PAGE, (ROWS, TOPK), dtype=torch.int32, device=DEV)
bt = torch.arange(TABLE_W, dtype=torch.int32, device=DEV).reshape(1, TABLE_W)
t2r = torch.zeros(ROWS, dtype=torch.int32, device=DEV)
out = torch.empty_like(q)


def splits_for(bn):
    ntiles = triton.cdiv(TOPK, bn)
    max_useful = 1 << (ntiles.bit_length() - 1)
    return max_useful, ntiles


def make(bn, warps):
    ns, ntiles = splits_for(bn)
    po = torch.empty((ns, *q.shape), dtype=torch.float32, device=DEV)
    pl = torch.empty((ns, ROWS, NQ), dtype=torch.float32, device=DEV)

    def launch():
        kern[(ROWS, NKV, ns)](
            q, k, v, idx, bt, t2r, po, pl, out,
            q.stride(0), q.stride(1),
            k.stride(0), k.stride(1), k.stride(2),
            v.stride(0), v.stride(1), v.stride(2),
            idx.stride(0), bt.stride(0), out.stride(0), out.stride(1),
            ROWS, NBLK, bt.shape[0],
            TOPK=TOPK, PAGE_SIZE=PAGE, PAGE_TABLE_WIDTH=TABLE_W,
            GROUP_SIZE=GS, HEAD_DIM=D, NUM_QUERY_HEADS=NQ,
            NUM_SPLITS=ns, NUM_TILES=ntiles, BLOCK_M=16, BLOCK_N=bn,
            IS_FP8=False, num_warps=warps, num_stages=1,
        )
        mergek[(ROWS, NQ)](po, pl, out, out.stride(0), out.stride(1),
                           ROWS, HEAD_DIM=D, NUM_QUERY_HEADS=NQ,
                           NUM_SPLITS=ns,
                           BLOCK_SPLITS=triton.next_power_of_2(ns),
                           num_warps=2, num_stages=1)

    return launch


def graph_time(fn, iters=500):
    for _ in range(20):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    for _ in range(10):
        g.replay()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for _ in range(iters):
        g.replay()
    e.record(); e.synchronize()
    return s.elapsed_time(e) / iters


ref = None
ref_ms = None
print(f"ROWS={ROWS} NQ={NQ} NKV={NKV} TOPK={TOPK} page={PAGE}")
res = []
for bn, w in [(16, 2), (16, 1), (16, 4), (32, 2), (32, 4), (64, 2), (64, 4)]:
    try:
        launch = make(bn, w)
        launch(); torch.cuda.synchronize()
        o = out.clone()
        ms = graph_time(launch)
        ns, nt = splits_for(bn)
        if ref is None:
            ref, ref_ms = o, ms
            print(f"BN{bn} w{w} splits={ns}: {ms*1e3:7.2f} us  (REF)")
        else:
            neq = int((o != ref).sum().item())
            mx = (o.float() - ref.float()).abs().max().item()
            print(f"BN{bn} w{w} splits={ns}: {ms*1e3:7.2f} us  neq={neq} maxabs={mx:.3e}")
        res.append((ms, bn, w, ns))
    except Exception as ex:  # noqa: BLE001
        print(f"BN{bn} w{w}: FAIL {type(ex).__name__}: {str(ex)[:120]}")
res.sort()
print("=== sorted ===")
for ms, bn, w, ns in res:
    print(f"{ms*1e3:7.2f} us  BN{bn} w{w} splits={ns}  ({ref_ms/ms:.3f}x vs ref)")
