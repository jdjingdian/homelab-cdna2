#!/usr/bin/env python3
"""Compare the stock per-row QSA indexer with the tiled GEMM scorer."""

import math
import sys
import time

import torch

from vllm.models.qwen4_exp.amd.ops.qsa import qsa_mqa_paged
from vllm.models.qwen4_exp.amd.ops.qsa_indexer_gemm import qsa_indexer_gemm
from vllm.triton_utils import triton

DEV = "cuda"
PAGE = 1056
HEADS = 4
DIM = 128
COMPRESS = 4


def make_case(rows: int, columns: int, ramp: bool):
    pages = triton.cdiv(columns, PAGE) + 2
    q = torch.randn(rows, HEADS, DIM, dtype=torch.bfloat16, device=DEV)
    k = torch.randn(pages, PAGE, 1, DIM, dtype=torch.bfloat16, device=DEV)
    bt = torch.arange(pages, dtype=torch.int32, device=DEV).reshape(1, pages)
    t2r = torch.zeros(rows, dtype=torch.int32, device=DEV)
    seq_len = torch.tensor([columns * COMPRESS], dtype=torch.int32, device=DEV)
    if ramp:
        pos = torch.linspace(
            columns * COMPRESS // 2, columns * COMPRESS - 1, rows,
            dtype=torch.float32, device=DEV,
        ).to(torch.int32)
    else:
        pos = torch.full((rows,), columns * COMPRESS - 1,
                         dtype=torch.int32, device=DEV)
    return q, k, bt, t2r, pos, seq_len


def bench(fn, iters=3):
    for _ in range(1):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1000.0


def main():
    rows = int(sys.argv[1]) if len(sys.argv) > 1 else 512
    columns = int(sys.argv[2]) if len(sys.argv) > 2 else 62000
    ramp = (sys.argv[3] == "ramp") if len(sys.argv) > 3 else False
    q, k, bt, t2r, pos, seq = make_case(rows, columns, ramp)

    ref_logits, ref_vis = qsa_mqa_paged(
        q, k, bt, t2r, pos, seq, COMPRESS, num_columns=columns,
    )
    torch.cuda.synchronize()

    print(f"case rows={rows} cols={columns} ramp={ramp}")
    old_ms = bench(lambda: qsa_mqa_paged(
        q, k, bt, t2r, pos, seq, COMPRESS, num_columns=columns,
    ))
    print(f"  stock : {old_ms:8.2f} ms")

    for bm, bn, warps in [(32, 64, 4), (64, 64, 8), (64, 128, 8), (32, 128, 4)]:
        def run():
            return qsa_indexer_gemm(
                q, k, bt, t2r, pos, seq, COMPRESS, num_columns=columns,
                block_m=bm, block_n=bn, num_warps=warps,
            )
        logits, vis = run()
        torch.cuda.synchronize()
        finite = torch.isfinite(ref_logits) & torch.isfinite(logits)
        maxerr = (ref_logits[finite] - logits[finite]).abs().max().item()
        mask_ok = bool((torch.isfinite(ref_logits) == torch.isfinite(logits)).all())
        vis_ok = bool((ref_vis == vis).all())
        kk = min(512, columns)
        top_ref = ref_logits.topk(kk, dim=1).indices
        top_new = logits.topk(kk, dim=1).indices
        overlap = (top_ref == top_new).float().mean().item()
        ms = bench(run)
        print(f"  BM={bm:2d} BN={bn:3d} w={warps}: {ms:8.2f} ms  "
              f"x{old_ms/ms:5.2f}  maxerr={maxerr:.4f}  "
              f"mask_ok={mask_ok} vis_ok={vis_ok}  top{kk}_same={overlap:.3f}")


if __name__ == "__main__":
    main()
