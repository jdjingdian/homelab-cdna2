#!/usr/bin/env python3
"""Head-stacked QSA indexer scorer benchmark (autoloop experiment #16, 200W).

The deployed scorer makes NUM_HEADS separate ``tl.dot((BM, D), (D, BN))`` calls
and adds the ReLU'd results in head order.  This script tests a head-stacked
variant that packs the heads along the dot M axis, i.e. one
``tl.dot((NUM_HEADS*BM, D), (D, BN))``, then reshapes and sums over heads in the
same order.  The math is identical; only the dot M layout changes.

Variants:
  * "sum"   : head-major stacking, ``tl.sum(reshape(H, BM, BN), axis=0)``
  * "split" : m-major stacking, permute+split and sequential adds so the fp32
              accumulation order is ((d0+d1)+d2)+d3 exactly like production.

Run with the service stopped (exclusive GPU).  Writes JSON + text table.
"""

from __future__ import annotations

import json
import math
import statistics
import sys

import torch

from vllm.models.qwen4_exp.amd.ops.qsa_indexer_gemm import (
    _qsa_indexer_gemm_kernel,
)
from vllm.triton_utils import tl, triton

DUMP = "/tmp/qsa_indexer_dump.pt"
ROWS_TIERS = tuple(int(v) for v in sys.argv[1].split(",")) if len(sys.argv) > 1 \
    else (512, 4096, 7392)
VARIANTS = tuple(sys.argv[2].split(",")) if len(sys.argv) > 2 else ("sum", "split")
BMS = (8, 16, 32)          # per-head query rows -> dot M = 4*BM
BNS = (64, 128)
WARPS = (4, 8)
BASE = (32, 128, 4, None)  # deployed: BM32/BN128/w4, default stages
ITERS = 20
WARMUP = 5


# --------------------------------------------------------------------------- #
# Variant A: head-major stacking + tl.sum(axis=0)
# --------------------------------------------------------------------------- #
@triton.jit
def _heads_sum_kernel(
    q_ptr, k_cache_ptr, page_table_ptr, token_to_req_ptr,
    query_positions_ptr, sequence_lengths_ptr, visible_blocks_ptr, logits_ptr,
    stride_q_row, stride_q_head, stride_q_dim,
    stride_cache_block, stride_cache_token, stride_cache_dim,
    stride_table_page, stride_logits_row,
    num_rows, num_columns, num_pages, score_divisor,
    PAGE_SIZE: tl.constexpr, PAGE_TABLE_WIDTH: tl.constexpr,
    NUM_HEADS: tl.constexpr, HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
) -> None:
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    dims = tl.arange(0, BLOCK_D)
    row_ok = rows < num_rows

    request = tl.load(token_to_req_ptr + rows, mask=row_ok, other=-1)
    req_ok = request >= 0
    query_position = tl.load(query_positions_ptr + rows, mask=row_ok, other=0)
    sequence_length = tl.load(sequence_lengths_ptr)
    visible = tl.minimum(
        (query_position + 1) // COMPRESS_RATIO,
        sequence_length // COMPRESS_RATIO,
    )
    if pid_n == 0:
        tl.store(visible_blocks_ptr + rows, visible, mask=row_ok)

    col_ok = cols < num_columns
    logical_page = cols // PAGE_SIZE
    page_offset = cols % PAGE_SIZE
    col_ok &= logical_page < PAGE_TABLE_WIDTH
    physical_page = tl.load(
        page_table_ptr
        + tl.minimum(logical_page, PAGE_TABLE_WIDTH - 1) * stride_table_page,
        mask=col_ok,
        other=-1,
    )
    col_ok &= (physical_page >= 0) & (physical_page < num_pages)
    safe_page = tl.maximum(physical_page, 0).to(tl.int64)

    keys = tl.load(
        k_cache_ptr
        + safe_page[None, :] * stride_cache_block
        + page_offset[None, :] * stride_cache_token
        + dims[:, None] * stride_cache_dim,
        mask=col_ok[None, :] & (dims[:, None] < HEAD_DIM),
        other=0.0,
    )

    # Head-stacked query rows: stack index r = h * BLOCK_M + m.
    stack = tl.arange(0, NUM_HEADS * BLOCK_M)
    head_id = stack // BLOCK_M
    m_id = stack % BLOCK_M
    q_rows = pid_m * BLOCK_M + m_id
    q_ok = q_rows < num_rows
    qstack = tl.load(
        q_ptr
        + q_rows[:, None] * stride_q_row
        + head_id[:, None] * stride_q_head
        + dims[None, :] * stride_q_dim,
        mask=q_ok[:, None] & (dims[None, :] < HEAD_DIM),
        other=0.0,
    )
    stacked = tl.maximum(tl.dot(qstack, keys, out_dtype=tl.float32), 0.0)
    acc = tl.sum(tl.reshape(stacked, (NUM_HEADS, BLOCK_M, BLOCK_N)), axis=0)
    acc = acc / score_divisor

    valid = (
        row_ok[:, None]
        & req_ok[:, None]
        & col_ok[None, :]
        & (cols[None, :] < visible[:, None])
    )
    out = tl.where(valid, acc, -float("inf"))
    tl.store(
        logits_ptr + rows[:, None] * stride_logits_row + cols[None, :],
        out,
        mask=row_ok[:, None] & (cols[None, :] < num_columns),
    )


# --------------------------------------------------------------------------- #
# Variant B: m-major stacking + permute/split sequential adds
# --------------------------------------------------------------------------- #
@triton.jit
def _heads_split_kernel(
    q_ptr, k_cache_ptr, page_table_ptr, token_to_req_ptr,
    query_positions_ptr, sequence_lengths_ptr, visible_blocks_ptr, logits_ptr,
    stride_q_row, stride_q_head, stride_q_dim,
    stride_cache_block, stride_cache_token, stride_cache_dim,
    stride_table_page, stride_logits_row,
    num_rows, num_columns, num_pages, score_divisor,
    PAGE_SIZE: tl.constexpr, PAGE_TABLE_WIDTH: tl.constexpr,
    NUM_HEADS: tl.constexpr, HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
) -> None:
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    dims = tl.arange(0, BLOCK_D)
    row_ok = rows < num_rows

    request = tl.load(token_to_req_ptr + rows, mask=row_ok, other=-1)
    req_ok = request >= 0
    query_position = tl.load(query_positions_ptr + rows, mask=row_ok, other=0)
    sequence_length = tl.load(sequence_lengths_ptr)
    visible = tl.minimum(
        (query_position + 1) // COMPRESS_RATIO,
        sequence_length // COMPRESS_RATIO,
    )
    if pid_n == 0:
        tl.store(visible_blocks_ptr + rows, visible, mask=row_ok)

    col_ok = cols < num_columns
    logical_page = cols // PAGE_SIZE
    page_offset = cols % PAGE_SIZE
    col_ok &= logical_page < PAGE_TABLE_WIDTH
    physical_page = tl.load(
        page_table_ptr
        + tl.minimum(logical_page, PAGE_TABLE_WIDTH - 1) * stride_table_page,
        mask=col_ok,
        other=-1,
    )
    col_ok &= (physical_page >= 0) & (physical_page < num_pages)
    safe_page = tl.maximum(physical_page, 0).to(tl.int64)

    keys = tl.load(
        k_cache_ptr
        + safe_page[None, :] * stride_cache_block
        + page_offset[None, :] * stride_cache_token
        + dims[:, None] * stride_cache_dim,
        mask=col_ok[None, :] & (dims[:, None] < HEAD_DIM),
        other=0.0,
    )

    # m-major stacking: stack index r = m * NUM_HEADS + h.
    stack = tl.arange(0, BLOCK_M * NUM_HEADS)
    m_id = stack // NUM_HEADS
    head_id = stack % NUM_HEADS
    q_rows = pid_m * BLOCK_M + m_id
    q_ok = q_rows < num_rows
    qstack = tl.load(
        q_ptr
        + q_rows[:, None] * stride_q_row
        + head_id[:, None] * stride_q_head
        + dims[None, :] * stride_q_dim,
        mask=q_ok[:, None] & (dims[None, :] < HEAD_DIM),
        other=0.0,
    )
    stacked = tl.maximum(tl.dot(qstack, keys, out_dtype=tl.float32), 0.0)

    x = tl.reshape(stacked, (BLOCK_M, NUM_HEADS, BLOCK_N))
    x = tl.permute(x, 0, 2, 1)  # (BM, BN, H)
    x = tl.reshape(x, (BLOCK_M, BLOCK_N, 2, 2))
    lo, hi = tl.split(x)          # lo -> (h0, h2), hi -> (h1, h3)
    h0, h2 = tl.split(lo)
    h1, h3 = tl.split(hi)
    acc = ((h0 + h1) + h2) + h3
    acc = acc / score_divisor

    valid = (
        row_ok[:, None]
        & req_ok[:, None]
        & col_ok[None, :]
        & (cols[None, :] < visible[:, None])
    )
    out = tl.where(valid, acc, -float("inf"))
    tl.store(
        logits_ptr + rows[:, None] * stride_logits_row + cols[None, :],
        out,
        mask=row_ok[:, None] & (cols[None, :] < num_columns),
    )


def load_dump():
    d = torch.load(DUMP, map_location="cpu", weights_only=False)
    dev = "cuda"
    q = d["q"].to(dev)
    k_cache = d["k_cache"].to(dev)
    page_table = d["page_table"].to(dev)
    token_to_req = d["token_to_req"].to(dev)
    query_positions = d["query_positions"].to(dev)
    sequence_lengths = d["sequence_lengths"].to(dev)
    return q, k_cache, page_table, token_to_req, query_positions, sequence_lengths, {
        "compress_ratio": int(d["compress_ratio"]),
        "columns": int(d["columns"]),
    }


def launch_base(q, k_cache, page_table, t2r, pos, seq, cr, columns, logits, vis,
                bm, bn, warps, stages):
    grid = (triton.cdiv(q.shape[0], bm), triton.cdiv(columns, bn))
    kw = dict(
        PAGE_SIZE=k_cache.shape[1],
        PAGE_TABLE_WIDTH=page_table.shape[1],
        NUM_HEADS=q.shape[1],
        HEAD_DIM=q.shape[2],
        BLOCK_M=bm,
        BLOCK_N=bn,
        BLOCK_D=triton.next_power_of_2(q.shape[2]),
        COMPRESS_RATIO=cr,
        num_warps=warps,
    )
    if stages is not None:
        kw["num_stages"] = stages
    _qsa_indexer_gemm_kernel[grid](
        q, k_cache, page_table, t2r, pos, seq, vis, logits,
        q.stride(0), q.stride(1), q.stride(2),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(3),
        page_table.stride(1),
        logits.stride(0),
        q.shape[0], columns, k_cache.shape[0], math.sqrt(q.shape[2]),
        **kw,
    )


def launch_heads(kern, q, k_cache, page_table, t2r, pos, seq, cr, columns,
                 logits, vis, bm, bn, warps):
    grid = (triton.cdiv(q.shape[0], bm), triton.cdiv(columns, bn))
    kern[grid](
        q, k_cache, page_table, t2r, pos, seq, vis, logits,
        q.stride(0), q.stride(1), q.stride(2),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(3),
        page_table.stride(1),
        logits.stride(0),
        q.shape[0], columns, k_cache.shape[0], math.sqrt(q.shape[2]),
        PAGE_SIZE=k_cache.shape[1],
        PAGE_TABLE_WIDTH=page_table.shape[1],
        NUM_HEADS=q.shape[1],
        HEAD_DIM=q.shape[2],
        BLOCK_M=bm,
        BLOCK_N=bn,
        BLOCK_D=triton.next_power_of_2(q.shape[2]),
        COMPRESS_RATIO=cr,
        num_warps=warps,
    )


def time_config(fn, iters=ITERS):
    cache = torch.empty(int(256 * 1024 * 1024 // 4), dtype=torch.int32, device="cuda")
    for _ in range(WARMUP):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        cache.zero_()
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        e.synchronize()
        times.append(s.elapsed_time(e))
    del cache
    return statistics.median(times), statistics.mean(times), min(times)


def correctness(ref, out, k=512):
    finite_ref = torch.isfinite(ref)
    finite_out = torch.isfinite(out)
    mask_ok = bool((finite_ref == finite_out).all())
    fin = finite_ref & finite_out
    maxerr = (ref[fin] - out[fin]).abs().max().item() if fin.any() else 0.0
    kk = min(k, ref.shape[1])
    r_idx = ref.topk(kk, dim=1).indices
    o_idx = out.topk(kk, dim=1).indices
    set_ok = bool((r_idx.sort(dim=1).values == o_idx.sort(dim=1).values).all())
    return mask_ok, maxerr, set_ok


def main():
    q_all, k_cache, page_table, t2r_all, pos_all, seq, meta = load_dump()
    cr, columns = meta["compress_ratio"], meta["columns"]
    print(f"dump q={tuple(q_all.shape)} k={tuple(k_cache.shape)} "
          f"pages={tuple(page_table.shape)} columns={columns} cr={cr}", flush=True)

    all_variants = (("sum", _heads_sum_kernel), ("split", _heads_split_kernel))
    variants = tuple(v for v in all_variants if v[0] in VARIANTS)
    results = []

    for rows in ROWS_TIERS:
        q = q_all[:rows]
        t2r = t2r_all[:rows]
        pos = pos_all[:rows]
        ref_logits = torch.empty((rows, columns), dtype=torch.float32, device="cuda")
        ref_vis = torch.empty(rows, dtype=torch.int32, device="cuda")
        launch_base(q, k_cache, page_table, t2r, pos, seq, cr, columns,
                    ref_logits, ref_vis, *BASE)
        torch.cuda.synchronize()
        base_med, base_mean, base_min = time_config(
            lambda: launch_base(q, k_cache, page_table, t2r, pos, seq, cr,
                                columns, ref_logits, ref_vis, *BASE))
        print(f"\n=== rows={rows} base BM32/BN128/w4 = {base_med:.3f} ms ===",
              flush=True)
        results.append(dict(rows=rows, kind="base", config="BM32/BN128/w4",
                            bm=32, bn=128, warps=4,
                            ms_median=base_med, ms_mean=base_mean, ms_min=base_min))

        for vname, kern in variants:
            for bm in BMS:
                for bn in BNS:
                    for w in WARPS:
                        label = f"[{vname}] BM{bm}/BN{bn}/w{w}"
                        out = torch.empty((rows, columns), dtype=torch.float32,
                                          device="cuda")
                        vis = torch.empty(rows, dtype=torch.int32, device="cuda")
                        try:
                            launch_heads(kern, q, k_cache, page_table, t2r, pos,
                                         seq, cr, columns, out, vis, bm, bn, w)
                            torch.cuda.synchronize()
                        except Exception as exc:  # noqa: BLE001
                            print(f"  {label:26s} FAILED: {type(exc).__name__}: "
                                  f"{str(exc)[:100]}", flush=True)
                            results.append(dict(rows=rows, kind=vname, config=label,
                                                bm=bm, bn=bn, warps=w, ok=False,
                                                error=str(exc)[:300]))
                            del out, vis
                            continue
                        mask_ok, maxerr, set_ok = correctness(ref_logits, out)
                        vis_ok = bool((vis == ref_vis).all())
                        med, mean, mn = time_config(
                            lambda: launch_heads(kern, q, k_cache, page_table, t2r,
                                                 pos, seq, cr, columns, out, vis,
                                                 bm, bn, w))
                        gain = 100.0 * (base_med / med - 1.0)
                        results.append(dict(rows=rows, kind=vname, config=label,
                                            bm=bm, bn=bn, warps=w, ok=True,
                                            ms_median=med, ms_mean=mean, ms_min=mn,
                                            gain_pct=gain, mask_ok=mask_ok,
                                            maxerr=maxerr, top512_set_ok=set_ok,
                                            vis_ok=vis_ok))
                        print(f"  {label:26s} {med:8.3f} ms  gain={gain:+6.1f}%  "
                              f"maxerr={maxerr:g} mask={mask_ok} top512={set_ok} "
                              f"vis={vis_ok}", flush=True)
                        del out, vis
        del ref_logits, ref_vis
        torch.cuda.empty_cache()

    tag = "-".join(str(r) for r in ROWS_TIERS)
    out_path = f"/tmp/qsa_indexer_headstack_200w_{tag}.json"
    with open(out_path, "w") as f:
        json.dump({"results": results}, f, indent=1)
    print(f"\nwrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
