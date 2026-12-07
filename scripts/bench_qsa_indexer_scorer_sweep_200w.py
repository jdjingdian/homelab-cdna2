#!/usr/bin/env python3
"""Sweep tiles for the tiled QSA indexer scorer at 200W on the real 256K dump.

Experiment #15.  Loads /tmp/qsa_indexer_dump.pt (rows=7392, columns=61056),
takes the first R rows for R in {512, 4096, 7392}, and times the paged scorer
for BM in {32,64,128} x BN in {128,256} x warps in {4,8} x stages in {1,2}.

Baseline for correctness is the deployed config (BM32/BN128/w4, Triton default
stages); logits must be bit-identical (maxerr 0) because tiling does not change
the K reduction order, and the top-512 index sets must match.

Run with the service stopped (exclusive GPU).  Output: JSON + a text table.
"""

from __future__ import annotations

import json
import math
import statistics

import torch

from vllm.models.qwen4_exp.amd.ops.qsa_indexer_gemm import (
    _qsa_indexer_gemm_kernel,
)
from vllm.triton_utils import triton

DUMP = "/tmp/qsa_indexer_dump.pt"
ROWS_TIERS = (512, 4096, 7392)
BMS = (32, 64, 128)
BNS = (128, 256)
WARPS = (4, 8)
STAGES = (1, 2)
# Deployed default: BM32/BN128/w4 with Triton's default num_stages (3).
BASE = (32, 128, 4, None)
ITERS = 20
WARMUP = 5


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


def launch(q, k_cache, page_table, t2r, pos, seq, cr, columns, logits, vis,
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


def time_config(fn, iters=ITERS):
    # L2-sized flush so each measured call starts cold, like consecutive real
    # scorer calls (K is 15.6 MB > 8 MB L2 anyway).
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

    results = []
    for rows in ROWS_TIERS:
        q = q_all[:rows]
        t2r = t2r_all[:rows]
        pos = pos_all[:rows]
        ref_logits = torch.empty((rows, columns), dtype=torch.float32, device="cuda")
        ref_vis = torch.empty(rows, dtype=torch.int32, device="cuda")
        launch(q, k_cache, page_table, t2r, pos, seq, cr, columns,
               ref_logits, ref_vis, *BASE)
        torch.cuda.synchronize()
        print(f"\n=== rows={rows} baseline BM32/BN128/w4 (stages default) ===", flush=True)

        for bm in BMS:
            for bn in BNS:
                for w in WARPS:
                    for s in STAGES:
                        label = f"BM{bm}/BN{bn}/w{w}/s{s}"
                        out = torch.empty((rows, columns), dtype=torch.float32, device="cuda")
                        vis = torch.empty(rows, dtype=torch.int32, device="cuda")
                        try:
                            launch(q, k_cache, page_table, t2r, pos, seq, cr, columns,
                                   out, vis, bm, bn, w, s)
                            torch.cuda.synchronize()
                        except Exception as exc:  # noqa: BLE001
                            print(f"  {label:22s} FAILED: {type(exc).__name__}: "
                                  f"{str(exc)[:120]}", flush=True)
                            results.append(dict(rows=rows, config=label, bm=bm, bn=bn,
                                                warps=w, stages=s, ok=False,
                                                error=str(exc)[:300]))
                            del out, vis
                            continue
                        mask_ok, maxerr, set_ok = correctness(ref_logits, out)
                        vis_ok = bool((vis == ref_vis).all())
                        med, mean, mn = time_config(
                            lambda: launch(q, k_cache, page_table, t2r, pos, seq, cr,
                                           columns, out, vis, bm, bn, w, s))
                        results.append(dict(rows=rows, config=label, bm=bm, bn=bn,
                                            warps=w, stages=s, ok=True,
                                            ms_median=med, ms_mean=mean, ms_min=mn,
                                            mask_ok=mask_ok, maxerr=maxerr,
                                            top512_set_ok=set_ok, vis_ok=vis_ok))
                        print(f"  {label:22s} {med:8.3f} ms  "
                              f"maxerr={maxerr:g} mask={mask_ok} top512={set_ok} "
                              f"vis={vis_ok}", flush=True)
                        del out, vis
        del ref_logits, ref_vis
        torch.cuda.empty_cache()

    # Base timings for relative speed, per rows tier.
    base_ms = {}
    for rows in ROWS_TIERS:
        cand = [r for r in results if r["rows"] == rows and r["ok"]
                and (r["bm"], r["bn"], r["warps"], r["stages"]) == BASE]
        base_ms[rows] = cand[0]["ms_median"] if cand else None

    for r in results:
        if r["ok"] and base_ms.get(r["rows"]):
            r["speedup"] = base_ms[r["rows"]] / r["ms_median"]
            r["gain_pct"] = 100.0 * (r["speedup"] - 1.0)

    out_path = "/tmp/qsa_indexer_scorer_sweep_200w.json"
    with open(out_path, "w") as f:
        json.dump({"base": base_ms, "results": results}, f, indent=1)
    print(f"\nbase_ms={base_ms}\nwrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
