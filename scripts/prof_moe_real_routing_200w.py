#!/usr/bin/env python3
"""MoE real-routing profile: padding/wave model, kernel breakdown, Triton metadata."""
import json, math, sys
import torch
from triton.testing import do_bench

import vllm.model_executor.layers.fused_moe.fused_moe as fm
from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts_impl
from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size

DEV = "cuda"
E, NB, K, TOPK = 256, 512, 2048, 8
DUMP = "/tmp/moe_routing_L20.pt"
CU = 104

torch.manual_seed(0)
W1 = torch.randint(-127, 127, (E, 2 * NB, K), dtype=torch.int8, device=DEV)
W2 = torch.randint(-127, 127, (E, K, NB), dtype=torch.int8, device=DEV)
W1S = (torch.rand(E, 2 * NB, device=DEV) + 0.5) * 0.01
W2S = (torch.rand(E, NB, device=DEV) + 0.5) * 0.01

CUR = dict(BLOCK_SIZE_M=128, BLOCK_SIZE_N=256, BLOCK_SIZE_K=128,
           GROUP_SIZE_M=1, num_warps=8, num_stages=2,
           waves_per_eu=0, matrix_instr_nonkdim=16, kpack=2)


def run(cfg, hidden, tw, ti):
    fm.try_get_optimal_moe_config = lambda *a, **kk: dict(cfg)
    return fused_experts_impl(
        hidden, W1, W2, tw, ti, activation="silu",
        use_int8_w8a8=True, per_channel_quant=True,
        w1_scale=W1S, w2_scale=W2S, global_num_experts=E,
    )


def bench(fn, rep=400, warmup=50):
    fn(); torch.cuda.synchronize()
    return float(do_bench(fn, warmup=warmup, rep=rep, return_mode="median"))


def main():
    d = torch.load(DUMP, map_location="cpu")
    hs = d["hidden_states"].to(DEV)
    tw = d["topk_weights"].to(DEV).contiguous()
    ti = d["topk_ids"].to(DEV).to(torch.int32).contiguous()
    M = hs.shape[0]
    print(f"dump layer={d.get('layer')} M={M} K={K} topk={ti.shape[1]}", flush=True)

    c = torch.bincount(ti.reshape(-1).to(torch.int64), minlength=E).cpu()
    counts = c.tolist()
    tot = sum(counts)
    srt = sorted(counts)
    print(f"assignments={tot} nonzero={sum(1 for x in counts if x)} "
          f"median={srt[E//2]} p90={srt[int(0.9*E)]} max={srt[-1]} "
          f"top10={sorted(counts, reverse=True)[:10]}", flush=True)
    for thr in (2, 16, 32, 64, 128):
        print(f"  experts with count<={thr}: {sum(1 for x in counts if 0 < x <= thr)}", flush=True)

    print("\n=== padding / block / wave model (M=%d, topk=%d) ===" % (M, TOPK), flush=True)
    print(f"{'BM':>4} {'padded_rows':>12} {'pad%':>7} "
          f"{'w13_blocks':>11} {'w2_blocks':>10} {'waves_w13':>10} {'tail%':>7}", flush=True)
    for BM in (16, 32, 64, 128, 256):
        padded = sum(((x + BM - 1) // BM) * BM for x in counts)
        tiles = sum((x + BM - 1) // BM for x in counts)
        b1 = tiles * (2 * NB // 256)   # current BN=256 for w13 (N=1024)
        b2 = tiles * (NB // 256)
        w1 = b1 / CU
        tail = (math.ceil(w1) - w1) / math.ceil(w1) * 100
        print(f"{BM:>4} {padded:>12} {(padded-tot)/tot*100:>6.1f}% "
              f"{b1:>11} {b2:>10} {w1:>10.2f} {tail:>6.1f}%", flush=True)

    padded128 = sum(((x + 127) // 128) * 128 for x in counts)
    flops = 2.0 * tot * (2 * NB * K + NB * K) + 0  # useful
    flops_pad = 2.0 * padded128 * (2 * NB * K + NB * K)
    print(f"\nuseful GFLOP/call={flops/1e9:.1f}  padded(128)={flops_pad/1e9:.1f}", flush=True)

    print("\n=== timings (200W, do_bench median, real routing) ===", flush=True)
    t_full = bench(lambda: run(CUR, hs, tw, ti))
    print(f"fused_experts_impl total: {t_full:.4f} ms  "
          f"useful={flops/t_full/1e9:.1f} TFLOPS padded={flops_pad/t_full/1e9:.1f} TFLOPS", flush=True)

    # torch profiler kernel breakdown over 10 iterations
    from torch.profiler import profile, ProfilerActivity
    run(CUR, hs, tw, ti); torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(10):
            run(CUR, hs, tw, ti)
        torch.cuda.synchronize()
    ev = prof.key_averages()
    rows = []
    for e in ev:
        dev = getattr(e, "self_device_time_total", 0) or 0
        cnt = getattr(e, "count", 0) or 0
        if dev > 0:
            rows.append((dev / 10.0 / 1000.0, cnt / 10.0, e.key))
    rows.sort(reverse=True)
    print("kernel breakdown (ms per fused_experts_impl call):", flush=True)
    for ms, cnt, name in rows[:12]:
        print(f"  {ms:8.3f} ms  n={cnt:5.1f}  {name[:70]}", flush=True)

    # Triton compiled kernel metadata (shared mem, regs)
    try:
        dev_caches = fm.fused_moe_kernel.device_caches
        for dev, cache in dev_caches.items():
            for key, k in list(cache[0].items()):
                md = k.metadata
                print(f"kernel meta: shared={getattr(md,'shared',None)} "
                      f"regs={getattr(k,'n_regs',lambda: None)()} "
                      f"spills={getattr(k,'n_spills',lambda: None)()} "
                      f"warps={getattr(md,'num_warps',None)}", flush=True)
    except Exception as e:
        print("metadata introspection failed:", repr(e), flush=True)


if __name__ == "__main__":
    main()
