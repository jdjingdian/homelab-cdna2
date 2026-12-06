#!/usr/bin/env python3
"""Round 2: curated int8 MoE configs around the round-1 winner for M=7392.

Round 1 (bench_moe_int8_m7392_sweep.py) best was
BM=128 BN=256 BK=128 G1 w8 s2 nd16 kp2 -> 7.246 ms vs 7.749 ms baseline.
Round 2 explores what round 1 could not reach: BK=64 with deeper pipelines,
BLOCK_N=512, num_warps=16, and single-n-tile / single-m-tile shapes.
"""
import json
import time

import torch
from triton.testing import do_bench

import vllm.model_executor.layers.fused_moe.fused_moe as fm
from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts_impl

torch.manual_seed(0)
DEV = "cuda"
E, N, K, TOPK = 256, 512, 2048, 8
M = 7392

W1 = torch.randint(-127, 127, (E, 2 * N, K), dtype=torch.int8, device=DEV)
W2 = torch.randint(-127, 127, (E, K, N), dtype=torch.int8, device=DEV)
W1S = (torch.rand(E, 2 * N, device=DEV) + 0.5) * 0.01
W2S = (torch.rand(E, N, device=DEV) + 0.5) * 0.01

g = torch.Generator(device=DEV)
g.manual_seed(7)
HIDDEN = torch.randn(M, K, dtype=torch.bfloat16, device=DEV, generator=g)
TW = torch.rand(M, TOPK, device=DEV, generator=g)
TW = TW / TW.sum(-1, keepdim=True)
TI = torch.randint(0, E, (M, TOPK), dtype=torch.int32, device=DEV, generator=g)


def run(cfg):
    clean = {k: v for k, v in cfg.items() if k != "_name"}
    fm.try_get_optimal_moe_config = lambda *a, **kk: dict(clean)
    return fused_experts_impl(
        HIDDEN, W1, W2, TW, TI, activation="silu",
        use_int8_w8a8=True, per_channel_quant=True,
        w1_scale=W1S, w2_scale=W2S, global_num_experts=E,
    )


def C(name, bm, bn, bk, gg=1, w=8, s=2, wv=0, nd=16, kp=2):
    return dict(_name=name, BLOCK_SIZE_M=bm, BLOCK_SIZE_N=bn, BLOCK_SIZE_K=bk,
                GROUP_SIZE_M=gg, num_warps=w, num_stages=s,
                waves_per_eu=wv, matrix_instr_nonkdim=nd, kpack=kp)


cfgs = [
    # reference
    C("REF_best_r1", 128, 256, 128, 1, 8, 2),
    # deeper pipelines at BK=64
    C("M128N256K64_G1_w8_s2", 128, 256, 64, 1, 8, 2),
    C("M128N256K64_G1_w8_s3", 128, 256, 64, 1, 8, 3),
    C("M64N256K64_G1_w8_s2", 64, 256, 64, 1, 8, 2),
    C("M64N256K64_G1_w8_s3", 64, 256, 64, 1, 8, 3),
    C("M64N256K64_G8_w8_s3", 64, 256, 64, 8, 8, 3),
    C("M128N128K64_G1_w8_s2", 128, 128, 64, 1, 8, 2),
    C("M128N128K64_G1_w8_s3", 128, 128, 64, 1, 8, 3),
    C("M128N128K64_G1_w8_s4", 128, 128, 64, 1, 8, 4),
    C("M64N128K64_G1_w8_s3", 64, 128, 64, 1, 8, 3),
    C("M64N128K64_G1_w8_s4", 64, 128, 64, 1, 8, 4),
    C("M64N64K64_G1_w8_s3", 64, 64, 64, 1, 8, 3),
    C("M64N64K64_G1_w8_s4", 64, 64, 64, 1, 8, 4),
    C("M64N64K64_G1_w4_s4", 64, 64, 64, 1, 4, 4),
    # single-n-tile shapes
    C("M64N512K32_G1_w8_s2", 64, 512, 32, 1, 8, 2),
    C("M64N512K32_G1_w8_s3", 64, 512, 32, 1, 8, 3),
    C("M64N512K32_G8_w8_s3", 64, 512, 32, 8, 8, 3),
    C("M64N512K64_G1_w8_s1", 64, 512, 64, 1, 8, 1),
    C("M128N512K32_G1_w8_s2", 128, 512, 32, 1, 8, 2),
    C("M128N512K32_G1_w8_s3", 128, 512, 32, 1, 8, 3),
    C("M32N512K64_G1_w8_s1", 32, 512, 64, 1, 8, 1),
    # K=32 / K=256 elsewhere
    C("M128N256K32_G1_w8_s3", 128, 256, 32, 1, 8, 3),
    C("M128N256K32_G1_w8_s4", 128, 256, 32, 1, 8, 4),
    C("M64N256K32_G1_w8_s4", 64, 256, 32, 1, 8, 4),
    C("M64N64K256_G1_w8_s2", 64, 64, 256, 1, 8, 2),
    C("M128N64K256_G1_w8_s2", 128, 64, 256, 1, 8, 2),
    # larger warp counts (accumulator register pressure)
    C("M128N256K128_G1_w16_s2", 128, 256, 128, 1, 16, 2),
    C("M128N256K128_G1_w16_s1", 128, 256, 128, 1, 16, 1),
    C("M256N128K128_G1_w16_s1", 256, 128, 128, 1, 16, 1),
    C("M256N128K64_G1_w16_s1", 256, 128, 64, 1, 16, 1),
    C("M256N128K64_G1_w8_s2", 256, 128, 64, 1, 8, 2),
    # G=1/2 alternates on near-winners
    C("M128N64K128_G1_w8_s2", 128, 64, 128, 1, 8, 2),
    C("M128N128K128_G1_w8_s2", 128, 128, 128, 1, 8, 2),
    C("M64N64K128_G1_w8_s2", 64, 64, 128, 1, 8, 2),
    C("M32N64K128_G1_w8_s2", 32, 64, 128, 1, 8, 2),
    C("M128N256K128_G2_w8_s2", 128, 256, 128, 2, 8, 2),
]


def bench_one(c0, rep):
    c = dict(c0)
    name = c.pop("_name")
    t0 = time.time()
    try:
        run(c)
        torch.cuda.synchronize()
        ms = float(do_bench(lambda: run(c), warmup=15, rep=rep,
                            return_mode="median"))
        print(f"  {ms:8.3f} ms  {name:32s} ({time.time()-t0:.1f}s)", flush=True)
        return dict(name=name, cfg=c, ms=ms, ok=True)
    except Exception as e:  # noqa: BLE001
        print(f"  {'FAIL':>8}     {name:32s} {type(e).__name__}: {str(e)[:120]}",
              flush=True)
        return dict(name=name, cfg=c, ms=None, ok=False,
                    err=f"{type(e).__name__}: {str(e)[:200]}")


def main():
    # warm clocks
    for _ in range(40):
        run({k: v for k, v in cfgs[0].items() if k != "_name"})
    torch.cuda.synchronize()
    print(f"E={E} N={N} K={K} M={M} topk={TOPK}", flush=True)
    res = [bench_one(c, 60) for c in cfgs]
    ok = sorted([r for r in res if r["ok"]], key=lambda r: r["ms"])
    print("=== round2 sorted (top 12) ===", flush=True)
    for r in ok[:12]:
        print(f"  {r['ms']:8.4f} ms  {r['name']}", flush=True)
    # long re-bench top 5
    print("=== round2 finalists (rep=400, x3) ===", flush=True)
    final = []
    for r in ok[:5]:
        c = dict(r["cfg"], _name=r["name"])
        vals = [bench_one(c, 400)["ms"] for _ in range(3)]
        vals = [v for v in vals if v is not None]
        vals.sort()
        med = vals[len(vals) // 2] if vals else None
        final.append(dict(name=r["name"], cfg=r["cfg"], ms_med=med, ms_all=vals))
        print(f"  FINAL {r['name']:32s} median={med} all={vals}", flush=True)
    with open("/tmp/moe_round2_M7392.json", "w") as f:
        json.dump(dict(M=M, results=res, finalists=final), f, indent=1)
    print("=== finalists by median ===", flush=True)
    for r in sorted(final, key=lambda x: (x["ms_med"] is None, x["ms_med"])):
        print(f"  {r['ms_med']:8.4f} ms  {r['name']}", flush=True)


if __name__ == "__main__":
    main()
