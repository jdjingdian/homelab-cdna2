#!/usr/bin/env python3
"""Interleaved sustained A/B of current (nearest-key) vs new MoE configs."""
import json
import statistics

import torch
from triton.testing import do_bench

import vllm.model_executor.layers.fused_moe.fused_moe as fm
from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts_impl

torch.manual_seed(0)
DEV = "cuda"
E, N, K, TOPK = 256, 512, 2048, 8

W1 = torch.randint(-127, 127, (E, 2 * N, K), dtype=torch.int8, device=DEV)
W2 = torch.randint(-127, 127, (E, K, N), dtype=torch.int8, device=DEV)
W1S = (torch.rand(E, 2 * N, device=DEV) + 0.5) * 0.01
W2S = (torch.rand(E, N, device=DEV) + 0.5) * 0.01

OLD = {
    7392: dict(BLOCK_SIZE_M=64, BLOCK_SIZE_N=64, BLOCK_SIZE_K=128,
               GROUP_SIZE_M=1, num_warps=4, num_stages=2,
               waves_per_eu=0, matrix_instr_nonkdim=16, kpack=2),
    676: dict(BLOCK_SIZE_M=32, BLOCK_SIZE_N=64, BLOCK_SIZE_K=128,
              GROUP_SIZE_M=8, num_warps=8, num_stages=2,
              waves_per_eu=0, matrix_instr_nonkdim=16, kpack=2),
}
NEW = {
    7392: dict(BLOCK_SIZE_M=128, BLOCK_SIZE_N=256, BLOCK_SIZE_K=128,
               GROUP_SIZE_M=1, num_warps=8, num_stages=2,
               waves_per_eu=0, matrix_instr_nonkdim=16, kpack=2),
    676: dict(BLOCK_SIZE_M=32, BLOCK_SIZE_N=128, BLOCK_SIZE_K=128,
              GROUP_SIZE_M=1, num_warps=4, num_stages=2,
              waves_per_eu=0, matrix_instr_nonkdim=16, kpack=2),
}


def inputs(M, seed):
    g = torch.Generator(device=DEV)
    g.manual_seed(seed)
    hidden = torch.randn(M, K, dtype=torch.bfloat16, device=DEV, generator=g)
    tw = torch.rand(M, TOPK, device=DEV, generator=g)
    tw = tw / tw.sum(-1, keepdim=True)
    ti = torch.randint(0, E, (M, TOPK), dtype=torch.int32, device=DEV, generator=g)
    return hidden, tw, ti


def run(cfg, inp):
    hidden, tw, ti = inp
    fm.try_get_optimal_moe_config = lambda *a, **kk: dict(cfg)
    return fused_experts_impl(
        hidden, W1, W2, tw, ti, activation="silu",
        use_int8_w8a8=True, per_channel_quant=True,
        w1_scale=W1S, w2_scale=W2S, global_num_experts=E,
    )


out = {}
for M in (7392, 676):
    inp = inputs(M, 99 + M)
    # warm clocks
    for _ in range(40):
        run(OLD[M], inp)
    torch.cuda.synchronize()
    vals = {"old": [], "new": []}
    for rnd in range(7):
        for name, cfg in (("old", OLD[M]), ("new", NEW[M])):
            run(cfg, inp)
            torch.cuda.synchronize()
            ms = float(do_bench(lambda: run(cfg, inp), warmup=50, rep=400,
                                return_mode="median"))
            if rnd > 0:
                vals[name].append(ms)
            print(f"M={M} round={rnd} {name}: {ms:.4f} ms", flush=True)
    old_med = statistics.median(vals["old"])
    new_med = statistics.median(vals["new"])
    out[M] = dict(old=vals["old"], new=vals["new"],
                  old_med=old_med, new_med=new_med,
                  gain_pct=100.0 * (old_med - new_med) / old_med)
    print(f"M={M}: old={old_med:.4f} new={new_med:.4f} "
          f"gain={out[M]['gain_pct']:.2f}%", flush=True)

with open("/tmp/moe_ab_kernel.json", "w") as f:
    json.dump(out, f, indent=1)
