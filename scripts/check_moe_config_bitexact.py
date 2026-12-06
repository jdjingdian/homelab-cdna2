#!/usr/bin/env python3
"""Bit-exactness check: old (nearest-key) vs new dedicated MoE config.

Uses identical weights/scales/inputs; int8 dot accumulates in int32, so any
tile/GROUP order must produce identical bf16 output. Also prints the config
that the tuned JSON (VLLM_TUNED_CONFIG_FOLDER) resolves for M=7392 / M=676.
"""
import argparse

import torch

import vllm.model_executor.layers.fused_moe.fused_moe as fm
from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts_impl

torch.manual_seed(0)
DEV = "cuda"
E, N, K, TOPK = 256, 512, 2048, 8

W1 = torch.randint(-127, 127, (E, 2 * N, K), dtype=torch.int8, device=DEV)
W2 = torch.randint(-127, 127, (E, K, N), dtype=torch.int8, device=DEV)
W1S = (torch.rand(E, 2 * N, device=DEV) + 0.5) * 0.01
W2S = (torch.rand(E, N, device=DEV) + 0.5) * 0.01

ORIG_TRY = fm.try_get_optimal_moe_config

OLD = {
    7392: dict(BLOCK_SIZE_M=64, BLOCK_SIZE_N=64, BLOCK_SIZE_K=128,
               GROUP_SIZE_M=1, num_warps=4, num_stages=2,
               waves_per_eu=0, matrix_instr_nonkdim=16, kpack=2),   # "8192" entry
    676: dict(BLOCK_SIZE_M=32, BLOCK_SIZE_N=64, BLOCK_SIZE_K=128,
              GROUP_SIZE_M=8, num_warps=8, num_stages=2,
              waves_per_eu=0, matrix_instr_nonkdim=16, kpack=2),    # "512" entry
}
NEW = {
    7392: dict(BLOCK_SIZE_M=128, BLOCK_SIZE_N=256, BLOCK_SIZE_K=128,
               GROUP_SIZE_M=1, num_warps=8, num_stages=2,
               waves_per_eu=0, matrix_instr_nonkdim=16, kpack=2),
    676: dict(BLOCK_SIZE_M=32, BLOCK_SIZE_N=128, BLOCK_SIZE_K=128,
              GROUP_SIZE_M=1, num_warps=4, num_stages=2,
              waves_per_eu=0, matrix_instr_nonkdim=16, kpack=2),
}


def run(cfg, hidden, tw, ti):
    fm.try_get_optimal_moe_config = lambda *a, **kk: dict(cfg)
    return fused_experts_impl(
        hidden, W1, W2, tw, ti, activation="silu",
        use_int8_w8a8=True, per_channel_quant=True,
        w1_scale=W1S, w2_scale=W2S, global_num_experts=E,
    )


def inputs(M, seed):
    g = torch.Generator(device=DEV)
    g.manual_seed(seed)
    hidden = torch.randn(M, K, dtype=torch.bfloat16, device=DEV, generator=g)
    tw = torch.rand(M, TOPK, device=DEV, generator=g)
    tw = tw / tw.sum(-1, keepdim=True)
    ti = torch.randint(0, E, (M, TOPK), dtype=torch.int32, device=DEV, generator=g)
    return hidden, tw, ti


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json-check", action="store_true")
    ap.add_argument("--M", type=int, nargs="*", default=[7392, 676])
    ap.add_argument("--new676", type=str, default=None,
                    help="JSON blob for the new 676 config")
    args = ap.parse_args()

    if args.new676:
        NEW[676] = __import__("json").loads(args.new676)

    for M in args.M:
        hidden, tw, ti = inputs(M, 1234 + M)
        o = run(OLD[M], hidden, tw, ti)
        n = run(NEW[M], hidden, tw, ti)
        torch.cuda.synchronize()
        ob = o.view(torch.int16)
        nb = n.view(torch.int16)
        bit_eq = bool(torch.equal(ob, nb))
        val_eq = bool(torch.equal(o, n))
        maxabs = float((o.float() - n.float()).abs().max().item())
        n_diff = int((ob != nb).sum().item())
        print(f"M={M}: bit_equal={bit_eq} value_equal={val_eq} "
              f"maxabs={maxabs:.3e} differing_elements={n_diff}", flush=True)
        if not bit_eq:
            idx = (ob != nb).nonzero()[:5]
            for i in idx:
                i = tuple(i.tolist())
                print("   diff at", i, "old", o[i].item(), "new", n[i].item(),
                      flush=True)

    if args.json_check:
        import os
        fm.try_get_optimal_moe_config = ORIG_TRY
        print("VLLM_TUNED_CONFIG_FOLDER =", os.environ.get("VLLM_TUNED_CONFIG_FOLDER"))
        for M in list(args.M) + [512, 700, 1024, 8192]:
            cfg = fm.try_get_optimal_moe_config(
                W1.shape, W2.shape, TOPK, None, M
            )
            tag = ""
            if M in NEW:
                exp = dict(NEW[M])
                got = {k: cfg[k] for k in exp}
                tag = f"  matches_new={got == exp}"
            print(f"resolved M={M}: {cfg}{tag}", flush=True)


if __name__ == "__main__":
    main()
