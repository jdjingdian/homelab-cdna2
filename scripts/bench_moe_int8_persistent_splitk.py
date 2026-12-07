#!/usr/bin/env python3
"""Bench + verify experiment #13: persistent / split-K int8 MoE prototypes."""
import json, statistics, sys
import torch
from triton.testing import do_bench

import vllm.model_executor.layers.fused_moe.fused_moe as fm
from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts_impl

sys.path.insert(0, "/home/magicdian")
import moe_persistent_splitk as mps

DEV = "cuda"
E, NB, K, TOPK = 256, 512, 2048, 8

torch.manual_seed(0)
W1 = torch.randint(-127, 127, (E, 2 * NB, K), dtype=torch.int8, device=DEV)
W2 = torch.randint(-127, 127, (E, K, NB), dtype=torch.int8, device=DEV)
W1S = (torch.rand(E, 2 * NB, device=DEV) + 0.5) * 0.01
W2S = (torch.rand(E, NB, device=DEV) + 0.5) * 0.01

BASE = dict(BLOCK_SIZE_M=128, BLOCK_SIZE_N=256, BLOCK_SIZE_K=128,
            GROUP_SIZE_M=1, num_warps=8, num_stages=2,
            waves_per_eu=0, matrix_instr_nonkdim=16, kpack=2)
M64 = dict(BASE, BLOCK_SIZE_M=64, BLOCK_SIZE_N=128)


def prod(cfg, h, w, t):
    fm.try_get_optimal_moe_config = lambda *a, **kk: dict(cfg)
    return fused_experts_impl(h, W1, W2, w, t, activation="silu",
                              use_int8_w8a8=True, per_channel_quant=True,
                              w1_scale=W1S, w2_scale=W2S, global_num_experts=E)


def bench(fn, rep=300):
    fn(); torch.cuda.synchronize()
    return float(do_bench(fn, warmup=50, rep=rep, return_mode="median"))


def cmp(a, b):
    ab, bb = a.view(torch.int16), b.view(torch.int16)
    return dict(bit=bool(torch.equal(ab, bb)),
                ndiff=int((ab != bb).sum().item()),
                maxabs=float((a.float() - b.float()).abs().max().item()),
                n=int(a.numel()))


def main():
    d = torch.load("/tmp/moe_routing_L20.pt", map_location="cpu")
    hs = d["hidden_states"].to(DEV)
    tw = d["topk_weights"].to(DEV).contiguous()
    ti = d["topk_ids"].to(DEV).to(torch.int32).contiguous()
    print(f"real routing M={hs.shape[0]} topk={ti.shape[1]}", flush=True)

    ref = {128: prod(BASE, hs, tw, ti), 64: prod(M64, hs, tw, ti)}
    tprod = {128: bench(lambda: prod(BASE, hs, tw, ti)),
             64: bench(lambda: prod(M64, hs, tw, ti))}
    print(f"prod BM128/BN256: {tprod[128]:.4f} ms   "
          f"prod BM64/BN128: {tprod[64]:.4f} ms", flush=True)

    rows = []
    # persistent: 2 tile configs x ctas 1,2
    for name, cfg in (("BM128/BN256", BASE), ("BM64/BN128", M64)):
        refc = ref[cfg["BLOCK_SIZE_M"]]
        for ctas in (1, 2, 4):
            try:
                out = mps.fused_experts_proto(hs, W1, W2, tw, ti, W1S, W2S,
                                             mode="persistent", cfg=cfg,
                                             ctas_per_cu=ctas)
                c = cmp(out, refc)
                ms = bench(lambda: mps.fused_experts_proto(
                    hs, W1, W2, tw, ti, W1S, W2S, mode="persistent",
                    cfg=cfg, ctas_per_cu=ctas))
                rows.append((name, f"persistent ctas={ctas}", ms, c))
            except Exception as e:
                rows.append((name, f"persistent ctas={ctas}", None,
                             f"{type(e).__name__}: {str(e)[:100]}"))
    # split-K: BM64/BN128 split 2,4 ; BM128/BN256 split 2
    for name, cfg, sk in (("BM64/BN128", M64, 2), ("BM64/BN128", M64, 4),
                          ("BM128/BN256", BASE, 2)):
        refc = ref[cfg["BLOCK_SIZE_M"]]
        try:
            out = mps.fused_experts_proto(hs, W1, W2, tw, ti, W1S, W2S,
                                         mode="splitk", cfg=cfg, split_k=sk)
            c = cmp(out, refc)
            ms = bench(lambda: mps.fused_experts_proto(
                hs, W1, W2, tw, ti, W1S, W2S, mode="splitk", cfg=cfg, split_k=sk))
            rows.append((name, f"splitK={sk}", ms, c))
        except Exception as e:
            import traceback; traceback.print_exc()
            rows.append((name, f"splitK={sk}", None, f"{type(e).__name__}: {str(e)[:100]}"))

    print("\n=== results (real routing, 200W, do_bench median) ===", flush=True)
    for name, mode, ms, c in rows:
        base = tprod[128] if name.startswith("BM128") else tprod[64]
        if ms is None:
            print(f"{name:12s} {mode:22s} FAIL {c}", flush=True)
            continue
        extra = f"bit={c['bit']} ndiff={c['ndiff']}/{c['n']} maxabs={c['maxabs']:.2e}"
        print(f"{name:12s} {mode:22s} {ms:7.4f} ms "
              f"({100*(base-ms)/base:+5.1f}%) {extra}", flush=True)


if __name__ == "__main__":
    main()
