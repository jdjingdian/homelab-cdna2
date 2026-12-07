#!/usr/bin/env python3
"""Real-routing MoE tile sweep at 200W (extended: BM 16..128, BK/stages)."""
import itertools, json, sys
import torch
from triton.testing import do_bench

import vllm.model_executor.layers.fused_moe.fused_moe as fm
from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts_impl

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


def run(cfg, hidden, tw, ti):
    fm.try_get_optimal_moe_config = lambda *a, **kk: dict(cfg)
    return fused_experts_impl(
        hidden, W1, W2, tw, ti, activation="silu",
        use_int8_w8a8=True, per_channel_quant=True,
        w1_scale=W1S, w2_scale=W2S, global_num_experts=E,
    )


def bench_one(cfg, h, w, t, rep):
    try:
        run(cfg, h, w, t); torch.cuda.synchronize()
        return float(do_bench(lambda: run(cfg, h, w, t), warmup=40, rep=rep,
                              return_mode="median")), None
    except Exception as e:
        return None, f"{type(e).__name__}: {str(e)[:80]}"


def main():
    d = torch.load("/tmp/moe_routing_L20.pt", map_location="cpu")
    hs = d["hidden_states"].to(DEV)
    tw = d["topk_weights"].to(DEV).contiguous()
    ti = d["topk_ids"].to(DEV).to(torch.int32).contiguous()

    base_ms = bench_one(BASE, hs, tw, ti, 400)[0]
    print(f"BASE BM128/BN256/BK128/G1/w8/s2: {base_ms:.4f} ms", flush=True)

    cands = []
    for bm, bn, bk, g, w, s in itertools.product(
            (16, 32, 64, 128), (64, 128, 256), (64, 128), (1, 8), (4, 8), (2, 3)):
        # LDS sanity: (BM+BN)*BK*stages bytes <= 64KB (int8, 1 byte)
        if (bm + bn) * bk * s > 65536:
            continue
        c = dict(BASE)
        c.update(BLOCK_SIZE_M=bm, BLOCK_SIZE_N=bn, BLOCK_SIZE_K=bk,
                 GROUP_SIZE_M=g, num_warps=w, num_stages=s)
        cands.append(c)
    # dedup
    seen, uniq = set(), []
    for c in cands:
        key = tuple(sorted(c.items()))
        if key not in seen:
            seen.add(key); uniq.append(c)
    print(f"screening {len(uniq)} configs (rep=120)...", flush=True)

    res = []
    for i, c in enumerate(uniq):
        ms, err = bench_one(c, hs, tw, ti, 120)
        tag = f"BM{c['BLOCK_SIZE_M']}/BN{c['BLOCK_SIZE_N']}/BK{c['BLOCK_SIZE_K']}/G{c['GROUP_SIZE_M']}/w{c['num_warps']}/s{c['num_stages']}"
        if ms is not None:
            res.append((ms, c))
        if (i + 1) % 20 == 0:
            print(f"  {i+1}/{len(uniq)}", flush=True)
    res.sort(key=lambda x: x[0])
    print("\ntop 12 screen:", flush=True)
    for ms, c in res[:12]:
        print(f"  {ms:7.4f}  {100*(base_ms-ms)/base_ms:+5.1f}%  "
              f"BM{c['BLOCK_SIZE_M']}/BN{c['BLOCK_SIZE_N']}/BK{c['BLOCK_SIZE_K']}"
              f"/G{c['GROUP_SIZE_M']}/w{c['num_warps']}/s{c['num_stages']}", flush=True)

    # long test top 6 + base, 4 alternating rounds
    cands2 = [c for _, c in res[:6]]
    if BASE not in cands2:
        cands2.append(BASE)
    print("\nlong test (rep=400, 3 rounds alternating median):", flush=True)
    out = {}
    for r in range(3):
        order = cands2 if r % 2 == 0 else cands2[::-1]
        for c in order:
            ms, err = bench_one(c, hs, tw, ti, 400)
            if ms is None:
                continue
            tag = (c['BLOCK_SIZE_M'], c['BLOCK_SIZE_N'], c['BLOCK_SIZE_K'],
                   c['GROUP_SIZE_M'], c['num_warps'], c['num_stages'])
            out.setdefault(tag, []).append(ms)
    rows = sorted(((sorted(v)[len(v)//2], k) for k, v in out.items()))
    for ms, k in rows:
        print(f"  {ms:7.4f}  {100*(base_ms-ms)/base_ms:+5.1f}%  "
              f"BM{k[0]}/BN{k[1]}/BK{k[2]}/G{k[3]}/w{k[4]}/s{k[5]}", flush=True)
    json.dump({str(k): v for k, v in out.items()}, open("/tmp/moe13_sweep.json", "w"), indent=1)


if __name__ == "__main__":
    main()
