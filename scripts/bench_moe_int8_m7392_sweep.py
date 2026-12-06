#!/usr/bin/env python3
"""Synthetic int8 MoE grouped-GEMM sweep for Qwen4 prefill chunk shapes.

Same math as production `fused_experts_impl`:
E=256, N=512, K=2048, topk=8, per-channel int8 weights (w1/w2 scales) and
dynamic per-token int8 activation quantization.

Targets the real prefill chunks: M=7392 (28 x 264) and M=676 (tail), which
currently resolve (nearest-key) to the 8192 and 512 tuned entries.

Coarse -> refine: tile grid, then GROUP_SIZE_M/num_warps/num_stages, then
ROCm-specific waves_per_eu/matrix_instr_nonkdim/kpack, then a longer
re-benchmark of the finalists.

Usage:
  python bench_moe_int8_m7392_sweep.py --M 7392 --out /tmp/sweep7392.json
"""
import argparse
import itertools
import json
import time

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


def make_inputs(M, seed):
    g = torch.Generator(device=DEV)
    g.manual_seed(seed)
    hidden = torch.randn(M, K, dtype=torch.bfloat16, device=DEV, generator=g)
    tw = torch.rand(M, TOPK, device=DEV, generator=g)
    tw = tw / tw.sum(-1, keepdim=True)
    ti = torch.randint(0, E, (M, TOPK), dtype=torch.int32, device=DEV, generator=g)
    return hidden, tw, ti


def run(cfg, inputs):
    hidden, tw, ti = inputs
    clean = {k: v for k, v in cfg.items() if k != "_name"}
    fm.try_get_optimal_moe_config = lambda *a, **kk: dict(clean)
    return fused_experts_impl(
        hidden, W1, W2, tw, ti, activation="silu",
        use_int8_w8a8=True, per_channel_quant=True,
        w1_scale=W1S, w2_scale=W2S, global_num_experts=E,
    )


def cfg(name, **kw):
    d = dict(GROUP_SIZE_M=8, num_warps=4, num_stages=2,
             waves_per_eu=0, matrix_instr_nonkdim=16, kpack=2)
    d.update(kw)
    d["_name"] = name
    return d


def bench_one(c0, inputs, rep):
    c = dict(c0)
    name = c.pop("_name", "")
    t0 = time.time()
    try:
        run(c, inputs)
        torch.cuda.synchronize()
        ms = float(do_bench(lambda: run(c, inputs), warmup=15, rep=rep,
                            return_mode="median"))
        rec = dict(name=name, cfg=c, ms=ms, ok=True,
                   secs=round(time.time() - t0, 2))
        print(f"  {ms:8.3f} ms  {name:40s}  ({rec['secs']:.1f}s)", flush=True)
    except Exception as e:  # noqa: BLE001
        rec = dict(name=name, cfg=c, ms=None, ok=False,
                   err=f"{type(e).__name__}: {str(e)[:200]}",
                   secs=round(time.time() - t0, 2))
        print(f"  {'FAIL':>8}     {name:40s}  {rec['err']}", flush=True)
    return rec


def dedupe(cfgs):
    seen, out = set(), []
    for c in cfgs:
        key = tuple(sorted((k, v) for k, v in c.items() if k != "_name"))
        if key in seen:
            continue
        seen.add(key)
        out.append(c)
    return out


def stage(fn, inputs, rep, results, records):
    for c in fn():
        rec = bench_one(c, inputs, rep)
        records.append(rec)
        results.append(dict(name=rec["name"], ms=rec["ms"], ok=rec["ok"],
                            cfg=rec["cfg"], err=rec.get("err")))
        if rec["ok"]:
            print(f"  [stage] done {len(records)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--M", type=int, default=7392)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="/tmp/moe_sweep.json")
    ap.add_argument("--repeat-finalists", type=int, default=3)
    args = ap.parse_args()
    M = args.M
    inputs = make_inputs(M, args.seed)

    print(f"E={E} N={N} K={K} M={M} topk={TOPK}", flush=True)

    # ---- clock warmup (first-touch is slow; finalists are re-measured) ----
    warm = cfg("warm_baseline", BLOCK_SIZE_M=64, BLOCK_SIZE_N=64,
               BLOCK_SIZE_K=128, GROUP_SIZE_M=1, num_warps=4, num_stages=2)
    for _ in range(30):
        run(warm, inputs)
    torch.cuda.synchronize()
    print("warmup done", flush=True)

    results, records = [], []

    if M >= 2048:
        # ------------------------------ stage A: tiles ------------------------------
        print("=== stage A: tile grid ===", flush=True)

        def stage_a():
            out = [cfg("BASE_8192entry", BLOCK_SIZE_M=64, BLOCK_SIZE_N=64,
                       BLOCK_SIZE_K=128, GROUP_SIZE_M=1, num_warps=4,
                       num_stages=2, kpack=2)]
            out.append(cfg("REF_4096entry", BLOCK_SIZE_M=128, BLOCK_SIZE_N=128,
                           BLOCK_SIZE_K=64, GROUP_SIZE_M=8, num_warps=8,
                           num_stages=2, kpack=2))
            for bm, bn, bk in itertools.product([32, 64, 128, 256],
                                                [64, 128, 256],
                                                [64, 128, 256]):
                out.append(cfg(f"BM{bm}_BN{bn}_BK{bk}", BLOCK_SIZE_M=bm,
                               BLOCK_SIZE_N=bn, BLOCK_SIZE_K=bk))
            return dedupe(out)

        stage(stage_a, inputs, 60, results, records)
    else:
        # ------------------------------ stage A: tiles ------------------------------
        print("=== stage A: tile grid (small M) ===", flush=True)

        def stage_a():
            out = [cfg("BASE_512entry", BLOCK_SIZE_M=32, BLOCK_SIZE_N=64,
                       BLOCK_SIZE_K=128, GROUP_SIZE_M=8, num_warps=8,
                       num_stages=2, kpack=2)]
            out.append(cfg("REF_1024entry", BLOCK_SIZE_M=64, BLOCK_SIZE_N=128,
                           BLOCK_SIZE_K=128, GROUP_SIZE_M=8, num_warps=8,
                           num_stages=2, kpack=2))
            for bm, bn, bk in itertools.product([16, 32, 64, 128],
                                                [32, 64, 128, 256],
                                                [64, 128, 256]):
                out.append(cfg(f"BM{bm}_BN{bn}_BK{bk}", BLOCK_SIZE_M=bm,
                               BLOCK_SIZE_N=bn, BLOCK_SIZE_K=bk))
            return dedupe(out)

        stage(stage_a, inputs, 100, results, records)

    # ------------------------- stage B: G x warps x stages ----------------------
    okA = sorted([r for r in records if r["ok"]], key=lambda r: r["ms"])
    top_tiles = []
    seen_tiles = set()
    for r in okA:
        c = r["cfg"]
        t = (c["BLOCK_SIZE_M"], c["BLOCK_SIZE_N"], c["BLOCK_SIZE_K"])
        if t in seen_tiles:
            continue
        seen_tiles.add(t)
        top_tiles.append(t)
        if len(top_tiles) == 2:
            break
    print(f"=== stage B: G/w/s on tiles {top_tiles} ===", flush=True)

    def stage_b():
        out = []
        for bm, bn, bk in top_tiles:
            for g, w, s in itertools.product([1, 8, 16, 32], [4, 8], [2, 3, 4]):
                out.append(cfg(f"BM{bm}_BN{bn}_BK{bk}_G{g}_w{w}_s{s}",
                               BLOCK_SIZE_M=bm, BLOCK_SIZE_N=bn,
                               BLOCK_SIZE_K=bk, GROUP_SIZE_M=g,
                               num_warps=w, num_stages=s))
        return dedupe(out)

    stage(stage_b, inputs, 60, results, records)

    # --------------------- stage C: waves / nonkdim / kpack ---------------------
    okB = sorted([r for r in records if r["ok"]], key=lambda r: r["ms"])
    best = okB[0]["cfg"]
    cbest = dict(best)
    tile = (cbest["BLOCK_SIZE_M"], cbest["BLOCK_SIZE_N"], cbest["BLOCK_SIZE_K"])
    cbase = {k: v for k, v in cbest.items()
             if k not in ("waves_per_eu", "matrix_instr_nonkdim", "kpack")}
    print(f"=== stage C: waves/nd/kpack around {best['_name'] if '_name' in best else ''} "
          f"G{cbest['GROUP_SIZE_M']}_w{cbest['num_warps']}_s{cbest['num_stages']} ===",
          flush=True)

    def stage_c():
        out = []
        for waves, nd, kp in itertools.product([0, 2, 4], [16, 32], [1, 2]):
            out.append(cfg(
                f"BM{tile[0]}_BN{tile[1]}_BK{tile[2]}"
                f"_G{cbest['GROUP_SIZE_M']}_w{cbest['num_warps']}"
                f"_s{cbest['num_stages']}_wv{waves}_nd{nd}_kp{kp}",
                BLOCK_SIZE_M=tile[0], BLOCK_SIZE_N=tile[1],
                BLOCK_SIZE_K=tile[2], GROUP_SIZE_M=cbest["GROUP_SIZE_M"],
                num_warps=cbest["num_warps"], num_stages=cbest["num_stages"],
                waves_per_eu=waves, matrix_instr_nonkdim=nd, kpack=kp))
        return out

    stage(stage_c, inputs, 60, results, records)

    # --------------------------- stage D: G fine sweep --------------------------
    okC = sorted([r for r in records if r["ok"]], key=lambda r: r["ms"])
    b2 = okC[0]["cfg"]
    print(f"=== stage D: fine G around {b2} ===", flush=True)

    def stage_d():
        out = []
        for g in [1, 2, 4, 8, 16, 32]:
            out.append(cfg(
                f"BM{b2['BLOCK_SIZE_M']}_BN{b2['BLOCK_SIZE_N']}"
                f"_BK{b2['BLOCK_SIZE_K']}_Gfine{g}_w{b2['num_warps']}"
                f"_s{b2['num_stages']}_wv{b2['waves_per_eu']}"
                f"_nd{b2['matrix_instr_nonkdim']}_kp{b2['kpack']}",
                BLOCK_SIZE_M=b2["BLOCK_SIZE_M"], BLOCK_SIZE_N=b2["BLOCK_SIZE_N"],
                BLOCK_SIZE_K=b2["BLOCK_SIZE_K"], GROUP_SIZE_M=g,
                num_warps=b2["num_warps"], num_stages=b2["num_stages"],
                waves_per_eu=b2["waves_per_eu"],
                matrix_instr_nonkdim=b2["matrix_instr_nonkdim"],
                kpack=b2["kpack"]))
        return out

    stage(stage_d, inputs, 60, results, records)

    # ------------------- finalists: long re-benchmark (median xN) ---------------
    ok = sorted([r for r in records if r["ok"]], key=lambda r: r["ms"])
    finalists = dedupe([dict(r["cfg"], _name=r["name"]) for r in ok[:5]])
    print("=== finalists: long re-benchmark ===", flush=True)
    final = []
    for c in finalists:
        ms_list = []
        for _ in range(args.repeat_finalists):
            rec = bench_one(c, inputs, 400)
            if rec["ok"]:
                ms_list.append(rec["ms"])
        ms_list.sort()
        med = ms_list[len(ms_list) // 2] if ms_list else None
        final.append(dict(name=c["_name"], cfg={k: v for k, v in c.items() if k != "_name"},
                          ms_med=med, ms_all=ms_list))
        print(f"  FINAL {c['_name']:40s} median={med} ms all={ms_list}", flush=True)

    out = dict(M=M, E=E, N=N, K=K, topk=TOPK, seed=args.seed,
               results=results, finalists=final)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)

    print("=== best by stage (top 15) ===", flush=True)
    for r in ok[:15]:
        print(f"  {r['ms']:8.4f} ms  {r['name']}", flush=True)
    print(f"=== finalists by long median ===", flush=True)
    for r in sorted(final, key=lambda x: (x["ms_med"] is None, x["ms_med"])):
        print(f"  {r['ms_med']:8.4f} ms  {r['name']}", flush=True)


if __name__ == "__main__":
    main()
