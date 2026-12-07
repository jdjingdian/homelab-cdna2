#!/usr/bin/env python3
"""M=2 int8 MoE tile sweep using 2-row slices of REAL Qwen4 routing.

MTP N=1 target verify is M=2 (D+1). Slices 2 rows from /tmp/moe_routing_L*.pt
(real hidden states + real topk ids/weights) at several offsets per layer, so
the expert distribution is a real decode-step sample.

Usage: python bench_moe_int8_m2.py [--rep 300] [--bitexact]
"""
import argparse
import itertools

import torch
from triton.testing import do_bench

import vllm.model_executor.layers.fused_moe.fused_moe as fm
from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts_impl

DEV = "cuda"
E, N, K, TOPK = 256, 512, 2048, 8
DUMPS = ["/tmp/moe_routing_L0.pt", "/tmp/moe_routing_L10.pt",
         "/tmp/moe_routing_L20.pt", "/tmp/moe_routing_L30.pt"]
OFFSETS = [0]

torch.manual_seed(0)
W1 = torch.randint(-127, 127, (E, 2 * N, K), dtype=torch.int8, device=DEV)
W2 = torch.randint(-127, 127, (E, K, N), dtype=torch.int8, device=DEV)
W1S = (torch.rand(E, 2 * N, device=DEV) + 0.5) * 0.01
W2S = (torch.rand(E, N, device=DEV) + 0.5) * 0.01

CUR = dict(BLOCK_SIZE_M=16, BLOCK_SIZE_N=64, BLOCK_SIZE_K=128,
           GROUP_SIZE_M=1, num_warps=4, num_stages=2,
           waves_per_eu=0, matrix_instr_nonkdim=16, kpack=1)  # JSON "2"
OLD1 = dict(BLOCK_SIZE_M=16, BLOCK_SIZE_N=32, BLOCK_SIZE_K=256,
            GROUP_SIZE_M=8, num_warps=2, num_stages=2,
            waves_per_eu=0, matrix_instr_nonkdim=16, kpack=2)  # JSON "1"


def run(cfg, hidden, tw, ti):
    fm.try_get_optimal_moe_config = lambda *a, **kk: dict(cfg)
    return fused_experts_impl(
        hidden, W1, W2, tw, ti, activation="silu",
        use_int8_w8a8=True, per_channel_quant=True,
        w1_scale=W1S, w2_scale=W2S, global_num_experts=E,
    )


def graph_time(fn, iters=200):
    for _ in range(10):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    for _ in range(5):
        g.replay()
    torch.cuda.synchronize()
    s = torch.cuda.Event(True); e = torch.cuda.Event(True)
    s.record()
    for _ in range(iters):
        g.replay()
    e.record(); e.synchronize()
    return s.elapsed_time(e) / iters


def bench(cfg, cases, rep):
    try:
        out = []
        for hidden, tw, ti in cases:
            out.append(graph_time(lambda: run(cfg, hidden, tw, ti)))
        return sum(out) / len(out), out, None
    except Exception as e:  # noqa: BLE001
        return None, None, f"{type(e).__name__}: {str(e)[:140]}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rep", type=int, default=200)
    ap.add_argument("--bitexact", action="store_true")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    cases = []
    meta = []
    for path in DUMPS:
        d = torch.load(path, map_location="cpu")
        hs = d["hidden_states"]
        tw = d["topk_weights"].to(DEV).contiguous()
        ti = d["topk_ids"].to(DEV).to(torch.int32).contiguous()
        for off in OFFSETS:
            if off + 2 > hs.shape[0]:
                continue
            cases.append((hs[off:off + 2].to(DEV).contiguous(),
                          tw[off:off + 2].contiguous(),
                          ti[off:off + 2].contiguous()))
            hist = torch.bincount(ti[off:off + 2].reshape(-1).to(torch.int64),
                                  minlength=E)
            meta.append((path.split("_")[-1], off,
                         int((hist > 0).sum()),
                         int(hist.max())))
    print(f"M=2 cases: {len(cases)}  (layer, offset, distinct experts, max count)")
    for m in meta:
        print("  ", m)

    base_ms, _, _ = bench(CUR, cases, args.rep)
    old1_ms, _, _ = bench(OLD1, cases, args.rep)
    print(f"\nCURRENT JSON '2' BM16/BN64/BK128/G1/w4/s2/kp1: {base_ms*1e3:8.2f} us")
    print(f"JSON '1' (old nearest)   BM16/BN32/BK256/G8/w2/s2/kp2: {old1_ms*1e3:8.2f} us")

    if args.bitexact:
        ref = [run(CUR, *c) for c in cases]
        torch.cuda.synchronize()

    cands = []
    if args.quick:
        combos = [(16,32,256,8,2,2,2),(16,32,128,1,2,2,2),(16,64,128,1,4,2,2),
                  (16,32,128,8,2,2,2),(16,64,256,8,2,2,2),(16,16,128,1,2,2,2),
                  (16,64,128,8,4,2,2),(16,128,128,1,4,2,2),(16,32,256,1,2,2,2)]
        for bm,bn,bk,g,w,s,kp in combos:
            cfg = dict(BLOCK_SIZE_M=bm, BLOCK_SIZE_N=bn, BLOCK_SIZE_K=bk,
                       GROUP_SIZE_M=g, num_warps=w, num_stages=s,
                       waves_per_eu=0, matrix_instr_nonkdim=16, kpack=kp)
            cands.append((f"BM{bm}_BN{bn}_BK{bk}_G{g}_w{w}_s{s}_kp{kp}", cfg))
    for bm, bn, bk, g, w, s, kp in ([] if args.quick else itertools.product(
            (16,), (32, 64), (128, 256),
            (1, 8), (2,), (2,), (2,))):
        cfg = dict(BLOCK_SIZE_M=bm, BLOCK_SIZE_N=bn, BLOCK_SIZE_K=bk,
                   GROUP_SIZE_M=g, num_warps=w, num_stages=s,
                   waves_per_eu=0, matrix_instr_nonkdim=16, kpack=kp)
        cands.append((f"BM{bm}_BN{bn}_BK{bk}_G{g}_w{w}_s{s}_kp{kp}", cfg))

    print(f"\nsweeping {len(cands)} configs ...", flush=True)
    res = []
    for name, cfg in cands:
        ms, per, err = bench(cfg, cases, args.rep)
        if err:
            continue
        res.append((ms, name, cfg, per))
    res.sort(key=lambda x: x[0])
    print("\n=== top 15 (avg over cases) ===")
    for ms, name, cfg, per in res[:15]:
        print(f"{ms*1e3:8.2f} us  {name}  per-case={[round(p*1e3,1) for p in per]}")

    best_ms, best_name, best_cfg, _ = res[0]
    print(f"\nBEST: {best_name} {best_ms*1e3:.2f} us "
          f"vs current {base_ms*1e3:.2f} us = {base_ms/best_ms:.3f}x")
    import json
    print("BEST_JSON", json.dumps(best_cfg, sort_keys=True))

    if args.bitexact:
        bad = 0
        for i, c in enumerate(cases):
            o = run(best_cfg, *c)
            torch.cuda.synchronize()
            diff = (o.float() - ref[i].float()).abs().max().item()
            neq = int((o != ref[i]).sum().item())
            if neq:
                bad += 1
                print(f"  case{i} neq={neq} maxabs={diff:.3e}")
        print(f"BITEQUAL: {len(cases)-bad}/{len(cases)} cases identical")


if __name__ == "__main__":
    main()
