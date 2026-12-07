#!/usr/bin/env python3
"""MoE BM16/BM32/BM64 tile sweep on REAL routing at 200W (experiment #14).

Grid: BM in {16,32,64} x BN in {128,256} x warps in {4,8}, BK=128, G=1,
stages=2, matrix_instr_nonkdim=16, kpack=2.  M=7392 (full L20 chunk) and
M=676 (fixed-seed subsample of the same dump) are measured separately.

Reports kernel ms (median of alternating long runs), padded-M ratio and the
number of blocks / waves per config (1 CTA/CU on MI210 => waves = blocks/104).

Usage:
  python bench_moe_int8_bm16_bm32_200w.py                # sweep
  python bench_moe_int8_bm16_bm32_200w.py --bitexact \
      --new7392 '<json>' --new676 '<json>'               # bit-equal check
"""
import argparse
import itertools
import json
import math

import torch
from triton.testing import do_bench

import vllm.model_executor.layers.fused_moe.fused_moe as fm
from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts_impl

DEV = "cuda"
E, N, K, TOPK = 256, 512, 2048, 8
DUMP = "/tmp/moe_routing_L20.pt"
CU = 104

torch.manual_seed(0)
W1 = torch.randint(-127, 127, (E, 2 * N, K), dtype=torch.int8, device=DEV)
W2 = torch.randint(-127, 127, (E, K, N), dtype=torch.int8, device=DEV)
W1S = (torch.rand(E, 2 * N, device=DEV) + 0.5) * 0.01
W2S = (torch.rand(E, N, device=DEV) + 0.5) * 0.01

BASE = dict(BLOCK_SIZE_M=64, BLOCK_SIZE_N=128, BLOCK_SIZE_K=128,
            GROUP_SIZE_M=1, num_warps=8, num_stages=2,
            waves_per_eu=0, matrix_instr_nonkdim=16, kpack=2)
REF_OLD = dict(BLOCK_SIZE_M=128, BLOCK_SIZE_N=256, BLOCK_SIZE_K=128,
               GROUP_SIZE_M=1, num_warps=8, num_stages=2,
               waves_per_eu=0, matrix_instr_nonkdim=16, kpack=2)


def run(cfg, hidden, tw, ti):
    fm.try_get_optimal_moe_config = lambda *a, **kk: dict(cfg)
    return fused_experts_impl(
        hidden, W1, W2, tw, ti, activation="silu",
        use_int8_w8a8=True, per_channel_quant=True,
        w1_scale=W1S, w2_scale=W2S, global_num_experts=E,
    )


def bench(cfg, h, w, t, rep):
    try:
        run(cfg, h, w, t)
        torch.cuda.synchronize()
        return float(do_bench(lambda: run(cfg, h, w, t), warmup=50, rep=rep,
                              return_mode="median")), None
    except Exception as e:  # noqa: BLE001
        return None, f"{type(e).__name__}: {str(e)[:120]}"


def counts(ti):
    return torch.bincount(ti.reshape(-1).to(torch.int64), minlength=E).cpu().tolist()


def pad_model(c, bm, bn):
    """padded rows / padding %% / blocks (w13 N=1024, w2 N=512) / waves."""
    nz = [x for x in c if x > 0]
    padded = sum(int(math.ceil(x / bm)) * bm for x in nz)
    raw = sum(nz)
    b13 = sum(int(math.ceil(x / bm)) for x in nz) * math.ceil(2 * N / bn)
    b2 = sum(int(math.ceil(x / bm)) for x in nz) * math.ceil(N / bn)
    return dict(raw=raw, padded=padded, pad_pct=100.0 * (padded - raw) / raw,
                blocks13=b13, blocks2=b2,
                waves13=b13 / CU, waves2=b2 / CU)


def tag(c):
    return (f"BM{c['BLOCK_SIZE_M']}/BN{c['BLOCK_SIZE_N']}/BK{c['BLOCK_SIZE_K']}"
            f"/G{c['GROUP_SIZE_M']}/w{c['num_warps']}/s{c['num_stages']}")


GRID = []
for bm, bn, w in itertools.product((16, 32, 64), (128, 256), (4, 8)):
    c = dict(BASE)
    c.update(BLOCK_SIZE_M=bm, BLOCK_SIZE_N=bn, num_warps=w)
    GRID.append(c)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bitexact", action="store_true")
    ap.add_argument("--new7392", default=None)
    ap.add_argument("--new676", default=None)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--rep", type=int, default=300)
    args = ap.parse_args()

    d = torch.load(DUMP, map_location="cpu")
    hs = d["hidden_states"].to(DEV)
    tw_r = d["topk_weights"].to(DEV).contiguous()
    ti_r = d["topk_ids"].to(DEV).to(torch.int32).contiguous()
    print(f"dump layer={d.get('layer','?')} M={hs.shape[0]}", flush=True)

    cases = {}
    g = torch.Generator(device=DEV)
    g.manual_seed(2024 + 676)
    idx = torch.randperm(hs.shape[0], device=DEV, generator=g)[:676]
    cases[7392] = (hs, tw_r, ti_r)
    cases[676] = (hs[idx].contiguous(), tw_r[idx].contiguous(),
                  ti_r[idx].contiguous())

    if args.bitexact:
        newc = {7392: dict(BASE), 676: dict(BASE)}
        if args.new7392:
            newc[7392] = json.loads(args.new7392)
        if args.new676:
            newc[676] = json.loads(args.new676)
        for M, (h, w, t) in cases.items():
            o = run(dict(BASE), h, w, t)
            n = run(dict(newc[M]), h, w, t)
            ob, nb = o.view(torch.int16), n.view(torch.int16)
            print(f"M={M} OLD={tag(BASE)} NEW={tag(newc[M])}: "
                  f"bit_equal={bool(torch.equal(ob, nb))} "
                  f"maxabs={float((o.float()-n.float()).abs().max().item()):.3e} "
                  f"differing={int((ob != nb).sum().item())}", flush=True)
        return

    results = {}
    for M, (h, w, t) in cases.items():
        c = counts(t)
        nz = [x for x in c if x > 0]
        print(f"\n=== M={M}: {len(t.reshape(-1))} assignments, "
              f"{len(nz)}/{E} experts nonzero, max={max(c)} ===", flush=True)
        for bm in (16, 32, 64, 128):
            pm = pad_model(c, bm, 128)
            print(f"  BM{bm:3d} padded={pm['padded']:6d} "
                  f"({pm['pad_pct']:5.1f}%) blocks13(BN128)={pm['blocks13']:6d} "
                  f"waves13={pm['waves13']:6.1f}", flush=True)

        # clock warmup
        for _ in range(20):
            run(BASE, h, w, t)
        torch.cuda.synchronize()
        base_ms = bench(BASE, h, w, t, 400)[0]
        print(f"  baseline current prod {tag(BASE)}: {base_ms:.4f} ms", flush=True)

        cands = list(GRID)
        if M == 7392:
            cands.append(REF_OLD)
        print(f"  screening {len(cands)} configs (rep=120)...", flush=True)
        scr = []
        for cfg in cands:
            ms, err = bench(cfg, h, w, t, 120)
            if ms is None:
                print(f"    {tag(cfg)}  FAILED {err}", flush=True)
                continue
            scr.append((ms, cfg))
        scr.sort(key=lambda x: x[0])
        print("  screen top 8:", flush=True)
        for ms, cfg in scr[:8]:
            print(f"    {ms:8.4f} {100*(base_ms-ms)/base_ms:+6.1f}%  {tag(cfg)}",
                  flush=True)

        finalists = [cfg for _, cfg in scr[:4]]
        if BASE not in finalists:
            finalists.append(BASE)
        acc = {}
        print(f"  long test (rep={args.rep}, {args.rounds} rounds alternating):",
              flush=True)
        for r in range(args.rounds):
            order = finalists if r % 2 == 0 else finalists[::-1]
            for cfg in order:
                ms, err = bench(cfg, h, w, t, args.rep)
                if ms is None:
                    continue
                acc.setdefault(tag(cfg), []).append(ms)
        rows = sorted((sorted(v)[len(v) // 2], k, v) for k, v in acc.items())
        print("  long median:", flush=True)
        for ms, k, v in rows:
            print(f"    {ms:8.4f} {100*(base_ms-ms)/base_ms:+6.1f}%  {k}  "
                  f"runs={[round(x,4) for x in v]}", flush=True)
        best_ms, best_tag, _ = rows[0]
        results[M] = dict(base_ms=base_ms, best_ms=best_ms, best=best_tag,
                          rows=[(ms, k) for ms, k, _ in rows])
        print(f"  BEST M={M}: {best_tag} {best_ms:.4f} ms "
              f"({100*(base_ms-best_ms)/base_ms:+.1f}% vs current BM64/BN128/w8)",
              flush=True)

    json.dump({str(k): {kk: vv for kk, vv in v.items() if kk != "rows"}
               for k, v in results.items()},
              open("/tmp/moe14_sweep.json", "w"), indent=1)
    print("\nwrote /tmp/moe14_sweep.json", flush=True)


if __name__ == "__main__":
    main()
