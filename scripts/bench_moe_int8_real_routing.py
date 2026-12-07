#!/usr/bin/env python3
"""MoE grouped-GEMM sweep using REAL Qwen4 routing (topk_ids/topk_weights).

Loads /tmp/moe_routing.pt (dumped from a real 32K prefill by the
MOE_ROUTING_DUMP hook) and benchmarks the production int8 fused_moe path
(E=256, N=512, K=2048, topk=8, per-channel int8 weights, dynamic per-token
int8 activations) at M=7392 and M=676.

The only difference from bench_moe_int8_m7392_sweep.py / _ab.py is the
routing distribution (real, skewed vs uniform random) and the real hidden
states (real per-token magnitudes drive the dynamic quant scale).

Usage:
  python bench_moe_int8_real_routing.py                # full sweep + finalists
  python bench_moe_int8_real_routing.py --bitexact     # old vs new bit-equality
"""
import argparse
import itertools
import json
import statistics

import torch
from triton.testing import do_bench

import vllm.model_executor.layers.fused_moe.fused_moe as fm
from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts_impl

DEV = "cuda"
E, N, K, TOPK = 256, 512, 2048, 8
DUMP = "/tmp/moe_routing_L20.pt"
LAYERS = "/tmp/moe_routing_layers.jsonl"

torch.manual_seed(0)
W1 = torch.randint(-127, 127, (E, 2 * N, K), dtype=torch.int8, device=DEV)
W2 = torch.randint(-127, 127, (E, K, N), dtype=torch.int8, device=DEV)
W1S = (torch.rand(E, 2 * N, device=DEV) + 0.5) * 0.01
W2S = (torch.rand(E, N, device=DEV) + 0.5) * 0.01

OLD = {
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


def mk(name, **kw):
    d = dict(BLOCK_SIZE_M=128, BLOCK_SIZE_N=256, BLOCK_SIZE_K=128,
             GROUP_SIZE_M=1, num_warps=8, num_stages=2,
             waves_per_eu=0, matrix_instr_nonkdim=16, kpack=2)
    d.update(kw)
    d["_name"] = name
    return d


def bench(cfg, hidden, tw, ti, rep):
    try:
        run(cfg, hidden, tw, ti)
        torch.cuda.synchronize()
        return float(do_bench(lambda: run(cfg, hidden, tw, ti),
                              warmup=50, rep=rep, return_mode="median")), None
    except Exception as e:  # noqa: BLE001
        return None, f"{type(e).__name__}: {str(e)[:160]}"


def stats(v):
    v = sorted(v)
    n = len(v)
    return dict(min=v[0], p25=v[n // 4], median=v[n // 2],
                p75=v[(3 * n) // 4], max=v[-1], mean=sum(v) / n)


def routing_stats(ti):
    c = torch.bincount(ti.reshape(-1).to(torch.int64), minlength=E).cpu().tolist()
    s = stats([x for x in c])
    order = sorted(range(E), key=lambda i: -c[i])
    return dict(assignments=len(c) * 1, total=int(sum(c)), **s,
                p90=sorted(c)[int(0.9 * len(c))],
                top10=[(i, c[i]) for i in order[:10]],
                n_nonzero=sum(1 for x in c if x > 0))


CAND_7392 = [mk(f"BM{bm}_BN{bn}_G{g}_w{w}",
                BLOCK_SIZE_M=bm, BLOCK_SIZE_N=bn, GROUP_SIZE_M=g,
                num_warps=w)
              for bm, bn, g, w in itertools.product((64, 128), (128, 256),
                                                    (1, 8), (4, 8))]
CAND_676 = [mk(f"BM{bm}_BN{bn}_G{g}_w{w}",
               BLOCK_SIZE_M=bm, BLOCK_SIZE_N=bn, GROUP_SIZE_M=g,
               num_warps=w)
            for bm, bn, g, w in itertools.product((16, 32, 64, 128),
                                                  (64, 128, 256), (1, 8),
                                                  (4, 8))]


def clean(c):
    return {k: v for k, v in c.items() if k != "_name"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", default=DUMP)
    ap.add_argument("--bitexact", action="store_true")
    ap.add_argument("--cross-layer", action="store_true")
    ap.add_argument("--new7392", default=None)
    ap.add_argument("--new676", default=None)
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--rep", type=int, default=400)
    args = ap.parse_args()

    d = torch.load(args.dump, map_location="cpu")
    layer = d.get("layer", "?")
    hs = d["hidden_states"].to(DEV)
    tw_r = d["topk_weights"].to(DEV).contiguous()
    ti_r = d["topk_ids"].to(DEV).to(torch.int32).contiguous()
    print(f"REAL dump: layer={layer} M={hs.shape[0]} K={hs.shape[1]} "
          f"topk={ti_r.shape[1]}", flush=True)

    # per-layer histograms from the dump run
    try:
        rows = [json.loads(line) for line in open(LAYERS)]
    except FileNotFoundError:
        rows = []
    if rows:
        from collections import Counter, defaultdict
        print("\n=== real routing dump: call shapes ===", flush=True)
        print("  M distribution:", dict(Counter(r["M"] for r in rows)), flush=True)
        by_layer = defaultdict(list)
        for r in rows:
            by_layer[r["layer"]].append(r)
        print("\n=== per-layer real routing, full chunks only (M=7392) ===", flush=True)
        full_counts = []
        for name in sorted(by_layer, key=lambda s: int(s.split(".layers.")[1].split(".")[0])):
            cs = [r for r in by_layer[name] if r["M"] == 7392]
            if not cs:
                continue
            comb = [sum(col) for col in zip(*[r["counts"] for r in cs])]
            st = stats(comb)
            full_counts.append(comb)
            print(f"  {name:<40s} n_calls={len(cs)} min={st['min']:5d} "
                  f"med={st['median']:7.1f} p90={sorted(comb)[int(0.9 * len(comb))]:5d} "
                  f"max={st['max']:5d} nonzero={sum(1 for x in comb if x):3d}",
                  flush=True)
        if full_counts:
            comb = [sum(col) for col in zip(*full_counts)]
            st = stats(comb)
            print(f"  SUM over {len(full_counts)} layers x full chunks: "
                  f"min={st['min']} med={st['median']:.1f} max={st['max']}", flush=True)

    if args.bitexact:
        g = torch.Generator(device=DEV)
        g.manual_seed(2024 + 676)
        idx = torch.randperm(hs.shape[0], device=DEV, generator=g)[:676]
        cases = {
            7392: (hs, tw_r, ti_r),
            676: (hs[idx], tw_r[idx], ti_r[idx]),
        }
        newc = {7392: dict(OLD[7392]), 676: dict(OLD[676])}
        if args.new7392:
            newc[7392] = json.loads(args.new7392)
        if args.new676:
            newc[676] = json.loads(args.new676)
        for M, (h, w, t) in cases.items():
            o = run(clean(OLD[M]), h, w, t)
            n = run(clean(newc[M]), h, w, t)
            ob, nb = o.view(torch.int16), n.view(torch.int16)
            bit_eq = bool(torch.equal(ob, nb))
            maxabs = float((o.float() - n.float()).abs().max().item())
            ndiff = int((ob != nb).sum().item())
            print(f"M={M} OLD={OLD[M]['BLOCK_SIZE_M']}/{OLD[M]['BLOCK_SIZE_N']}"
                  f"/G{OLD[M]['GROUP_SIZE_M']}/w{OLD[M]['num_warps']} "
                  f"NEW={newc[M]['BLOCK_SIZE_M']}/{newc[M]['BLOCK_SIZE_N']}"
                  f"/G{newc[M]['GROUP_SIZE_M']}/w{newc[M]['num_warps']}: "
                  f"bit_equal={bit_eq} maxabs={maxabs:.3e} differing={ndiff}",
                  flush=True)
        return

    out = {"layer": layer, "M": int(hs.shape[0]), "dumped_topk_ids": routing_stats(ti_r),
           "results": {}}

    for M in (7392, 676):
        if M == 7392:
            h, w, t = hs, tw_r, ti_r
        else:
            g = torch.Generator(device=DEV)
            g.manual_seed(2024 + M)
            idx = torch.randperm(hs.shape[0], device=DEV, generator=g)[:M]
            h, w, t = hs[idx].contiguous(), tw_r[idx].contiguous(), ti_r[idx].contiguous()
        rs = routing_stats(t)
        print(f"\n=== M={M} real-routing counts: min={rs['min']} "
              f"med={rs['median']:.1f} p90={rs['p90']} max={rs['max']} "
              f"nonzero={rs['n_nonzero']}/{E} ===", flush=True)
        print(f"    top10 experts {rs['top10']}", flush=True)

        cands = CAND_7392 if M == 7392 else CAND_676
        # make sure the production entry is among the candidates
        names = {c["_name"] for c in cands}
        if "BM128_BN256_G1_w8" not in names and M == 7392:
            cands.append(mk("BM128_BN256_G1_w8"))
        if M == 676 and "BM32_BN128_G1_w4" not in names:
            cands.append(mk("BM32_BN128_G1_w4", BLOCK_SIZE_M=32, BLOCK_SIZE_N=128,
                            GROUP_SIZE_M=1, num_warps=4))

        # clock warmup
        for _ in range(30):
            run(clean(OLD[M]), h, w, t)
        torch.cuda.synchronize()

        # ---- screen (short) ----
        screen = []
        for c in cands:
            ms, err = bench(clean(c), h, w, t, rep=120)
            if ms is not None:
                screen.append((ms, c["_name"], c))
                print(f"  screen {ms:7.4f} ms  {c['_name']}", flush=True)
            else:
                print(f"  screen FAIL     {c['_name']}  {err}", flush=True)
        screen.sort(key=lambda x: x[0])
        finalists = [c for _, _, c in screen[:4]]
        if not any(c["_name"] == "OLD_PROD" for c in finalists):
            finalists.append(mk("OLD_PROD", **{k: v for k, v in OLD[M].items()}))

        # ---- long, interleaved rounds ----
        vals = {c["_name"]: [] for c in finalists}
        for rnd in range(args.rounds):
            for c in finalists:
                ms, err = bench(clean(c), h, w, t, rep=args.rep)
                if ms is not None:
                    vals[c["_name"]].append(ms)
                print(f"  round {rnd} {c['_name']:<20s} {ms}", flush=True)
        final = {k: statistics.median(v) for k, v in vals.items() if v}
        print(f"\n=== M={M} long medians ===", flush=True)
        for k, v in sorted(final.items(), key=lambda kv: kv[1]):
            print(f"  {v:8.4f} ms  {k}", flush=True)
        base = final.get("OLD_PROD")
        for k, v in sorted(final.items(), key=lambda kv: kv[1]):
            gain = (base - v) / base * 100 if base else 0
            print(f"  {k:<20s} {v:8.4f} ms  gain_vs_old={gain:+.2f}%", flush=True)

        out["results"][M] = dict(routing=rs, final_medians=final,
                                 screen={n: x for x, n, _ in [(m, n, c) for m, n, c in screen]})

        # ---- uniform-routing reference for old vs best ----
        gu = torch.Generator(device=DEV)
        gu.manual_seed(777 + M)
        tu = torch.randint(0, E, (M, TOPK), dtype=torch.int32, device=DEV, generator=gu)
        wu = torch.rand(M, TOPK, device=DEV, generator=gu)
        wu = wu / wu.sum(-1, keepdim=True)
        best_name = min(final, key=final.get)
        best_c = next(c for c in finalists if c["_name"] == best_name)
        u = {}
        for nm, c in (("OLD", mk("OLD", **OLD[M])), ("BEST", best_c)):
            ms, _ = bench(clean(c), h, wu, tu, rep=args.rep)
            u[nm] = ms
            print(f"  UNIFORM routing M={M} {nm} ({c['_name']}): {ms:.4f} ms",
                  flush=True)
        out["results"][M]["uniform"] = u

    if args.cross_layer:
        fm_med = out["results"][7392]["final_medians"]
        best_name = min(fm_med, key=fm_med.get)
        best_cfg = next((c for c in CAND_7392 if c["_name"] == best_name),
                        mk(best_name))
        print(f"\n=== cross-layer check: OLD vs {best_name} ===", flush=True)
        for L in (0, 10, 30):
            dl = torch.load(f"/tmp/moe_routing_L{L}.pt", map_location="cpu")
            h2 = dl["hidden_states"].to(DEV)
            w2 = dl["topk_weights"].to(DEV).contiguous()
            t2 = dl["topk_ids"].to(DEV).to(torch.int32).contiguous()
            for _ in range(20):
                run(OLD[7392], h2, w2, t2)
            torch.cuda.synchronize()
            vv = {"OLD": [], best_name: []}
            for _ in range(4):
                for nm, c in (("OLD", OLD[7392]), (best_name, clean(best_cfg))):
                    ms, _ = bench(c, h2, w2, t2, 300)
                    vv[nm].append(ms)
            o = statistics.median(vv["OLD"])
            b = statistics.median(vv[best_name])
            print(f"  L{L}: OLD={o:.4f} ms  {best_name}={b:.4f} ms  "
                  f"gain={100*(o-b)/o:+.2f}%", flush=True)
            out.setdefault("cross_layer", {})[L] = {"old": o, "best": b,
                                                    "best_name": best_name}

    with open("/tmp/moe_real_routing_sweep.json", "w") as f:
        json.dump(out, f, indent=1)
    print("\nwrote /tmp/moe_real_routing_sweep.json", flush=True)


if __name__ == "__main__":
    main()
