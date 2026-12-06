"""Long-context sweep for the tile-union QSA prefill kernel.

Builds synthetic top-k selections at T=7392 with a controlled per-tile union
size (union / row ratio of 1.0x, 1.5x, 2.0x) for R in {2,4}, then sweeps
BN x warps x stages.  Optionally re-checks configs on the real 2112 row
/tmp/qsa_l3.pt dump.

Run (service may stay up; the working set is ~0.7 GB):
  ~/vllm033/bin/python bench_qsa_union_longctx.py sweep
  ~/vllm033/bin/python bench_qsa_union_longctx.py real [r bn w] ...
"""

import os
import sys

import torch
from triton.testing import do_bench

import vllm.models.qwen4_exp.amd.ops.qsa as qsa_mod
import vllm.models.qwen4_exp.amd.ops.qsa_union as qu

dev = "cuda"
torch.manual_seed(0)

T = int(os.environ.get("BENCH_T", "7392"))
NQ, NKV, D, G = 16, 2, 256, 8
PAGE = 1056
TABLE_W = 64          # 64 logical pages -> 67,584 addressable tokens
NBLK = 64
NB = 512              # blocks selected per row (2048 tokens)

SCATTER = os.environ.get("BENCH_SCATTER") == "1"
SPREAD = int(os.environ.get("BENCH_SPREAD", "16384"))  # block-id range in scatter mode
_k = torch.randn(NBLK, PAGE, NKV, D, dtype=torch.bfloat16, device=dev)
_v = torch.randn(NBLK, PAGE, NKV, D, dtype=torch.bfloat16, device=dev)
k, v = _k, _v
v = torch.randn(NBLK, PAGE, NKV, D, dtype=torch.bfloat16, device=dev)
_btid = torch.arange(TABLE_W, dtype=torch.long, device=dev)
if SCATTER:
    # Random logical-page -> physical-page mapping: the gather then misses L2
    # the way a long-context request does (pages scattered over the cache).
    _btid = torch.randperm(NBLK, device=dev)[_btid % NBLK]
bt = _btid.to(torch.int32).reshape(1, TABLE_W)
t2r = torch.zeros(T, dtype=torch.int32, device=dev)
q = torch.randn(T, NQ, D, dtype=torch.bfloat16, device=dev)


def make_indices(s_shared: int, u_unique: int, r: int) -> torch.Tensor:
    """[T, 2051] logical indices: 512 blocks (x4) + 3 real tail tokens."""
    nt = T // r
    assert s_shared + u_unique == NB
    blocks = torch.empty((nt, r, NB), dtype=torch.int64, device=dev)
    if SCATTER:
        # Each tile draws s_shared common blocks plus u_unique per-row blocks
        # from a random spread over the whole 16,384-block logical range, so a
        # tile's union is scattered across physical pages (long-context shape).
        need = s_shared + r * u_unique
        for tile in range(0, nt, 2048):
            end = min(tile + 2048, nt)
            n = end - tile
            keys = torch.rand((n, need), device=dev)
            ids = (torch.argsort(keys, dim=1) * 7919 + torch.arange(tile, end, device=dev)[:, None]) % SPREAD
            shared = ids[:, None, :s_shared].expand(n, r, s_shared)
            uniq = ids[:, s_shared:].reshape(n, r, u_unique)
            blocks[tile:end] = torch.cat([shared, uniq], dim=2)
    else:
        for tile in range(0, nt, 4096):
            end = min(tile + 4096, nt)
            n = end - tile
            base = ((torch.arange(tile, end, device=dev) % 16) * 1024)[:, None, None]
            shared = base + torch.arange(s_shared, device=dev)[None, None, :]
            uniq = (
                base
                + s_shared
                + torch.arange(r, device=dev)[None, :, None] * u_unique
                + torch.arange(u_unique, device=dev)[None, None, :]
            )
            blocks[tile:end] = torch.cat([shared.expand(n, r, s_shared), uniq], dim=2)
    # Real top-k dumps are ascending within a row; the reference kernel relies
    # on that (it walks the selection in order).
    blocks, _ = torch.sort(blocks, dim=2)
    flat = blocks.reshape(T, NB).to(torch.int32).contiguous()
    idx = torch.empty((T, 2051), dtype=torch.int32, device=dev)
    idx[:, 0:2048] = (
        flat[:, :, None] * 4 + torch.arange(4, device=dev)[None, None, :]
    ).reshape(T, 2048)
    idx[:, 2048:2051] = torch.arange(3, device=dev, dtype=torch.int32)[None, :]
    return idx


def blocks_of(idx):
    return (idx[:, 0:2048:4] // 4).to(torch.int32).contiguous()


def launch_union(qq, idx, blocks, r, bn, w, s, u, m, lens):
    """Mirror the production launch, but with tunable BN/warps/stages."""
    t = idx.shape[0]
    out = torch.empty_like(qq[:t])
    qu._union_attn_kernel[(u.shape[0], NKV)](
        qq[:t], k, v, idx, u, lens, m, bt, out,
        qq.stride(0), qq.stride(1), out.stride(0), out.stride(1),
        k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2),
        idx.stride(0), u.stride(0), m.stride(0), m.stride(1),
        t, k.shape[0],
        TOPK_BLOCKS=idx.shape[1] - 3, TAIL=3, R=r, BN=bn, G=G, MR=r * G,
        DIM=D, PAGE=k.shape[1], TW=bt.shape[1],
        num_warps=w, num_stages=s,
    )
    return out


def launch_perrow(qq, idx):
    t = idx.shape[0]
    out = torch.empty_like(qq[:t])
    qsa_mod.qsa_sparse_paged_attention(qq[:t], k, v, idx, bt, t2r[:t], out)
    return out


def bench(fn, warmup=50, rep=500):
    return do_bench(fn, warmup=warmup, rep=rep)


CONFIGS = [
    (r, bn, w, st)
    for r in (2, 4)
    for bn in (32, 64, 128)
    for w in (2, 4, 8)
    for st in (1, 2)
]

SHAPES = {2: [("1.0x", 512, 0), ("1.5x", 256, 256), ("2.0x", 0, 512)],
          4: [("1.0x", 512, 0), ("1.5x", 427, 85), ("2.0x", 341, 171)]}


def run_sweep():
    rows = []
    for r in (2, 4):
        for label, s_shared, u_unique in SHAPES[r]:
            idx = make_indices(s_shared, u_unique, r)
            blocks = blocks_of(idx)
            u, m, lens = qu._build_union(blocks, r)
            ulen = int(lens.float().mean().item())
            t_perrow = bench(lambda: launch_perrow(q, idx))
            t_cur = bench(lambda: launch_union(q, idx, blocks, r, 32, 2, 1, u, m, lens))
            t_build = bench(lambda: qu._build_union(blocks, r))
            ref = launch_perrow(q, idx)
            print(
                f"\n### R={r} union={label} ulen={ulen} tok ({ulen / 2048:.2f}x)"
                f"  per-row={t_perrow:.3f}ms current(r2/bn32/w2/s1)={t_cur:.3f}ms"
                f" build={t_build:.3f}ms",
                flush=True,
            )
            for cfg_r, bn, w, st in CONFIGS:
                if cfg_r != r:
                    continue
                try:
                    out = launch_union(q, idx, blocks, r, bn, w, st, u, m, lens)
                    torch.cuda.synchronize()
                    err = (out.float() - ref.float()).abs().max().item()
                    ms = bench(lambda: launch_union(q, idx, blocks, r, bn, w, st, u, m, lens))
                    rows.append(
                        dict(R=r, shape=label, ulen=ulen, BN=bn, w=w, st=st,
                             ms=ms, build=t_build, perrow=t_perrow, cur=t_cur,
                             speedup_cur=t_cur / ms, kernel_x=t_perrow / ms,
                             net_x=t_perrow / (ms + t_build), err=err)
                    )
                    print(
                        f"R={r} {label} BN={bn:3d} w={w} s={st}: kernel={ms:7.3f}ms"
                        f" vs_cur={t_cur / ms:5.2f}x kernel_x={t_perrow / ms:5.2f}x"
                        f" net_x={t_perrow / (ms + t_build):5.2f}x err={err:.4f}",
                        flush=True,
                    )
                except Exception as e:  # noqa: BLE001
                    print(f"R={r} {label} BN={bn} w={w} s={st}: FAIL {type(e).__name__}: {str(e)[:100]}", flush=True)
            del u, m, lens, blocks, idx, ref
            torch.cuda.empty_cache()

    print("\n=== best per shape (net = build + kernel) ===", flush=True)
    for shape in ("1.0x", "1.5x", "2.0x"):
        for r in (2, 4):
            sub = [x for x in rows if x["shape"] == shape and x["R"] == r]
            if not sub:
                continue
            sub.sort(key=lambda x: x["ms"] + x["build"])
            for x in sub[:3]:
                print(
                    f"R={x['R']} {shape} BN={x['BN']} w={x['w']} s={x['st']}:"
                    f" kernel={x['ms']:.3f} net_x={x['net_x']:.2f}"
                    f" vs_cur={x['speedup_cur']:.2f} err={x['err']:.4f}",
                    flush=True,
                )

    print("\n=== current default vs best, per shape (vs_cur incl. build) ===", flush=True)
    for shape in ("1.0x", "1.5x", "2.0x"):
        for r in (2, 4):
            sub = [x for x in rows if x["shape"] == shape and x["R"] == r]
            cur = [x for x in sub if x["BN"] == 32 and x["w"] == 2 and x["st"] == 1][0]
            best = min(sub, key=lambda x: x["ms"] + x["build"])
            print(
                f"R={r} {shape}: cur_net={cur['ms'] + cur['build']:.3f}ms"
                f" best=BN{best['BN']}/w{best['w']}/s{best['st']}"
                f" net={best['ms'] + best['build']:.3f}ms"
                f" gain={100 * (1 - (best['ms'] + best['build']) / (cur['ms'] + cur['build'])):5.1f}%",
                flush=True,
            )


def run_real(cfgs):
    sel = torch.load("/tmp/qsa_l3.pt", map_location="cpu").to(dev).int().contiguous()
    t = sel.shape[0]
    qr = q[:t] if t <= T else torch.randn(t, NQ, D, dtype=torch.bfloat16, device=dev)
    print(f"real dump T={t} TOPK={sel.shape[1]}", flush=True)
    ref = launch_perrow(qr, sel)
    t_perrow = bench(lambda: launch_perrow(qr, sel))
    print(f"per-row T={t}: {t_perrow:.3f}ms", flush=True)
    blocks = blocks_of(sel)
    for r in (2, 4):
        if t % r:
            continue
        u, m, lens = qu._build_union(blocks, r)
        ulen = int(lens.float().mean().item())
        t_build = bench(lambda: qu._build_union(blocks, r))
        print(f"\nR={r} real ulen={ulen} tok ({ulen / 2048:.2f}x) build={t_build:.3f}ms", flush=True)
        for bn, w, st in cfgs:
            try:
                out = launch_union(qr, sel, blocks, r, bn, w, st, u, m, lens)
                torch.cuda.synchronize()
                err = (out.float() - ref.float()).abs().max().item()
                ms = bench(lambda: launch_union(qr, sel, blocks, r, bn, w, st, u, m, lens))
                print(
                    f"R={r} BN={bn:3d} w={w} s={st}: kernel={ms:6.3f}ms"
                    f" kernel_x={t_perrow / ms:5.2f}x net_x={t_perrow / (ms + t_build):5.2f}x"
                    f" maxerr={err:.5f}",
                    flush=True,
                )
            except Exception as e:  # noqa: BLE001
                print(f"R={r} BN={bn} w={w} s={st}: FAIL {type(e).__name__}: {str(e)[:100]}", flush=True)
        del u, m, lens
        torch.cuda.empty_cache()

    # production entry (build + kernel) for requested configs
    out = torch.empty_like(qr)
    for r, bn, w in [(int(a.split("/")[0]), int(a.split("/")[1]), int(a.split("/")[2]))
                     for a in sys.argv[2:]] or [(2, 32, 2)]:
        t_prod = bench(lambda: qu.qsa_sparse_paged_attention_union(
            qr, k, v, sel, bt, t2r, out, r=r, block_n=bn, num_warps=w))
        print(f"production total r={r} bn={bn} w={w}: {t_prod:.3f}ms"
              f" net_x={t_perrow / t_prod:.2f}x", flush=True)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "sweep"
    print(f"torch {torch.__version__} hip {torch.version.hip} {torch.cuda.get_device_name(0)}"
          f" scatter={SCATTER}/{SPREAD} T={T}", flush=True)
    if mode == "sweep":
        run_sweep()
    elif mode == "quick":
        # R=2 only, the shapes that bracket real overlap, a few configs.
        for label, s_shared, u_unique in SHAPES[2]:
            idx = make_indices(s_shared, u_unique, 2)
            blocks = blocks_of(idx)
            u, m, lens = qu._build_union(blocks, 2)
            ulen = int(lens.float().mean().item())
            t_perrow = bench(lambda: launch_perrow(q, idx))
            t_build = bench(lambda: qu._build_union(blocks, 2))
            ref = launch_perrow(q, idx)
            print(f"\n### T={T} R=2 {label} ulen={ulen} per-row={t_perrow:.3f}ms build={t_build:.3f}ms", flush=True)
            for bn, w, st in [(32, 2, 1), (32, 4, 1), (64, 4, 1), (128, 2, 1), (32, 8, 1)]:
                out = launch_union(q, idx, blocks, 2, bn, w, st, u, m, lens)
                torch.cuda.synchronize()
                err = (out.float() - ref.float()).abs().max().item()
                ms = bench(lambda: launch_union(q, idx, blocks, 2, bn, w, st, u, m, lens))
                print(f"R=2 {label} BN={bn:3d} w={w} s={st}: kernel={ms:7.3f}ms"
                      f" kernel_x={t_perrow / ms:5.2f}x net_x={t_perrow / (ms + t_build):5.2f}x"
                      f" maxerr={err:.5f}", flush=True)
            del u, m, lens, blocks, idx, ref
            torch.cuda.empty_cache()
    elif mode == "real":
        default_cfgs = [(32, 2, 1), (32, 4, 1), (64, 4, 1), (64, 2, 1),
                        (128, 4, 1), (64, 4, 2), (32, 4, 2), (128, 8, 1)]
        run_real(default_cfgs)
    else:
        raise SystemExit(f"unknown mode {mode}")
