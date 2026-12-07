"""Addendum: retune per-row itself (BN / splits) at ulen 2810 and 4096.

If some per-row config beats union BN32/w2 at high union length, a hybrid
could be worth it; otherwise the production per-row has no crossover.
"""

import os

import torch
import triton
from triton.testing import do_bench

import vllm.models.qwen4_exp.amd.ops.qsa as qsa_mod
import vllm.models.qwen4_exp.amd.ops.qsa_union as qu

os.environ["VLLM_QSA_UNION_BUILD"] = "1"

dev = "cuda"
torch.manual_seed(0)
T, NQ, NKV, D, G = 7392, 16, 2, 256, 8
PAGE, TABLE_W, NBLK, NB, SPREAD = 1056, 64, 64, 512, 16384

k = torch.randn(NBLK, PAGE, NKV, D, dtype=torch.bfloat16, device=dev)
v = torch.randn(NBLK, PAGE, NKV, D, dtype=torch.bfloat16, device=dev)
bt = torch.randperm(NBLK, device=dev)[torch.arange(TABLE_W, device=dev) % NBLK]
bt = bt.to(torch.int32).reshape(1, TABLE_W)
t2r = torch.zeros(T, dtype=torch.int32, device=dev)
q = torch.randn(T, NQ, D, dtype=torch.bfloat16, device=dev)


def make_indices(s_shared, u_unique, r=2):
    nt = T // r
    need = s_shared + r * u_unique
    blocks = torch.empty((nt, r, NB), dtype=torch.int64, device=dev)
    for tile in range(0, nt, 2048):
        end = min(tile + 2048, nt)
        n = end - tile
        keys = torch.rand((n, need), device=dev)
        ids = (torch.argsort(keys, dim=1) * 7919
               + torch.arange(tile, end, device=dev)[:, None]) % SPREAD
        shared = ids[:, None, :s_shared].expand(n, r, s_shared)
        uniq = ids[:, s_shared:].reshape(n, r, u_unique)
        blocks[tile:end] = torch.cat([shared, uniq], dim=2)
    blocks, _ = torch.sort(blocks, dim=2)
    flat = blocks.reshape(T, NB).to(torch.int32).contiguous()
    idx = torch.empty((T, 2051), dtype=torch.int32, device=dev)
    idx[:, 0:2048] = (flat[:, :, None] * 4 + torch.arange(4, device=dev)[None, None, :]).reshape(T, 2048)
    idx[:, 2048:2051] = torch.arange(3, device=dev, dtype=torch.int32)[None, :]
    return idx


def launch_union(qq, idx, bn=32, w=2, s=1):
    blocks = (idx[:, 0:2048:4] // 4).to(torch.int32).contiguous()
    u, m, lens = qu._build_union(blocks, 2)
    t = idx.shape[0]
    out = torch.empty_like(qq[:t])
    qu._union_attn_kernel[(u.shape[0], NKV)](
        qq[:t], k, v, idx, u, lens, m, bt, out,
        qq.stride(0), qq.stride(1), out.stride(0), out.stride(1),
        k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2),
        idx.stride(0), u.stride(0), m.stride(0), m.stride(1),
        t, k.shape[0],
        TOPK_BLOCKS=idx.shape[1] - 3, TAIL=3, R=2, BN=bn, G=G, MR=2 * G,
        DIM=D, PAGE=k.shape[1], TW=bt.shape[1], num_warps=w, num_stages=s,
    )
    return out


def launch_perrow_cfg(qq, idx, block_n, splits):
    """Direct splitk+merge launch with explicit block_n / num_splits."""
    t = idx.shape[0]
    topk = idx.shape[1]
    group = NQ // NKV
    block_m = 8
    num_tiles = (topk + block_n - 1) // block_n
    ns = min(1 << (num_tiles.bit_length() - 1), splits)
    out = torch.empty_like(qq[:t])
    if ns == 1:
        po, pl = out, out
    else:
        po = torch.empty((ns, *out.shape), dtype=torch.float32, device=dev)
        pl = torch.empty((ns, t, NQ), dtype=torch.float32, device=dev)
    qsa_mod._qsa_sparse_paged_gqa_splitk_kernel[(t, NKV, ns)](
        qq[:t], k, v, idx, bt, t2r[:t], po, pl, out,
        qq.stride(0), qq.stride(1),
        k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2),
        idx.stride(0), bt.stride(0), out.stride(0), out.stride(1),
        t, k.shape[0], bt.shape[0],
        TOPK=topk, PAGE_SIZE=k.shape[1], PAGE_TABLE_WIDTH=bt.shape[1],
        GROUP_SIZE=group, HEAD_DIM=D, NUM_QUERY_HEADS=NQ,
        NUM_SPLITS=ns, NUM_TILES=num_tiles, BLOCK_M=block_m, BLOCK_N=block_n,
        IS_FP8=False, num_warps=2, num_stages=1,
    )
    if ns > 1:
        qsa_mod._qsa_merge_splitk_kernel[(t, NQ)](
            po, pl, out, out.stride(0), out.stride(1), t,
            HEAD_DIM=D, NUM_QUERY_HEADS=NQ, NUM_SPLITS=ns,
            BLOCK_SPLITS=triton.next_power_of_2(ns),
            num_warps=2, num_stages=1,
        )
    return out


def bench(fn):
    return do_bench(fn, warmup=200, rep=1200)


for name, s_shared in (("1.37x(real)", 416), ("0% overlap", 0)):
    idx = make_indices(s_shared, NB - s_shared)
    t_union = bench(lambda: launch_union(q, idx))
    print(f"\n=== {name} ulen~{4096 - 4 * s_shared} : union BN32/w2 = {t_union:.3f} ms")
    best = (1e9, None)
    for bn in (16, 32, 64, 128):
        for sp in (1, 2, 4):
            try:
                out = launch_perrow_cfg(q, idx, bn, sp)
                torch.cuda.synchronize()
                ms = bench(lambda: launch_perrow_cfg(q, idx, bn, sp))
                print(f"  per-row BN={bn:3d} splits={sp}: {ms:7.3f} ms"
                      f"  union/per-row={t_union / ms:5.2f}x", flush=True)
                if ms < best[0]:
                    best = (ms, f"BN{bn}/s{sp}")
            except Exception as e:  # noqa: BLE001
                print(f"  per-row BN={bn} splits={sp}: FAIL {type(e).__name__} {str(e)[:80]}", flush=True)
    print(f"  best per-row: {best[1]} {best[0]:.3f} ms vs union {t_union:.3f} ms"
          f" -> union faster by {100 * (1 - t_union / best[0]):.1f}%")
    del idx
    torch.cuda.empty_cache()
