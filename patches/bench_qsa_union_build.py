#!/usr/bin/env python3
"""Verify + benchmark the Triton QSA union build against the torch version.

Usage: python bench_qsa_union_build.py [--no-attn]
"""
import argparse
import importlib.util
import os

import numpy as np
import torch
import triton

VENV_MOD = (
    "/home/magicdian/vllm033/lib/python3.12/site-packages/"
    "vllm/models/qwen4_exp/amd/ops/qsa_union.py"
)


def load_mod(path=VENV_MOD, name="qsa_union_venv"):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ---------------------------------------------------------------- data
def make_blocks(T, nb=512, overlap=0.63, avail_grad=False, neg_rows=0,
                intra_dup=0.0, pool=262144, seed=0):
    """Synthetic block ids [T, nb] mimicking the indexer's selection shape."""
    rng = np.random.default_rng(seed)
    nt = T // 2
    out = np.full((T, nb), -1, dtype=np.int32)
    for i in range(nt):
        if avail_grad:
            # row j only sees ~j/4 compressed blocks (first chunk of a request)
            avail = int(min(pool, max(4, (2 * i * nb) // 4)))
        else:
            avail = pool
        n0 = min(nb, avail)
        row0 = rng.choice(avail, size=n0, replace=False).astype(np.int32)
        k_over = int(n0 * overlap)
        shared = row0[:k_over]
        n_new = nb - k_over
        cand = rng.choice(avail, size=min(avail, max(nb * 3, n_new + 64)),
                          replace=False)
        cand = cand[~np.isin(cand, shared)][:n_new]
        row1 = np.concatenate([shared, cand]).astype(np.int32)
        if intra_dup > 0:
            for row in (row0, row1):
                m = int(len(row) * intra_dup)
                if m:
                    idx = rng.choice(len(row), size=m, replace=False)
                    src = rng.choice(len(row), size=m, replace=False)
                    row[idx] = row[src]
        out[2 * i, : len(row0)] = row0
        out[2 * i + 1, : len(row1)] = row1
    if neg_rows > 0:
        for row in range(min(neg_rows, T)):
            n = max(1, row // 4 + 1)
            keep = out[row, :n].copy()
            out[row, :] = -1
            out[row, :n] = keep
    return torch.from_numpy(out).cuda()


def real_blocks():
    li = torch.load("/tmp/qsa_l3.pt", map_location="cpu", weights_only=False)
    topk = li.shape[1] - 3
    blocks = (li[:, 0:topk:4] // 4).to(torch.int32).contiguous()
    return li.cuda(), blocks.cuda()


# ---------------------------------------------------------------- checks
def compare(tag, blocks, mod, r=2):
    ref = mod._build_union_torch(blocks, r)
    got = mod._build_union_triton(blocks, r)
    u4r, mtr, cr = ref
    u4g, mtg, cg = got
    du = (u4r != u4g).sum().item()
    dm = (mtr != mtg).sum().item()
    dc = (cr != cg).sum().item()
    cols = torch.arange(mtr.shape[2], device=mtr.device)
    read = cols[None, None, :] < cr[:, None, None]
    dm_read = ((mtr != mtg) & read).sum().item()
    # unique count / lengths sanity
    nz = int((cr > 0).sum().item())
    print(
        f"[cmp] {tag:22s} tiles={cr.numel():5d} lens[min/med/max]="
        f"{int(cr.min())}/{int(cr.median())}/{int(cr.max())} "
        f"diff_u4={du} diff_mt={dm} (read-region {dm_read}) diff_len={dc} "
        f"tiles_with_data={nz}"
    )
    return du == 0 and dm == 0 and dc == 0


def attn_test(tag, li, mod, r=2):
    """Run the union attention with both builds; outputs must be identical."""
    T, width = li.shape
    topk = width - 3
    nq, nkv, dim, page = 16, 2, 256, 128
    tw = 256
    dev = li.device
    g = torch.Generator(device=dev).manual_seed(7)
    q = torch.randn(T, nq, dim, device=dev, dtype=torch.bfloat16, generator=g)
    k = torch.randn(tw, page, nkv, dim, device=dev, dtype=torch.bfloat16, generator=g)
    v = torch.randn(tw, page, nkv, dim, device=dev, dtype=torch.bfloat16, generator=g)
    bt = torch.randperm(tw, device=dev, generator=g).to(torch.int32).view(1, tw)
    t2r = torch.zeros(T, dtype=torch.int32, device=dev)
    outs = []
    for mode in ("0", "1"):
        os.environ["VLLM_QSA_UNION_BUILD"] = mode
        out = torch.zeros(T, nq, dim, device=dev, dtype=torch.bfloat16)
        mod.qsa_sparse_paged_attention_union(
            q, k, v, li, bt, t2r, out, r=r, block_n=32, num_warps=2
        )
        outs.append(out.clone())
    os.environ["VLLM_QSA_UNION_BUILD"] = "0"
    d = (outs[0].float() - outs[1].float()).abs()
    same = torch.equal(outs[0], outs[1])
    print(
        f"[attn] {tag:22s} T={T} topk={topk} bit_equal={same} "
        f"maxerr={d.max().item():.3e} mean={d.mean().item():.3e}"
    )
    return same


def bench(tag, blocks, mod, r=2, warps=(4, 8)):
    nt = blocks.shape[0] // r
    ms_torch = triton.testing.do_bench(
        lambda: mod._build_union_torch(blocks, r),
        warmup=50, rep=200, return_mode="median",
    )
    row = f"[ms]  {tag:22s} nt={nt:5d} torch={ms_torch:.3f}"
    for w in warps:
        ms_full = triton.testing.do_bench(
            lambda: mod._build_union_triton(blocks, r, num_warps=w),
            warmup=50, rep=200, return_mode="median",
        )
        row += f"  w{w}={ms_full:.3f} ({ms_torch / ms_full:.2f}x)"
    print(row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-attn", action="store_true")
    ap.add_argument("--mod", default=VENV_MOD)
    args = ap.parse_args()
    mod = load_mod(args.mod)
    torch.cuda.init()

    li, rb = real_blocks()
    maxid = torch.full((1024, 512), 262143, dtype=torch.int32).cuda()
    maxid[:, 100:] = 261120 + torch.randint(
        0, 1024, (1024, 412), dtype=torch.int32, device="cuda")
    maxid[::7, :50] = -1
    cases = [
        ("real_dump(T=2112)", rb),
        ("synth_mid(T=7392)", make_blocks(7392, seed=1)),
        ("synth_early(T=8192)", make_blocks(8192, avail_grad=True, seed=2)),
        ("synth_intra_dup", make_blocks(7392, intra_dup=0.3, seed=3)),
        ("synth_all_neg", torch.full((1024, 512), -1, dtype=torch.int32).cuda()),
        ("synth_maxid", maxid),
    ]
    ok = True
    for tag, b in cases:
        ok &= compare(tag, b, mod)

    print("\n--- microbench (median of 200, includes output allocation) ---")
    bench("real_dump(T=2112)", rb, mod)
    bench("synth(T=7392)", make_blocks(7392, seed=11), mod)
    bench("small(T=676)", make_blocks(676, seed=12), mod)
    bench("big(T=14784)", make_blocks(14784, seed=13), mod)

    if not args.no_attn:
        print("\n--- union attention equivalence ---")
        ok &= attn_test("real_dump", li, mod)
        li_big = li.repeat(4, 1)[:7392].contiguous()
        ok &= attn_test("real_x4(T=7392)", li_big, mod)

    print("\nRESULT:", "PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
