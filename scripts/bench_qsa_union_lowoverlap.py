"""Union vs per-row crossover microbench (experiment #12).

Goal: at T=7392, R=2, nkv=2, D=256, sweep the per-tile union length `ulen`
from 2048 (100% overlap) to 4096 (0% overlap) token slots and compare

  * per-row `qsa_sparse_paged_attention` (production wrapper: BN=64/splits=1/w2),
  * the tile-union kernel at several BN/warps,
  * the Triton `_build_union` cost (production `VLLM_QSA_UNION_BUILD=1`).

Scatter layout: block ids drawn from a 16k-wide spread and block table is a
random page permutation, so K/V gathers miss L2 the way real long-context
requests do (same modelling as `bench_qsa_union_longctx.py`).

Run:
  VLLM_QSA_UNION_BUILD=1 ~/vllm033/bin/python bench_qsa_union_lowoverlap.py
"""

import os
import sys

import torch
from triton.testing import do_bench

import vllm.models.qwen4_exp.amd.ops.qsa as qsa_mod
import vllm.models.qwen4_exp.amd.ops.qsa_union as qu

os.environ.setdefault("VLLM_QSA_UNION_BUILD", "1")

dev = "cuda"
torch.manual_seed(0)

T = int(os.environ.get("BENCH_T", "7392"))
NQ, NKV, D, G = 16, 2, 256, 8
PAGE = 1056
TABLE_W = 64            # 64 logical pages -> 67,584 addressable tokens
NBLK = 64
NB = 512                # blocks selected per row (2048 tokens)
SPREAD = int(os.environ.get("BENCH_SPREAD", "16384"))

_k = torch.randn(NBLK, PAGE, NKV, D, dtype=torch.bfloat16, device=dev)
_v = torch.randn(NBLK, PAGE, NKV, D, dtype=torch.bfloat16, device=dev)
k, v = _k, _v
btid = torch.randperm(NBLK, device=dev)[torch.arange(TABLE_W, device=dev) % NBLK]
bt = btid.to(torch.int32).reshape(1, TABLE_W)
t2r = torch.zeros(T, dtype=torch.int32, device=dev)
q = torch.randn(T, NQ, D, dtype=torch.bfloat16, device=dev)


def make_indices(s_shared: int, u_unique: int, r: int) -> torch.Tensor:
    """[T, 2051] logical indices: 512 blocks (x4) + 3 real tail tokens."""
    nt = T // r
    assert s_shared + u_unique == NB
    blocks = torch.empty((nt, r, NB), dtype=torch.int64, device=dev)
    need = s_shared + r * u_unique
    for tile in range(0, nt, 2048):
        end = min(tile + 2048, nt)
        n = end - tile
        keys = torch.rand((n, need), device=dev)
        ids = (
            torch.argsort(keys, dim=1) * 7919
            + torch.arange(tile, end, device=dev)[:, None]
        ) % SPREAD
        shared = ids[:, None, :s_shared].expand(n, r, s_shared)
        uniq = ids[:, s_shared:].reshape(n, r, u_unique)
        blocks[tile:end] = torch.cat([shared, uniq], dim=2)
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


def launch_union(qq, idx, r, bn, w, s, u, m, lens):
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


def bench(fn, warmup=200, rep=1200):
    return do_bench(fn, warmup=warmup, rep=rep)


CONFIGS = [(32, 2), (32, 4), (64, 2), (64, 4), (128, 2), (128, 4)]


def stat(x):
    s = torch.sort(x.float()).values
    n = s.numel()
    return dict(
        mean=float(s.mean()), min=int(s[0]), p10=int(s[n // 10]),
        med=int(s[n // 2]), max=int(s[-1]),
    )


def real_dist():
    path = "/tmp/qsa_l3.pt"
    if not os.path.exists(path):
        print("[real] no /tmp/qsa_l3.pt, skip", flush=True)
        return
    sel = torch.load(path, map_location="cpu", weights_only=False).to(dev).int().contiguous()
    blocks = blocks_of(sel)
    u, m, lens = qu._build_union(blocks, 2)
    st = stat(lens)
    print(
        f"\n[real] T={sel.shape[0]} R=2 ulen mean={st['mean']:.0f}"
        f" min={st['min']} p10={st['p10']} med={st['med']} max={st['max']}"
        f" ({st['mean'] / 2048:.2f}x row)",
        flush=True,
    )
    del u, m, lens, blocks, sel
    torch.cuda.empty_cache()


def run_sweep():
    print(
        f"torch {torch.__version__} hip {torch.version.hip}"
        f" {torch.cuda.get_device_name(0)} scatter/spread={SPREAD} T={T}",
        flush=True,
    )
    real_dist()
    print(
        "\nulen_tok  perrow_ms  build_ms  | "
        + "  ".join(f"BN{bn}/w{w}" for bn, w in CONFIGS),
        flush=True,
    )
    print("-" * 120, flush=True)
    for s_shared in (512, 480, 448, 416, 384, 352, 320, 288, 256, 192, 128, 64, 0):
        idx = make_indices(s_shared, NB - s_shared, 2)
        blocks = blocks_of(idx)
        u, m, lens = qu._build_union(blocks, 2)
        ulen = int(lens.float().mean().item())
        t_perrow = bench(lambda: launch_perrow(q, idx))
        t_build = bench(lambda: qu._build_union(blocks, 2))
        ref = launch_perrow(q, idx)

        cells = []
        errs = []
        for bn, w in CONFIGS:
            out = launch_union(q, idx, 2, bn, w, 1, u, m, lens)
            torch.cuda.synchronize()
            err = (out.float() - ref.float()).abs().max().item()
            ms = bench(lambda: launch_union(q, idx, 2, bn, w, 1, u, m, lens))
            cells.append(f"{ms:7.3f}({t_perrow / ms:4.2f}x)")
            errs.append(f"{err:.4f}")
        print(
            f"{ulen:8d}  {t_perrow:9.3f}  {t_build:8.3f}  | "
            + "  ".join(cells),
            flush=True,
        )
        print(f"{'':8s}  maxerr: " + "  ".join(errs), flush=True)
        del u, m, lens, blocks, idx, ref
        torch.cuda.empty_cache()

    print(
        "\nFormat: kernel_ms(perrow/union speedup). >1.00x is per-row faster.",
        flush=True,
    )


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "real":
        real_dist()
    else:
        run_sweep()
