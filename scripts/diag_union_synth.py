"""Diagnose union vs per-row vs fp32 manual reference on synthetic data."""

import torch

import vllm.models.qwen4_exp.amd.ops.qsa as qsa_mod
import vllm.models.qwen4_exp.amd.ops.qsa_union as qu
from bench_qsa_union_longctx import (D, G, NB, NKV, NQ, NBLK, PAGE, T, TABLE_W,
                                     k, v, bt, t2r, q, make_indices, blocks_of)

dev = "cuda"


def manual_fp32(idx, rows, kvh):
    """Exact fp32 reference for the given query rows and one KV head."""
    outs = []
    for row in rows:
        toks = idx[row].to(torch.int64)          # 2051 tokens (2048 top-k + 3 tail)
        valid = (toks >= 0) & (toks < TABLE_W * PAGE)
        toks = toks[valid]
        page = toks // PAGE
        off = toks % PAGE
        phys = bt[0][page].to(torch.int64)
        keep = (phys >= 0) & (phys < NBLK)
        toks, phys, off = toks[keep], phys[keep], off[keep]
        # q for the 8 heads of this kvh
        heads = torch.arange(kvh * G, kvh * G + G, device=dev)
        qq = q[row][heads].float()                       # [8, 256]
        kk = k[phys, off, kvh].float()                   # [n, 256]
        vv = v[phys, off, kvh].float()                   # [n, 256]
        s = (qq @ kk.T) * (D ** -0.5)
        p = torch.softmax(s, dim=1)
        outs.append((p @ vv).to(torch.bfloat16))
    return torch.stack(outs)                             # [len(rows), 8, 256]


def main():
    for label, s_shared, u_unique in (("1.0x", 512, 0), ("1.5x", 256, 256)):
        idx = make_indices(s_shared, u_unique, 2)
        blocks = blocks_of(idx)
        u, m, lens = qu._build_union(blocks, 2)

        ref = torch.empty_like(q)
        qsa_mod.qsa_sparse_paged_attention(q, k, v, idx, bt, t2r, ref)
        out = torch.empty_like(q)
        from bench_qsa_union_longctx import launch_union
        launch_union(q, idx, blocks, 2, 32, 4, 1, u, m, lens)
        # launch_union writes into its own tensor; rebuild it
        out = launch_union(q, idx, blocks, 2, 32, 4, 1, u, m, lens)
        torch.cuda.synchronize()

        diff = (out.float() - ref.float()).abs()
        mx = diff.max()
        r, h, d = torch.unravel_index(diff.argmax(), diff.shape)
        print(f"\n== {label}: union vs per-row max={mx.item():.5f} at row={r.item()} head={h.item()} d={d.item()}", flush=True)
        print(f"   ref={ref[r, h, d].item():.6f} union={out[r, h, d].item():.6f}"
              f" |ref|max={ref.abs().max().item():.4f}", flush=True)
        per_row_max = diff.max(dim=2).values.max(dim=1).values
        worst_rows = torch.argsort(per_row_max, descending=True)[:8]
        print("   worst rows:", [(int(x), float(per_row_max[x])) for x in worst_rows], flush=True)
        print(f"   rows with err>1e-3: {int((per_row_max > 1e-3).sum())}/{per_row_max.numel()}", flush=True)

        for row in [int(x) for x in worst_rows[:2]] + [0]:
            kvh = int(h.item()) // G
            man = manual_fp32(idx, [row], kvh)[0]
            e_ref = (ref[row][kvh * G:kvh * G + G].float() - man.float()).abs().max().item()
            e_u = (out[row][kvh * G:kvh * G + G].float() - man.float()).abs().max().item()
            print(f"   row={row} kvh={kvh} vs fp32: per-row={e_ref:.5f} union={e_u:.5f}", flush=True)

        # same, with the tail slots disabled in both paths
        idx_nt = idx.clone()
        idx_nt[:, 2048:2051] = -1
        ref_nt = torch.empty_like(q)
        qsa_mod.qsa_sparse_paged_attention(q, k, v, idx_nt, bt, t2r, ref_nt)
        u2, m2, l2 = qu._build_union(blocks_of(idx_nt), 2)
        out_nt = launch_union(q, idx_nt, blocks_of(idx_nt), 2, 32, 4, 1, u2, m2, l2)
        torch.cuda.synchronize()
        print(f"   no-tail: union vs per-row max={(out_nt.float() - ref_nt.float()).abs().max().item():.5f}", flush=True)
        del idx, blocks, u, m, lens, ref, out, diff, u2, m2, l2, out_nt, ref_nt
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
