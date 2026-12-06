#!/usr/bin/env python3
"""Compare the stock and tiled QSA indexer on a real dumped slice."""

import os

import torch

os.environ["VLLM_QSA_INDEXER_GEMM"] = "0"

from vllm.models.qwen4_exp.amd.ops.qsa import qsa_mqa_paged  # noqa: E402
from vllm.models.qwen4_exp.amd.ops.qsa_indexer_gemm import (  # noqa: E402
    qsa_indexer_gemm,
)


def main() -> None:
    d = torch.load("/tmp/qsa_indexer_dump.pt", map_location="cuda")
    q = d["q"]
    k = d["k_cache"]
    bt = d["page_table"]
    t2r = d["token_to_req"]
    qpos = d["query_positions"]
    seq = d["sequence_lengths"]
    cr = d["compress_ratio"]
    cols = d["columns"]
    print("dump", tuple(q.shape), tuple(k.shape), tuple(bt.shape),
          "cols", cols, "cr", cr)

    n = min(512, q.shape[0])
    sl = slice(q.shape[0] - n, q.shape[0])
    qs = q[sl].contiguous()
    t2 = t2r[sl].contiguous()
    qp = qpos[sl].contiguous()

    old, vis_o = qsa_mqa_paged(qs, k, bt, t2, qp, seq, cr, num_columns=cols)
    new, vis_n = qsa_indexer_gemm(qs, k, bt, t2, qp, seq, cr, num_columns=cols)
    torch.cuda.synchronize()

    fo = torch.isfinite(old)
    fn = torch.isfinite(new)
    mask_bad = int((fo != fn).sum())
    finite = fo & fn
    maxerr = (old[finite] - new[finite]).abs().max().item()
    kk = min(512, cols)
    to = old.topk(kk, dim=1).indices
    tn = new.topk(kk, dim=1).indices
    same = to == tn
    per_row = same.float().mean(dim=1)
    flip_rows = int((per_row < 1).sum())
    flip_entries = int((~same).sum())
    print(f"visible_ok={bool((vis_o == vis_n).all())} mask_bad={mask_bad} "
          f"maxerr={maxerr:.8f}")
    print(f"top{kk}: overlap_mean={per_row.mean().item():.8f} "
          f"overlap_min={per_row.min().item():.8f} "
          f"flip_rows={flip_rows}/{n} "
          f"flip_entries={flip_entries}/{n * kk}")

    if flip_rows:
        vals = old.topk(kk + 1, dim=1).values
        gap = (vals[:, kk - 1] - vals[:, kk]).abs()
        bad = per_row < 1
        print("flip boundary gap min/median",
              gap[bad].min().item(), gap[bad].median().item())


if __name__ == "__main__":
    main()
