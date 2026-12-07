# SPDX-License-Identifier: Apache-2.0
"""Two-pass exact top-k over QSA indexer logits (ROCm).

The stock ``topKPerRowDecode`` radix select reads the whole logits row once
per radix pass; for fp32 that is ~4 full passes, and at 256K the indexer
top-k is ~1.8% of prefill TTFT.  This module replaces it with:

1. ``_hist``   - one read of the row, build a 2048-bin histogram of the top
                 11 bits of the order-preserving float key.
2. ``_pick``   - per row, find the bucket that contains the K-th value
                 (``b1``), the exact count above it (``cnt_gt``) and how many
                 more values are needed from that bucket (``need``).
3. ``_select`` - one read of the row: values above ``b1`` are placed in the
                 output via an atomic per-row counter (position arbitrary,
                 same as the stock kernel); values equal to ``b1`` are
                 compacted into a candidate buffer (at most ``CAP``).
4. ``_bound_pick`` / ``_bound_select`` - resolve the last few candidates with
                 the next 11 key bits, in index order, so the selected *set*
                 matches the exact top-k (only exact-duplicate scores can
                 differ, which is arbitrary in the stock kernel too).

So the row is read twice instead of ~4 times.  The selected set is the same
as a full sort; only the output order differs, which the QSA expand kernel
does not care about.
"""

from __future__ import annotations

import torch

from vllm.triton_utils import HAS_TRITON, tl, triton

# level-1 histogram: 11 high bits of the ordered key
_BITS1 = 11
_NB1 = 1 << _BITS1
_BITS2 = 11
_NB2 = 1 << _BITS2
# candidates from the level-1 boundary bucket
_CAP = 1024
_CHUNK = 2048


@triton.jit
def _key_bits(v):
    u = v.to(tl.uint32, bitcast=True)
    return tl.where((u >> 31) != 0, u ^ 0xFFFFFFFF, u | 0x80000000)


@triton.jit
def _qsa_topk_hist_kernel(
    logits_ptr,
    ends_ptr,
    hist_ptr,
    stride_row,
    num_cols,
    NB: tl.constexpr,
    BITS: tl.constexpr,
    CHUNK: tl.constexpr,
):
    row = tl.program_id(0)
    end = tl.minimum(tl.load(ends_ptr + row), num_cols)
    base = logits_ptr + row * stride_row
    hist = tl.zeros((NB,), dtype=tl.int32)
    for off in range(0, end, CHUNK):
        cols = off + tl.arange(0, CHUNK)
        m = cols < end
        v = tl.load(base + cols, mask=m, other=0.0)
        key = _key_bits(v)
        bucket = (key >> (32 - BITS)).to(tl.int32)
        fin = m & (v > -3.0e38) & (v < 3.0e38)
        hist += tl.histogram(bucket, NB, mask=fin)
    tl.store(hist_ptr + row * NB + tl.arange(0, NB), hist)


@triton.jit
def _qsa_topk_pick_kernel(
    hist_ptr,
    pick_ptr,
    K: tl.constexpr,
    NB: tl.constexpr,
):
    row = tl.program_id(0)
    bins = tl.arange(0, NB)
    h = tl.load(hist_ptr + row * NB + bins)
    total = tl.sum(h)
    prefix = tl.cumsum(h, axis=0) - h  # count in bins < b
    cnt_ge = total - prefix  # count in bins >= b
    b1 = tl.min(tl.where(cnt_ge >= K, bins, NB))
    cnt_gt = tl.sum(tl.where(bins > b1, h, 0))
    need = K - cnt_gt
    # fewer than K finite values: emit all of them, fill the rest with -1
    mode_all = total < K
    b1 = tl.where(mode_all, NB, b1)
    cnt_gt = tl.where(mode_all, total, cnt_gt)
    need = tl.where(mode_all, 0, need)
    tl.store(pick_ptr + row * 4 + 0, b1)
    tl.store(pick_ptr + row * 4 + 1, cnt_gt)
    tl.store(pick_ptr + row * 4 + 2, need)
    tl.store(pick_ptr + row * 4 + 3, total)


@triton.jit
def _qsa_topk_select_kernel(
    logits_ptr,
    ends_ptr,
    pick_ptr,
    out_ptr,
    cnt_ptr,
    cand_idx_ptr,
    cand_val_ptr,
    cand_cnt_ptr,
    stride_row,
    num_cols,
    K: tl.constexpr,
    CAP: tl.constexpr,
    NB: tl.constexpr,
    BITS: tl.constexpr,
    CHUNK: tl.constexpr,
):
    row = tl.program_id(0)
    end = tl.minimum(tl.load(ends_ptr + row), num_cols)
    b1 = tl.load(pick_ptr + row * 4 + 0)
    total = tl.load(pick_ptr + row * 4 + 3)
    mode_all = total < K
    base = logits_ptr + row * stride_row
    obase = out_ptr + row * K
    for off in range(0, end, CHUNK):
        cols = off + tl.arange(0, CHUNK)
        m = cols < end
        v = tl.load(base + cols, mask=m, other=0.0)
        key = _key_bits(v)
        bucket = (key >> (32 - BITS)).to(tl.int32)
        fin = m & (v > -3.0e38) & (v < 3.0e38)
        sel = fin & ((bucket > b1) | mode_all)
        zero = tl.zeros((CHUNK,), dtype=tl.int32)
        slot = tl.atomic_add(cnt_ptr + row + zero, 1, mask=sel)
        tl.store(obase + slot, cols, mask=sel)
        bsel = fin & (bucket == b1)
        bslot = tl.atomic_add(cand_cnt_ptr + row + zero, 1, mask=bsel)
        keep = bsel & (bslot < CAP)
        tl.store(cand_idx_ptr + row * CAP + bslot, cols, mask=keep)
        tl.store(cand_val_ptr + row * CAP + bslot, v, mask=keep)


@triton.jit
def _qsa_bound_pick_kernel(
    cand_val_ptr,
    cand_cnt_ptr,
    pick_ptr,
    bpick_ptr,
    CAP: tl.constexpr,
    NB: tl.constexpr,
    BITS: tl.constexpr,
    BITS2: tl.constexpr,
):
    row = tl.program_id(0)
    need1 = tl.load(pick_ptr + row * 4 + 2)
    n = tl.minimum(tl.load(cand_cnt_ptr + row), CAP)
    offs = tl.arange(0, CAP)
    v = tl.load(cand_val_ptr + row * CAP + offs, mask=offs < n, other=0.0)
    key = _key_bits(v)
    b2 = ((key >> (32 - BITS - BITS2)) & (NB - 1)).to(tl.int32)
    h = tl.histogram(b2, NB, mask=offs < n)
    total = tl.sum(h)
    bins = tl.arange(0, NB)
    prefix = tl.cumsum(h, axis=0) - h
    cnt_ge = total - prefix
    bthr = tl.min(tl.where(cnt_ge >= need1, bins, NB))
    cnt_gt2 = tl.sum(tl.where(bins > bthr, h, 0))
    need2 = need1 - cnt_gt2
    bthr = tl.where(need1 <= 0, NB, bthr)
    tl.store(bpick_ptr + row * 4 + 0, bthr)
    tl.store(bpick_ptr + row * 4 + 1, cnt_gt2)
    tl.store(bpick_ptr + row * 4 + 2, need2)


@triton.jit
def _qsa_bound_select_kernel(
    cand_idx_ptr,
    cand_val_ptr,
    cand_cnt_ptr,
    pick_ptr,
    bpick_ptr,
    out_ptr,
    K: tl.constexpr,
    CAP: tl.constexpr,
    NB: tl.constexpr,
    BITS: tl.constexpr,
    BITS2: tl.constexpr,
):
    row = tl.program_id(0)
    bthr = tl.load(bpick_ptr + row * 4 + 0)
    cnt_gt2 = tl.load(bpick_ptr + row * 4 + 1)
    need2 = tl.load(bpick_ptr + row * 4 + 2)
    cnt_gt = tl.load(pick_ptr + row * 4 + 1)
    n = tl.minimum(tl.load(cand_cnt_ptr + row), CAP)
    offs = tl.arange(0, CAP)
    v = tl.load(cand_val_ptr + row * CAP + offs, mask=offs < n, other=0.0)
    idx = tl.load(cand_idx_ptr + row * CAP + offs, mask=offs < n, other=-1)
    key = _key_bits(v)
    b2 = ((key >> (32 - BITS - BITS2)) & (NB - 1)).to(tl.int32)
    sel = (offs < n) & (b2 > bthr)
    rank_gt = tl.cumsum(sel.to(tl.int32), axis=0) - 1
    tl.store(out_ptr + row * K + cnt_gt + rank_gt, idx, mask=sel)
    bsel = (offs < n) & (b2 == bthr)
    rank_b = tl.cumsum(bsel.to(tl.int32), axis=0) - 1
    take = bsel & (rank_b < need2)
    tl.store(out_ptr + row * K + cnt_gt + cnt_gt2 + rank_b, idx, mask=take)


class TopK2Workspace:
    """Reusable scratch for qsa_topk2 (sized for one row chunk)."""

    __slots__ = (
        "rows", "cap", "hist", "pick", "cnt",
        "cand_idx", "cand_val", "cand_cnt", "bpick",
    )

    def __init__(self, rows: int, device, cap: int = _CAP):
        self.rows = rows
        self.cap = cap
        self.hist = torch.empty((rows, _NB1), dtype=torch.int32, device=device)
        self.pick = torch.empty((rows, 4), dtype=torch.int32, device=device)
        self.cnt = torch.empty((rows,), dtype=torch.int32, device=device)
        self.cand_idx = torch.empty((rows, cap), dtype=torch.int32, device=device)
        self.cand_val = torch.empty((rows, cap), dtype=torch.float32, device=device)
        self.cand_cnt = torch.empty((rows,), dtype=torch.int32, device=device)
        self.bpick = torch.empty((rows, 4), dtype=torch.int32, device=device)

    def fit(self, rows: int):
        if rows > self.rows:
            self.__init__(rows, self.hist.device, self.cap)


def qsa_topk2(
    logits: torch.Tensor,
    ends: torch.Tensor,
    out: torch.Tensor,
    topk: int,
    workspace: TopK2Workspace | None = None,
    chunk: int = _CHUNK,
    num_warps: int = 8,
) -> None:
    """Write the exact top-``topk`` column indices of every row of ``logits``.

    ``ends[row]`` bounds the scan (columns >= ends[row] are ignored).  Slots
    beyond the number of finite values are left untouched, so pre-fill ``out``
    with -1 to match ``top_k_per_row_decode``.
    """
    if not logits.is_cuda or not HAS_TRITON:
        raise RuntimeError("qsa_topk2 requires a GPU and Triton")
    rows, cols = logits.shape
    if rows == 0 or cols == 0 or topk <= 0:
        return
    ws = workspace if workspace is not None else TopK2Workspace(rows, logits.device)
    ws.fit(rows)
    ws.cnt[:rows].zero_()
    ws.cand_cnt[:rows].zero_()
    _qsa_topk_hist_kernel[(rows,)](
        logits,
        ends,
        ws.hist,
        logits.stride(0),
        cols,
        NB=_NB1,
        BITS=_BITS1,
        CHUNK=chunk,
        num_warps=num_warps,
    )
    _qsa_topk_pick_kernel[(rows,)](
        ws.hist,
        ws.pick,
        K=topk,
        NB=_NB1,
        num_warps=8,
    )
    _qsa_topk_select_kernel[(rows,)](
        logits,
        ends,
        ws.pick,
        out,
        ws.cnt,
        ws.cand_idx,
        ws.cand_val,
        ws.cand_cnt,
        logits.stride(0),
        cols,
        K=topk,
        CAP=ws.cap,
        NB=_NB1,
        BITS=_BITS1,
        CHUNK=chunk,
        num_warps=num_warps,
    )
    _qsa_bound_pick_kernel[(rows,)](
        ws.cand_val,
        ws.cand_cnt,
        ws.pick,
        ws.bpick,
        CAP=ws.cap,
        NB=_NB2,
        BITS=_BITS1,
        BITS2=_BITS2,
        num_warps=8,
    )
    _qsa_bound_select_kernel[(rows,)](
        ws.cand_idx,
        ws.cand_val,
        ws.cand_cnt,
        ws.pick,
        ws.bpick,
        out,
        K=topk,
        CAP=ws.cap,
        NB=_NB2,
        BITS=_BITS1,
        BITS2=_BITS2,
        num_warps=8,
    )
