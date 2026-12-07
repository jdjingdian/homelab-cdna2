# SPDX-License-Identifier: Apache-2.0
"""Tile-union QSA sparse prefill for gfx90a (prototype integration).

Adjacent query rows in a QSA prefill select nearly the same compressed blocks.
This path groups R rows per program, walks the union of their selected blocks
once, and applies a per-(row, token) membership mask inside one online softmax.
It also folds each query's causal tail (the not-yet-compressed partial block)
into the same online softmax.

Only used for single-request BF16 prefill with the Qwen4-35B-A3B geometry
(16 Q / 2 KV heads, head_dim 256, indexer budget 2048, compress ratio 4).
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl


@triton.jit
def _union_attn_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    idx_ptr,
    u_ptr,
    l_ptr,
    m_ptr,
    bt_ptr,
    o_ptr,
    sq_row,
    sq_head,
    so_row,
    so_head,
    sk_blk,
    sk_tok,
    sk_head,
    sv_blk,
    sv_tok,
    sv_head,
    sidx_row,
    su_tile,
    sm_tile,
    sm_row,
    num_rows,
    num_blocks,
    TOPK_BLOCKS: tl.constexpr,
    TAIL: tl.constexpr,
    R: tl.constexpr,
    BN: tl.constexpr,
    G: tl.constexpr,
    MR: tl.constexpr,
    DIM: tl.constexpr,
    PAGE: tl.constexpr,
    TW: tl.constexpr,
) -> None:
    tile = tl.program_id(0)
    kvh = tl.program_id(1)
    m_off = tl.arange(0, MR)
    d_off = tl.arange(0, DIM)
    r_idx = m_off // G
    h_idx = kvh * G + (m_off % G)
    rows = tile * R + r_idx
    row_ok = rows < num_rows

    qq = tl.load(
        q_ptr + rows[:, None] * sq_row + h_idx[:, None] * sq_head + d_off[None, :],
        mask=row_ok[:, None],
        other=0.0,
    )

    ulen = tl.load(l_ptr + tile)
    sc: tl.constexpr = (DIM**-0.5) * 1.4426950408889634
    mval = tl.full((MR,), -1.0e20, dtype=tl.float32)
    mnorm = tl.zeros((MR,), dtype=tl.float32)
    acc = tl.zeros((MR, DIM), dtype=tl.float32)

    # Union pass over the compressed-block tokens shared by the tile.
    mx = tl.cdiv(ulen, BN)
    for tb in range(0, mx):
        cols = tb * BN + tl.arange(0, BN)
        tok = tl.load(u_ptr + tile * su_tile + cols, mask=cols < ulen, other=-1)
        # Bound the logical position by the block table's addressable range
        # before turning it into a page index (matches the reference kernel).
        valid = (cols < ulen) & (tok >= 0) & (tok < TW * PAGE)
        page = tok // PAGE
        off = tok % PAGE
        phys = tl.load(bt_ptr + tl.minimum(page, TW - 1), mask=valid, other=-1)
        valid = valid & (phys >= 0) & (phys < num_blocks)
        # Page * block stride can overflow int32 for large caches; widen first.
        safe_page = tl.maximum(phys, 0).to(tl.int64)
        kk = tl.load(
            k_ptr
            + safe_page[None, :] * sk_blk
            + off[None, :] * sk_tok
            + kvh * sk_head
            + d_off[:, None],
            mask=valid[None, :],
            other=0.0,
        )
        mm = tl.load(
            m_ptr + tile * sm_tile + r_idx[:, None] * sm_row + cols[None, :],
            mask=valid[None, :],
            other=0,
        )
        s = tl.dot(qq, kk) * sc
        s = tl.where((mm != 0) & valid[None, :], s, -1.0e20)
        nx = tl.maximum(mval, tl.max(s, axis=1))
        alpha = tl.math.exp2(mval - nx)
        p = tl.math.exp2(s - nx[:, None])
        vv = tl.load(
            v_ptr
            + safe_page[:, None] * sv_blk
            + off[:, None] * sv_tok
            + kvh * sv_head
            + d_off[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        acc = tl.dot(p.to(vv.dtype), vv, acc=acc * alpha[:, None])
        mnorm = mnorm * alpha + tl.sum(p, axis=1)
        mval = nx

    # Tail pass: each query's own not-yet-compressed tokens, joined into the
    # same online softmax. There are at most compress_ratio - 1 of them.
    qf = qq.to(tl.float32)
    for j in tl.static_range(0, TAIL):
        ttok = tl.load(
            idx_ptr + rows * sidx_row + TOPK_BLOCKS + j,
            mask=row_ok,
            other=-1,
        )
        tvalid = (ttok >= 0) & (ttok < TW * PAGE)
        tpage = ttok // PAGE
        toff = ttok % PAGE
        tphys = tl.load(
            bt_ptr + tl.minimum(tpage, TW - 1), mask=tvalid, other=-1
        )
        tvalid = tvalid & (tphys >= 0) & (tphys < num_blocks)
        tsafe = tl.maximum(tphys, 0).to(tl.int64)
        tk = tl.load(
            k_ptr
            + tsafe[:, None] * sk_blk
            + toff[:, None] * sk_tok
            + kvh * sk_head
            + d_off[None, :],
            mask=tvalid[:, None],
            other=0.0,
        ).to(tl.float32)
        s = tl.sum(qf * tk, axis=1) * sc
        s = tl.where(tvalid, s, -1.0e20)
        nx = tl.maximum(mval, s)
        alpha = tl.math.exp2(mval - nx)
        p = tl.where(tvalid, tl.math.exp2(s - nx), 0.0)
        tv = tl.load(
            v_ptr
            + tsafe[:, None] * sv_blk
            + toff[:, None] * sv_tok
            + kvh * sv_head
            + d_off[None, :],
            mask=tvalid[:, None],
            other=0.0,
        )
        acc = acc * alpha[:, None] + p[:, None] * tv
        mnorm = mnorm * alpha + p
        mval = nx

    outv = acc / tl.maximum(mnorm[:, None], 1.0e-20)
    tl.store(
        o_ptr + rows[:, None] * so_row + h_idx[:, None] * so_head + d_off[None, :],
        outv,
        mask=row_ok[:, None],
    )


@triton.jit
def _build_union_kernel(
    blocks_ptr,
    u4_ptr,
    mt_ptr,
    cnt_ptr,
    nt,
    CAP: tl.constexpr,
    NB: tl.constexpr,
    R: tl.constexpr,
    Q: tl.constexpr,
    SPILL: tl.constexpr,
) -> None:
    """One program per tile: sort + dedupe 1024 int32 block ids.

    ``key = (value + 1) * CAP + slot`` fits int32 for a 1M context (value < 2**18)
    and makes the sort yield the permutation for free.  -1 padding encodes to
    ``key == slot`` so it sorts first and is dropped exactly like torch does.
    """
    tile = tl.program_id(0)
    offs = tl.arange(0, CAP)
    vals = tl.load(blocks_ptr + tile * CAP + offs)

    skey = tl.sort((vals + 1) * CAP + offs)
    val = skey // CAP - 1
    src = skey - (val + 1) * CAP  # == skey % CAP

    prev = tl.gather(val, tl.maximum(offs - 1, 0), 0)
    prev = tl.where(offs == 0, -1, prev)
    valid = val != prev  # first occurrence of each run
    pos = tl.cumsum(valid.to(tl.int32), axis=0) - 1
    total = tl.sum(valid.to(tl.int32), axis=0)

    q = tl.arange(0, Q)
    base = tile * (Q * CAP)
    tl.store(cnt_ptr + tile, total * Q)
    # Unused tail: torch leaves u == -1, so u4 == -4,-3,-2,-1 there.
    pad = (-1) * Q + q
    tl.store(
        u4_ptr + base + offs[:, None] * Q + q[None, :],
        tl.broadcast_to(pad[None, :], (CAP, Q)),
        mask=tl.broadcast_to((offs >= total)[:, None], (CAP, Q)),
    )
    tl.store(
        u4_ptr + base + pos[:, None] * Q + q[None, :],
        val[:, None] * Q + q[None, :],
        mask=tl.broadcast_to(valid[:, None], (CAP, Q)),
    )

    # Membership: every lane with a real value (duplicates included) marks its
    # source row at the rank of its value.  ``mt`` is pre-zeroed by the caller.
    row = src // NB
    one = tl.full((CAP, Q), 1, tl.int8)
    tl.store(
        mt_ptr
        + tile * (R * Q * CAP)
        + row[:, None] * (Q * CAP)
        + pos[:, None] * Q
        + q[None, :],
        one,
        mask=tl.broadcast_to((val >= 0)[:, None], (CAP, Q)),
    )

    if SPILL:
        # torch quirk: pos == -1 (only from -1 padding) writes one slot before
        # its own segment; tile 0 row 0 wraps to the last byte of the tensor.
        # Never read by the attention kernel, reproduced so bytes match.
        neg = val == -1
        onev = tl.full((Q,), 1, tl.int8)
        for rr in tl.static_range(0, R):
            if tl.sum((neg & (row == rr)).to(tl.int32), axis=0) > 0:
                f = (tile * R + rr) * CAP - 1
                if rr == 0:
                    f = tl.where(tile == 0, nt * (R * CAP) - 1, f)
                tl.store(mt_ptr + f * Q + q, onev)


def _build_union_triton(blocks: torch.Tensor, r: int, num_warps: int = 4,
                        spill: bool = True):
    """Single-launch build (bit-exact with ``_build_union_torch``)."""
    t, nb = blocks.shape
    nt = t // r
    cap = r * nb
    if nt == 0:
        dev = blocks.device
        return (
            torch.empty((0, cap * 4), dtype=torch.int32, device=dev),
            torch.empty((0, r, cap * 4), dtype=torch.int8, device=dev),
            torch.empty((0,), dtype=torch.int32, device=dev),
        )
    u4 = torch.empty((nt, cap * 4), dtype=torch.int32, device=blocks.device)
    mt = torch.zeros((nt, r, cap * 4), dtype=torch.int8, device=blocks.device)
    cnt = torch.empty((nt,), dtype=torch.int32, device=blocks.device)
    _build_union_kernel[(nt,)](
        blocks,
        u4,
        mt,
        cnt,
        nt,
        CAP=cap,
        NB=nb,
        R=r,
        Q=4,
        SPILL=1 if spill else 0,
        num_warps=num_warps,
        num_stages=1,
    )
    return u4, mt, cnt


def _build_union_torch(blocks: torch.Tensor, r: int):
    """Block ids [T, NB] -> per-tile token union + membership (GPU only)."""
    t, nb = blocks.shape
    nt = t // r
    cap = r * nb
    bf = blocks.view(nt, cap)
    vals, idx = torch.sort(bf, dim=1)
    prev = torch.cat(
        [torch.full((nt, 1), -1, dtype=vals.dtype, device=vals.device), vals[:, :-1]],
        dim=1,
    )
    valid = vals != prev
    pos = torch.cumsum(valid.to(torch.int32), dim=1) - 1
    counts = valid.sum(dim=1).to(torch.int32)
    rows = torch.arange(nt, device=blocks.device)[:, None].expand(nt, cap)
    u = torch.full((nt, cap), -1, dtype=torch.int32, device=blocks.device)
    u.view(-1)[(rows * cap + pos)[valid]] = vals[valid]
    src_row = (
        (torch.arange(cap, device=blocks.device) // nb)[None, :]
        .expand(nt, cap)
        .gather(1, idx)
    )
    m = torch.zeros((nt, r, cap), dtype=torch.int8, device=blocks.device)
    mflat = (rows * r + src_row) * cap + pos
    m.view(-1)[mflat.reshape(-1)] = 1
    u4 = (u[:, :, None] * 4 + torch.arange(4, device=blocks.device)[None, None, :]).reshape(
        nt, cap * 4
    )
    mt = m.repeat_interleave(4, dim=2).contiguous()
    return u4, mt, counts * 4


def _build_union(blocks: torch.Tensor, r: int):
    """Dispatch: ``VLLM_QSA_UNION_BUILD=1`` -> one-launch Triton kernel."""
    if os.environ.get("VLLM_QSA_UNION_BUILD", "0") == "1":
        cap = r * blocks.shape[1]
        if blocks.is_cuda and (cap & (cap - 1)) == 0 and blocks.dtype == torch.int32:
            return _build_union_triton(blocks, r)
    return _build_union_torch(blocks, r)


_STAGE_LOGS = 0
_DEBUG_PRINTED = False


def _stage_sync(tag: str, t: int) -> None:
    """Optional hard sync so a GPU fault is attributed to the right stage."""
    global _STAGE_LOGS
    if not os.environ.get("VLLM_QSA_STAGE_SYNC"):
        return
    if _STAGE_LOGS < 2000:
        print(f"[qsa-union] stage={tag} t={t}", flush=True)
        _STAGE_LOGS += 1
    torch.cuda.synchronize()


def _debug_dump(t, r, topk_blocks, q, k_cache, v_cache, logical_indices,
                block_table, blocks, u, lengths) -> None:
    global _DEBUG_PRINTED
    if not os.environ.get("VLLM_QSA_DEBUG") or _DEBUG_PRINTED or t < 2048:
        return
    _DEBUG_PRINTED = True
    print(
        "[qsa-union] "
        f"q={tuple(q.shape)} qstride={q.stride()} "
        f"idx={tuple(logical_indices.shape)} idxdtype={logical_indices.dtype} "
        f"idxstride0={logical_indices.stride(0)} "
        f"blocks=[{int(blocks.min())},{int(blocks.max())}] "
        f"cap={r * topk_blocks} "
        f"ulen=[{int(lengths.min())},{int(lengths.max())}] u_max={int(u.max())} "
        f"k={tuple(k_cache.shape)} kstride={k_cache.stride()} "
        f"v={tuple(v_cache.shape)} vstride={v_cache.stride()} "
        f"bt={tuple(block_table.shape)} btmax={int(block_table.max())} "
        f"page={k_cache.shape[1]} tw={block_table.shape[1]} t={t}",
        flush=True,
    )


def qsa_sparse_paged_attention_union(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    out: torch.Tensor,
    r: int = 2,
    block_n: int = 32,
    num_warps: int = 2,
) -> torch.Tensor:
    t, nq, dim = q.shape
    nkv = k_cache.shape[2]
    group = nq // nkv
    width = logical_indices.shape[1]
    topk_blocks = width - 3  # compress_ratio 4 -> 3 tail slots
    blocks = (logical_indices[:, 0:topk_blocks:4] // 4).to(torch.int32).contiguous()
    _stage_sync("pre", t)
    u, m, lengths = _build_union(blocks, r)
    nt = u.shape[0]
    _debug_dump(
        t, r, topk_blocks, q, k_cache, v_cache, logical_indices,
        block_table, blocks, u, lengths,
    )
    _stage_sync("build", t)
    _union_attn_kernel[(nt, nkv)](
        q,
        k_cache,
        v_cache,
        logical_indices,
        u,
        lengths,
        m,
        block_table,
        out,
        q.stride(0),
        q.stride(1),
        out.stride(0),
        out.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        logical_indices.stride(0),
        u.stride(0),
        m.stride(0),
        m.stride(1),
        t,
        k_cache.shape[0],
        TOPK_BLOCKS=topk_blocks,
        TAIL=3,
        R=r,
        BN=block_n,
        G=group,
        MR=r * group,
        DIM=dim,
        PAGE=k_cache.shape[1],
        TW=block_table.shape[1],
        num_warps=num_warps,
        num_stages=1,
    )
    _stage_sync("kernel", t)
    return out
