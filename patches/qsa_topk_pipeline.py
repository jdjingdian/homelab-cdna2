# SPDX-License-Identifier: Apache-2.0
"""Pipelined QSA indexer selection (scorer || top-k/expand) for ROCm.

``qsa_select_paged_tokens`` runs the row-chunk loop strictly sequentially:
score rows slice i, run top-k on it, expand it, then move to slice i+1.  The
scorer is compute bound (~43 TFLOPS on MI210 at 200W) while top-k is purely
HBM bound, so the top-k/expand work of slice i can run on a second stream
under the scorer of slice i+1.  Both streams touch disjoint buffers, so the
result is bit-identical to the sequential path.

Enable with ``VLLM_QSA_TOPK_PIPE=1``; the code default is off.
"""

from __future__ import annotations

import os

import torch

from vllm import _custom_ops as ops
from vllm.triton_utils import HAS_TRITON

from .qsa import expand_qsa_block_indices_cuda, qsa_mqa_paged

_AUX_STREAM = None


def _aux_stream(device) -> torch.cuda.Stream:
    global _AUX_STREAM
    if _AUX_STREAM is None:
        _AUX_STREAM = torch.cuda.Stream(device=device)
    return _AUX_STREAM


def qsa_select_paged_tokens_pipelined(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    token_topk: int,
    compress_ratio: int,
    out: torch.Tensor | None = None,
    num_columns: int | None = None,
    workspace_bytes: int = 64 * 1024 * 1024,
) -> torch.Tensor:
    rows = q.shape[0]
    output_width = token_topk + compress_ratio - 1
    if out is None:
        out = torch.empty((rows, output_width), dtype=torch.int32, device=q.device)
    if out.shape != (rows, output_width):
        raise ValueError("QSA selection output has an invalid shape")
    if not rows:
        return out

    capacity = page_table.shape[1] * k_cache.shape[1]
    block_topk = max(1, token_topk // compress_ratio)
    if num_columns is None:
        columns = capacity
    else:
        columns = max(int(num_columns), block_topk)
        columns = min((columns + 127) // 128 * 128, capacity)

    rows_per_chunk = max(1, workspace_bytes // max(columns * 4, 1))
    main = torch.cuda.current_stream()
    aux = _aux_stream(q.device)
    last_event = None
    for row_start in range(0, rows, rows_per_chunk):
        row_end = min(row_start + rows_per_chunk, rows)
        row_slice = slice(row_start, row_end)
        # scored on the main stream
        logits, visible_blocks = qsa_mqa_paged(
            q[row_slice],
            k_cache,
            page_table,
            token_to_req[row_slice],
            query_positions[row_slice],
            sequence_lengths,
            compress_ratio,
            num_columns=columns,
        )
        ready = torch.cuda.Event()
        ready.record(main)
        nrows = row_end - row_start
        blocks = torch.empty((nrows, block_topk), dtype=torch.int32, device=q.device)
        with torch.cuda.stream(aux):
            aux.wait_event(ready)
            ops.top_k_per_row_decode(
                logits,
                1,
                visible_blocks,
                blocks,
                nrows,
                logits.stride(0),
                logits.stride(1),
                block_topk,
            )
            expand_qsa_block_indices_cuda(
                blocks,
                query_positions[row_slice],
                sequence_lengths,
                token_to_req[row_slice],
                compress_ratio,
                token_topk,
                out[row_slice],
            )
            last_event = torch.cuda.Event()
            last_event.record(aux)
        # the auxiliary stream now owns these buffers until it passes the event
        logits.record_stream(aux)
        visible_blocks.record_stream(aux)
        blocks.record_stream(aux)
        out.record_stream(aux)
        del logits, visible_blocks, blocks
    if last_event is not None:
        main.wait_event(last_event)
    return out
