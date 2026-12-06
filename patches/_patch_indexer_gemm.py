#!/usr/bin/env python3
"""Patch vLLM's qsa_mqa_paged to dispatch to the tiled indexer GEMM."""

import pathlib
import shutil

OPS = pathlib.Path(
    "/home/magicdian/vllm033/lib/python3.12/site-packages/vllm/models/"
    "qwen4_exp/amd/ops/qsa.py"
)
BAK = OPS.with_suffix(".py.bak.indexer")

src = OPS.read_text()
if "qsa_indexer_gemm" in src:
    print("already patched")
    raise SystemExit(0)

if not BAK.exists():
    shutil.copy2(OPS, BAK)

old_import = "import math\n\nimport torch\n"
new_import = "import math\nimport os\n\nimport torch\n"
assert src.count(old_import) == 1
src = src.replace(old_import, new_import)

old_const = '_TOPK_WORKSPACE_BYTES = 1024 * 1024\n'
assert src.count(old_const) == 1
src = src.replace(
    old_const,
    old_const + "\n_INDEXER_GEMM_LOGGED = False\n",
)

old_dispatch = """    score_divisor = math.sqrt(q.shape[2]) if score_scale is None else score_scale
    if score_divisor <= 0:
        raise ValueError("QSA score scale must be positive")

    capacity = page_table.shape[1] * k_cache.shape[1]
"""
new_dispatch = """    score_divisor = math.sqrt(q.shape[2]) if score_scale is None else score_scale
    if score_divisor <= 0:
        raise ValueError("QSA score scale must be positive")

    # Prefill-only fast path: tile query rows and reuse one key tile across
    # rows and indexer heads (single request, bf16 cache).
    global _INDEXER_GEMM_LOGGED
    if (
        os.environ.get("VLLM_QSA_INDEXER_GEMM", "1") != "0"
        and q.shape[0] >= 32
        and q.dtype == torch.bfloat16
        and k_cache.dtype == torch.bfloat16
        and page_table.shape[0] == 1
        and q.shape[2] <= 128
    ):
        from .qsa_indexer_gemm import qsa_indexer_gemm

        if (os.environ.get("VLLM_QSA_INDEXER_GEMM_DEBUG")
                and not _INDEXER_GEMM_LOGGED):
            _INDEXER_GEMM_LOGGED = True
            print(
                f"[qsa-indexer-gemm] rows={q.shape[0]} cols={num_columns} "
                f"q={q.dtype} k={k_cache.dtype} "
                f"bt={tuple(page_table.shape)}",
                flush=True,
            )
        return qsa_indexer_gemm(
            q,
            k_cache,
            page_table,
            token_to_req,
            query_positions,
            sequence_lengths,
            compress_ratio,
            num_columns=num_columns,
            score_scale=score_scale,
        )

    capacity = page_table.shape[1] * k_cache.shape[1]
"""
assert src.count(old_dispatch) == 1
src = src.replace(old_dispatch, new_dispatch)
OPS.write_text(src)
print("patched", OPS)
