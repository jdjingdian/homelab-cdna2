#!/usr/bin/env python3
"""Add a one-shot real-input dump to the QSA indexer select path."""

import pathlib
import shutil

OPS = pathlib.Path(
    "/home/magicdian/vllm033/lib/python3.12/site-packages/vllm/models/"
    "qwen4_exp/amd/ops/qsa.py"
)
BAK = OPS.with_name("qsa.py.bak.idxdump")

src = OPS.read_text()
if "_QSA_INDEXER_DUMPED" in src:
    print("already patched")
    raise SystemExit(0)

if not BAK.exists():
    shutil.copy2(OPS, BAK)

old_flag = "_INDEXER_GEMM_LOGGED = False\n"
assert src.count(old_flag) == 1
src = src.replace(old_flag, old_flag + "_QSA_INDEXER_DUMPED = False\n")

old_block = """        columns = min((columns + 127) // 128 * 128, capacity)
    rows_per_chunk = max(1, _LOGITS_WORKSPACE_BYTES // max(columns * 4, 1))
"""
new_block = """        columns = min((columns + 127) // 128 * 128, capacity)
    global _QSA_INDEXER_DUMPED
    if (
        os.environ.get("QSA_INDEXER_DUMP")
        and not _QSA_INDEXER_DUMPED
        and rows >= 32
        and columns >= int(os.environ.get("QSA_INDEXER_DUMP_MIN", "60000"))
        and not torch.cuda.is_current_stream_capturing()
    ):
        _QSA_INDEXER_DUMPED = True
        torch.save(
            {
                "q": q.detach().cpu(),
                "k_cache": k_cache.detach().cpu(),
                "page_table": page_table.detach().cpu(),
                "token_to_req": token_to_req.detach().cpu(),
                "query_positions": query_positions.detach().cpu(),
                "sequence_lengths": sequence_lengths.detach().cpu(),
                "compress_ratio": int(compress_ratio),
                "columns": int(columns),
            },
            os.environ.get("QSA_INDEXER_DUMP_PATH", "/tmp/qsa_indexer_dump.pt"),
        )
        print(f"[qsa-indexer-dump] rows={rows} cols={columns}", flush=True)
    rows_per_chunk = max(1, _LOGITS_WORKSPACE_BYTES // max(columns * 4, 1))
"""
assert src.count(old_block) == 1
src = src.replace(old_block, new_block)
OPS.write_text(src)
print("patched", OPS)
