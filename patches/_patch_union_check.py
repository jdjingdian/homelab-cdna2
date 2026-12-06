#!/usr/bin/env python3
"""Gate the union path to chunks with a >=2048-token prefix, and add a
one-shot union-vs-original attention check on real inputs."""

import pathlib
import shutil

OPS = pathlib.Path(
    "/home/magicdian/vllm033/lib/python3.12/site-packages/vllm/models/"
    "qwen4_exp/amd/qsa.py"
)
BAK = OPS.with_name("qsa.py.bak.unionfix2")

src = OPS.read_text()
if "_UNION_CHECKED" in src:
    print("already patched")
    raise SystemExit(0)

if not BAK.exists():
    shutil.copy2(OPS, BAK)

old_import = "import torch\n"
assert src.count(old_import) >= 1
src = src.replace(old_import, old_import + "\n_UNION_CHECKED = False\n", 1)

old_call = """        if self._use_union_path(
            num_tokens, logical_indices, key_cache, value_cache
        ):
"""
new_call = """        chunk_start = int(attn_metadata.max_seq_len) - num_tokens
        if self._use_union_path(
            num_tokens, logical_indices, key_cache, value_cache, chunk_start
        ):
"""
assert src.count(old_call) == 1
src = src.replace(old_call, new_call)

old_def = (
    "    def _use_union_path(self, num_tokens, logical_indices, "
    "key_cache, value_cache):\n"
)
new_def = (
    "    def _use_union_path(self, num_tokens, logical_indices, "
    "key_cache, value_cache, chunk_start: int = 0):\n"
)
assert src.count(old_def) == 1
src = src.replace(old_def, new_def)

old_cond = "            and num_tokens % 2 == 0\n"
new_cond = (
    "            and num_tokens % 2 == 0\n"
    "            # Rows before 2048 tokens interleave the tail/padding in the\n"
    "            # first TOPK slots; the union build assumes 512 full blocks.\n"
    "            and chunk_start >= 2048\n"
)
assert src.count(old_cond) == 1
src = src.replace(old_cond, new_cond)

old_union_call = """            qsa_sparse_paged_attention_union(
                query[:num_tokens],
                key_cache,
                value_cache,
                logical_indices,
                attn_metadata.block_table,
                token_to_req,
                output[:num_tokens],
            )
"""
new_union_call = old_union_call + """            global _UNION_CHECKED
            if (os.environ.get("VLLM_QSA_UNION_CHECK")
                    and not _UNION_CHECKED):
                _UNION_CHECKED = True
                out_ref = torch.empty_like(output[:num_tokens])
                qsa_sparse_paged_attention(
                    query[:num_tokens],
                    key_cache,
                    value_cache,
                    logical_indices,
                    attn_metadata.block_table,
                    token_to_req,
                    out_ref,
                )
                diff = (
                    output[:num_tokens].float() - out_ref.float()
                ).abs()
                print(
                    f"[qsa-union-check] t={num_tokens} "
                    f"chunk_start={chunk_start} "
                    f"max={diff.max().item():.6f} "
                    f"mean={diff.mean().item():.6g}",
                    flush=True,
                )
"""
assert src.count(old_union_call) == 1
src = src.replace(old_union_call, new_union_call)

OPS.write_text(src)
print("patched", OPS)
