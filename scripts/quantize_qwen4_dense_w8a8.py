#!/usr/bin/env python3
"""Quantize Qwen4-35B-A3B dense projections from BF16 to W8A8 INT8.

Input is the expert-only W8A8 INT8 checkpoint produced by
``convert_qwen4_fp8_to_w8a8.py``.  This tool rewrites selected BF16 dense
weights (per-output-channel symmetric int8 weights + dynamic per-token int8
activations) and leaves everything else byte-identical.

v1 targets (safe, standard quantized loaders):
  * self_attn.{q,k,v,o}_proj      (QSA layers)
  * linear_attn.out_proj          (GDN layers)

Deliberately excluded:
  * linear_attn.in_proj_qkvz      (packed 2-checkpoint -> 4-shard merge;
                                    needs a merged checkpoint name for scales)
  * hyper_connection.*            (model code passes quant_config=None)
  * mlp.shared_expert.*           (kept BF16 for quality)
  * mlp.gate, shared_expert_gate  (routers, quality-sensitive)
  * indexer.*, all norms, PLE, lm_head, embeddings, visual

Run with the vLLM venv on a host with >= 8 GiB free RAM; it streams one shard at
a time.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import torch

try:
    from safetensors.torch import load_file, save_file
except Exception as exc:  # pragma: no cover
    raise SystemExit(f"safetensors is required: {exc}") from exc

INT8_MAX = 127.0

TARGET_PATTERNS = [
    re.compile(r"^(?P<prefix>.*\.self_attn\.(?:q_proj|k_proj|v_proj|o_proj))\.weight$"),
    re.compile(r"^(?P<prefix>.*\.linear_attn\.out_proj)\.weight$"),
]

TARGET_CONFIGS = [
    r"re:.*\.mlp\.experts\.\d+\.(gate_proj|up_proj|down_proj)$",
    r"re:.*\.self_attn\.(q_proj|k_proj|v_proj|o_proj)$",
    r"re:.*\.linear_attn\.out_proj$",
]

IGNORE_CONFIGS = [
    "lm_head",
    r"re:.*embed_tokens.*",
    r"re:.*shared_expert.*",
    r"re:.*hyper_connection.*",
    r"re:.*ple.*",
    r"re:.*mlp\.gate$",
    r"re:.*visual.*",
]


def quantize_per_channel(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """BF16/FP32 weight -> symmetric int8 + per-output-channel scale."""
    if weight.ndim != 2:
        raise ValueError(f"expected a 2-D weight, got {tuple(weight.shape)}")
    w = weight.to(torch.float32)
    amax = w.abs().amax(dim=1)
    scale = (amax / INT8_MAX).clamp_min(1e-8)
    q = torch.round(w / scale[:, None]).clamp(-INT8_MAX, INT8_MAX).to(torch.int8)
    return q.contiguous(), scale.unsqueeze(1).to(torch.float32).contiguous()


def build_quant_config() -> dict:
    return {
        "quant_method": "compressed-tensors",
        "format": "int-quantized",
        "config_groups": {
            "group_0": {
                "format": "int-quantized",
                "weights": {
                    "num_bits": 8,
                    "type": "int",
                    "strategy": "channel",
                    "symmetric": True,
                    "dynamic": False,
                    "group_size": None,
                    "block_structure": None,
                    "actorder": None,
                    "observer": "minmax",
                    "observer_kwargs": {},
                },
                "input_activations": {
                    "num_bits": 8,
                    "type": "int",
                    "strategy": "token",
                    "symmetric": True,
                    "dynamic": True,
                    "group_size": None,
                    "block_structure": None,
                    "actorder": None,
                    "observer": None,
                    "observer_kwargs": {},
                },
                "output_activations": None,
                "targets": TARGET_CONFIGS,
            }
        },
        "ignore": IGNORE_CONFIGS,
        "quantization_status": "compressed",
    }


def update_config(src_config: dict) -> dict:
    cfg = json.loads(json.dumps(src_config))
    cfg["quantization_config"] = build_quant_config()
    text = cfg.get("text_config")
    if not isinstance(text, dict):
        raise ValueError("config.json has no text_config")
    text["ple_embedding_dtype"] = "float8_e4m3fn"
    cfg["ple_embedding_dtype"] = "float8_e4m3fn"
    return cfg


def match_target(name: str) -> str | None:
    if name.startswith("mtp."):
        return None
    for pat in TARGET_PATTERNS:
        m = pat.match(name)
        if m:
            return m.group("prefix")
    return None


def convert_shard(src: Path, dst: Path, dry_run: bool) -> tuple[dict, list[str], list[str]]:
    tensors = load_file(str(src), device="cpu")
    out: dict[str, torch.Tensor] = {}
    converted: list[str] = []
    for name, tensor in tensors.items():
        prefix = match_target(name)
        if prefix is None:
            out[name] = tensor
            continue
        if tensor.dtype not in (torch.bfloat16, torch.float32, torch.float16):
            raise ValueError(f"{name}: unexpected dtype {tensor.dtype}")
        if f"{prefix}.weight_scale" in tensors:
            raise ValueError(f"{name}: weight_scale already present")
        q, scale = quantize_per_channel(tensor)
        out[name] = q
        out[f"{prefix}.weight_scale"] = scale
        converted.append(name)
    if not dry_run:
        save_file(out, str(dst), metadata={"format": "pt"})
    return (
        {
            "file": src.name,
            "converted": len(converted),
            "tensors_in": len(tensors),
            "tensors_out": len(out),
        },
        list(out.keys()),
        converted,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True, type=Path)
    ap.add_argument("--dst", required=True, type=Path)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    src: Path = args.src
    dst: Path = args.dst
    if not (src / "config.json").is_file():
        raise SystemExit(f"not a model dir: {src}")
    if not args.dry_run:
        dst.mkdir(parents=True, exist_ok=True)

    shards = sorted(src.glob("model-*.safetensors"))
    if not shards:
        raise SystemExit(f"no model-*.safetensors under {src}")

    weight_map: dict[str, str] = {}
    report = []
    total = 0
    for shard in shards:
        print(f"[convert] {shard.name}", flush=True)
        info, out_names, converted = convert_shard(shard, dst / shard.name, args.dry_run)
        report.append(info)
        total += info["converted"]
        print(f"  dense={info['converted']} tensors={info['tensors_in']}->{info['tensors_out']}", flush=True)
        for name in out_names:
            weight_map[name] = shard.name

    print(f"[convert] total dense tensors quantized: {total}", flush=True)
    if not args.dry_run:
        for item in src.iterdir():
            if item.name.startswith("model-") and item.suffix == ".safetensors":
                continue
            if item.name in {"model.safetensors.index.json", "config.json"}:
                continue
            target = dst / item.name
            if item.is_dir():
                shutil.copytree(item, target, dirs_exist_ok=True)
            else:
                shutil.copy2(item, target)
        cfg = update_config(json.loads((src / "config.json").read_text()))
        (dst / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
        (dst / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {"format": "pt"}, "weight_map": weight_map}, indent=1) + "\n"
        )
        (dst / "conversion-report-dense.json").write_text(
            json.dumps(
                {
                    "src": str(src),
                    "dst": str(dst),
                    "total_dense_tensors": total,
                    "targets": TARGET_CONFIGS,
                    "ignore": IGNORE_CONFIGS,
                    "shards": report,
                },
                indent=2,
            )
            + "\n"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
