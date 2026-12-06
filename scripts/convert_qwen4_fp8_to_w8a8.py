#!/usr/bin/env python3
"""Convert the official Qwen4-35B-A3B FP8 checkpoint to W8A8 INT8.

The official checkpoint quantizes only the routed MoE experts (including the
MTP layer's experts) with 128x128 block FP8; every other module is BF16.  This
tool rewrites the expert weights as compressed-tensors ``int-quantized``
(per-output-channel, symmetric int8 weights) and leaves the rest byte-identical,
including the FP8 n-gram/PLE table.  The resulting config keeps the PLE table in
FP8 and sets ``ple_embedding_dtype=float8_e4m3fn`` so vLLM selects its FP8 PLE
method while the global quant config is compressed-tensors.

Run it with the vLLM venv (torch + safetensors) on a host with >=8 GiB free
RAM.  It streams one shard at a time; it never materializes the whole model.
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

EXPERT_WEIGHT = re.compile(
    r"^(?P<prefix>.*\.mlp\.experts\.\d+\.(?:gate_proj|up_proj|down_proj))\.weight$"
)
EXPERT_SCALE = re.compile(
    r"^(?P<prefix>.*\.mlp\.experts\.\d+\.(?:gate_proj|up_proj|down_proj))"
    r"\.weight_scale_inv$"
)

INT8_MAX = 127.0
BLOCK = 128


def _e4m3fn_lookup() -> torch.Tensor:
    """Build a float32 lookup table for OCP FP8 E4M3 (fn) bit patterns."""
    values = []
    for byte in range(256):
        sign = -1.0 if byte & 0x80 else 1.0
        exp = (byte >> 3) & 0xF
        mant = byte & 0x7
        if exp == 0:
            value = sign * (mant / 8.0) * (2.0**-6)
        elif exp == 15 and mant == 7:
            value = float("nan")
        else:
            value = sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
        values.append(value)
    return torch.tensor(values, dtype=torch.float32)


_E4M3FN = None


def _fp8_to_float(weight: torch.Tensor) -> torch.Tensor:
    """Convert E4M3FN to float32 on CPU without relying on torch fp8 support."""
    global _E4M3FN
    if _E4M3FN is None:
        _E4M3FN = _e4m3fn_lookup()
    raw = weight.view(torch.uint8).long()
    return _E4M3FN[raw]


def quantize_block_fp8(
    weight: torch.Tensor,
    scale_inv: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dequantize a block-FP8 weight and requantize it per output channel."""
    if weight.ndim != 2:
        raise ValueError(f"expected a 2-D weight, got {tuple(weight.shape)}")
    out_dim, in_dim = weight.shape
    if scale_inv.ndim != 2:
        raise ValueError(f"expected a 2-D block scale, got {tuple(scale_inv.shape)}")
    expected = ((out_dim + BLOCK - 1) // BLOCK, (in_dim + BLOCK - 1) // BLOCK)
    if tuple(scale_inv.shape) != expected:
        raise ValueError(
            f"block scale shape {tuple(scale_inv.shape)} != expected {expected}"
        )

    try:
        w = weight.to(torch.bfloat16).float()
    except (RuntimeError, TypeError):
        w = _fp8_to_float(weight)
    s = scale_inv.to(torch.float32)
    s_full = s.repeat_interleave(BLOCK, dim=0).repeat_interleave(BLOCK, dim=1)
    s_full = s_full[:out_dim, :in_dim]
    w = w * s_full

    amax = w.abs().amax(dim=1)
    scale = (amax / INT8_MAX).clamp_min(1e-8)
    q = torch.round(w / scale[:, None]).clamp(-INT8_MAX, INT8_MAX).to(torch.int8)
    return q, scale.unsqueeze(1).to(torch.float32)


def build_quant_config() -> dict:
    """compressed-tensors config: int8 experts, everything else excluded."""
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
                "targets": [
                    r"re:.*\.mlp\.experts\.\d+\.(gate_proj|up_proj|down_proj)$"
                ],
            }
        },
        "ignore": [
            "lm_head",
            r"re:.*embed_tokens.*",
            r"re:.*shared_expert.*",
            r"re:.*linear_attn.*",
            r"re:.*self_attn.*",
            r"re:.*hyper_connection.*",
            r"re:.*ple.*",
            r"re:.*mlp\.gate$",
            r"re:.*visual.*",
        ],
        "quantization_status": "compressed",
    }


def update_config(src_config: dict) -> dict:
    cfg = json.loads(json.dumps(src_config))  # deep copy
    cfg["quantization_config"] = build_quant_config()
    text = cfg.get("text_config")
    if not isinstance(text, dict):
        raise ValueError("config.json has no text_config")
    # Keep the n-gram/PLE table in FP8 while the global scheme is int8.
    text["ple_embedding_dtype"] = "float8_e4m3fn"
    cfg["ple_embedding_dtype"] = "float8_e4m3fn"
    return cfg


def convert_shard(src: Path, dst: Path, dry_run: bool) -> dict:
    tensors = load_file(str(src), device="cpu")
    out: dict[str, torch.Tensor] = {}
    converted = 0
    dropped = 0
    for name, tensor in tensors.items():
        m = EXPERT_SCALE.match(name)
        if m:
            # Paired weight is converted below; the block scale is dropped.
            dropped += 1
            continue
        m = EXPERT_WEIGHT.match(name)
        if m:
            scale_name = f"{m.group('prefix')}.weight_scale_inv"
            scale = tensors.get(scale_name)
            if scale is None:
                raise ValueError(f"{name}: missing {scale_name}")
            q, qscale = quantize_block_fp8(tensor, scale)
            out[name] = q.contiguous()
            out[f"{m.group('prefix')}.weight_scale"] = qscale.contiguous()
            converted += 1
        else:
            out[name] = tensor
    if not dry_run:
        save_file(out, str(dst), metadata={"format": "pt"})
    return (
        {
            "file": src.name,
            "converted_experts": converted,
            "dropped_block_scales": dropped,
            "tensors_out": len(out),
            "tensors_in": len(tensors),
        },
        list(out.keys()),
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True, type=Path, help="official FP8 dir")
    ap.add_argument("--dst", required=True, type=Path, help="output W8A8 dir")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only", default=None, help="only convert this shard name")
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
    if args.only:
        shards = [p for p in shards if p.name == args.only]
        if not shards:
            raise SystemExit(f"shard not found: {args.only}")

    index = json.loads((src / "model.safetensors.index.json").read_text())
    weight_map: dict[str, str] = {}
    report = []
    for shard in shards:
        out_shard = dst / shard.name
        print(f"[convert] {shard.name}", flush=True)
        info, out_names = convert_shard(shard, out_shard, args.dry_run)
        report.append(info)
        print(
            f"  experts={info['converted_experts']} "
            f"dropped_scales={info['dropped_block_scales']} "
            f"tensors={info['tensors_in']}->{info['tensors_out']}",
            flush=True,
        )
        # Rebuild the weight map from the output names.
        for name in out_names:
            weight_map[name] = shard.name

    if not args.dry_run:
        # Copy small/config files; shards are written separately.  Provenance
        # files belong to the source variant and must not be copied.
        skip = {
            "model.safetensors.index.json",
            "config.json",
            "manifest.toml",
            "model-source.md",
            "SHA256SUMS",
            "conversion-report.json",
        }
        for item in src.iterdir():
            if item.name.startswith("model-") and item.suffix == ".safetensors":
                continue
            if item.name in skip:
                continue
            target = dst / item.name
            if item.is_dir():
                shutil.copytree(item, target, dirs_exist_ok=True)
            else:
                shutil.copy2(item, target)
        cfg = update_config(json.loads((src / "config.json").read_text()))
        (dst / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
        new_index = {
            "metadata": {"format": "pt"},
            "weight_map": weight_map,
        }
        (dst / "model.safetensors.index.json").write_text(
            json.dumps(new_index, indent=1) + "\n"
        )
        (dst / "conversion-report.json").write_text(
            json.dumps(
                {
                    "src": str(src),
                    "dst": str(dst),
                    "shards": report,
                    "expert_regex": EXPERT_WEIGHT.pattern,
                },
                indent=2,
            )
            + "\n"
        )
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
