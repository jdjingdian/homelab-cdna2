#!/usr/bin/env python3
"""Stream-convert official Qwen4-35B-A3B-FP8 -> Mixed Routed-INT4-G128 + Dense-INT8 on MI210 GPU.

Group 0 (Routed Experts, pack-quantized W4A16 symmetric G128, MSE-optimal clipping):
  - re:.*\.mlp\.experts\.\d+\.(gate_proj|up_proj|down_proj)$
Group 1 (Dense Projections, int-quantized W8A8/W8A16 per-channel symmetric INT8):
  - re:.*\.linear_attn\.(in_proj_qkv|in_proj_z|out_proj)$
  - re:.*\.self_attn\.(q_proj|k_proj|v_proj|o_proj)$
  - re:.*\.mlp\.shared_expert\.(gate_proj|up_proj|down_proj)$
Untouched BF16/FP8:
  - embed_tokens, lm_head, hyper_connection, mlp.gate, shared_expert_gate,
    in_proj_a, in_proj_b, conv1d, indexer, norms, visual, FP8 PLE table.
"""
import json, re, shutil, time
from pathlib import Path
import torch
from safetensors.torch import load_file, save_file

SRC = Path("/mnt/qnap/llm-models/Qwen4-35B-A3B/Qwen-Qwen4-35B-A3B-FP8")
DST = Path("/mnt/qnap/llm-models/Qwen4-35B-A3B/local-Qwen4-35B-A3B-MoE4-Dense8")
DEV = torch.device("cuda:0")
GROUP_SIZE = 128
FP8_BLOCK = 128

EXPERT_W_RE = re.compile(r"^(?P<prefix>.*\.mlp\.experts\.\d+\.(?:gate_proj|up_proj|down_proj))\.weight$")
EXPERT_S_RE = re.compile(r"^(?P<prefix>.*\.mlp\.experts\.\d+\.(?:gate_proj|up_proj|down_proj))\.weight_scale_inv$")
DENSE_W_RE = re.compile(
    r"^(?P<prefix>model\.language_model\.layers\.\d+\.(?:"
    r"linear_attn\.(?:in_proj_qkv|in_proj_z|out_proj)|"
    r"self_attn\.(?:q_proj|k_proj|v_proj|o_proj)|"
    r"mlp\.shared_expert\.(?:gate_proj|up_proj|down_proj)"
    r"))\.weight$"
)

# Build E4M3FN lookup table on GPU (gfx90a has no native fp8 cast)
vals = []
for byte in range(256):
    sign = -1.0 if (byte & 0x80) else 1.0
    exp = (byte >> 3) & 0xF
    mant = byte & 0x7
    if exp == 0:
        v = sign * (mant / 8.0) * (2.0 ** -6)
    elif exp == 15 and mant == 7:
        v = 0.0
    else:
        v = sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
    vals.append(v)
E4M3_LUT = torch.tensor(vals, dtype=torch.float32, device=DEV)

def dequant_fp8_gpu(w_fp8: torch.Tensor, scale_inv: torch.Tensor) -> torch.Tensor:
    raw = w_fp8.view(torch.uint8).to(DEV, non_blocking=True).long()
    wf = E4M3_LUT[raw]
    s = scale_inv.to(DEV, dtype=torch.float32, non_blocking=True)
    N, K = wf.shape
    s_full = s.repeat_interleave(FP8_BLOCK, dim=0).repeat_interleave(FP8_BLOCK, dim=1)[:N, :K]
    return wf * s_full

def quant_int4_g128_mse_gpu(w_fp32: torch.Tensor):
    """Quantize [N, K] fp32 -> weight_packed [N, K//8] int32, weight_scale [N, K//128] bf16, weight_shape [2] int64."""
    N, K = w_fp32.shape
    assert K % GROUP_SIZE == 0
    ng = K // GROUP_SIZE
    wg = w_fp32.view(N, ng, GROUP_SIZE)
    amax = wg.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)

    # MSE-optimal symmetric clipping alpha search over 7 grid points on GPU
    best_mse = torch.full((N, ng), float("inf"), dtype=torch.float32, device=DEV)
    best_scale = amax.squeeze(-1) / 7.0
    for alpha in (0.78, 0.84, 0.89, 0.93, 0.96, 0.985, 1.0):
        sc = (amax * alpha) / 7.0  # [N, ng, 1]
        q = torch.round(wg / sc).clamp(-7.0, 7.0)
        recon = q * sc
        mse = (wg - recon).pow(2).mean(dim=-1)  # [N, ng]
        better = mse < best_mse
        best_mse = torch.where(better, mse, best_mse)
        best_scale = torch.where(better, sc.squeeze(-1), best_scale)

    # Cast scale to bf16 FIRST so q uses exact runtime bf16 scale!
    scale_bf16 = best_scale.to(torch.bfloat16)
    sc_f = scale_bf16.float().clamp_min(1e-8).unsqueeze(-1)
    q_s4 = torch.round(wg / sc_f).clamp(-8, 7).to(torch.int32)
    recon = q_s4.float() * sc_f
    cos = torch.nn.functional.cosine_similarity(wg.reshape(-1), recon.reshape(-1), dim=0).item()

    # Offset-binary +8 -> [0..15] packed 8 nibbles little-endian per int32 along K
    q_u4 = (q_s4 + 8).view(N, K // 8, 8)
    shifts = torch.arange(0, 32, 4, dtype=torch.int32, device=DEV).view(1, 1, 8)
    packed = (q_u4 << shifts).sum(dim=-1, dtype=torch.int32)  # exact bitwise OR since non-overlapping 4-bit fields
    w_shape = torch.tensor([N, K], dtype=torch.int64)
    return packed.cpu().contiguous(), scale_bf16.cpu().contiguous(), w_shape, cos

def quant_int8_channel_gpu(w_bf16: torch.Tensor):
    """Quantize [N, K] bf16 -> weight [N, K] int8, weight_scale [N, 1] fp32."""
    wf = w_bf16.to(DEV, dtype=torch.float32, non_blocking=True)
    amax = wf.abs().amax(dim=1, keepdim=True)
    scale = (amax / 127.0).clamp_min(1e-8)
    q = torch.round(wf / scale).clamp(-127, 127).to(torch.int8)
    cos = torch.nn.functional.cosine_similarity(wf.reshape(-1), (q.float() * scale).reshape(-1), dim=0).item()
    return q.cpu().contiguous(), scale.cpu().contiguous(), cos

def build_mixed_quant_config():
    return {
        "quant_method": "compressed-tensors",
        "format": "mixed-precision",
        "config_groups": {
            "group_0": {
                "format": "pack-quantized",
                "weights": {
                    "num_bits": 4,
                    "type": "int",
                    "strategy": "group",
                    "group_size": GROUP_SIZE,
                    "symmetric": True,
                    "dynamic": False,
                    "block_structure": None,
                    "actorder": None,
                    "observer": "minmax",
                    "observer_kwargs": {},
                },
                "input_activations": None,
                "output_activations": None,
                "targets": [
                    r"re:.*\.mlp\.experts\.\d+\.(gate_proj|up_proj|down_proj)$"
                ],
            },
            "group_1": {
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
                    r"re:^model\.(?:language_model\.)?layers\.\d+\.linear_attn\.(in_proj_qkv|in_proj_z|out_proj)$",
                    r"re:^model\.(?:language_model\.)?layers\.\d+\.(?:self_attn\.)?(q_proj|k_proj|v_proj|o_proj)$",
                    r"re:^model\.(?:language_model\.)?layers\.\d+\.mlp\.shared_expert\.(gate_proj|up_proj|down_proj)$",
                ],
            },
        },
        "ignore": [
            "lm_head",
            r"re:.*embed_tokens.*",
            r"re:.*hyper_connection.*",
            r"re:.*ple.*",
            r"re:.*mlp\.gate$",
            r"re:.*shared_expert_gate$",
            r"re:.*in_proj_a$",
            r"re:.*in_proj_b$",
            r"re:.*indexer.*",
            r"re:.*conv1d.*",
            r"re:.*visual.*",
            r"re:^mtp\.(?!.*mlp\.experts\.).*",
        ],
        "quantization_status": "compressed",
    }

DST.mkdir(parents=True, exist_ok=True)
t0 = time.time()

# Copy non-safetensors metadata & tokenizer files
for p in SRC.iterdir():
    if p.name.endswith(".safetensors") or p.name in ("model.safetensors.index.json", "config.json", "SHA256SUMS", "manifest.toml", "model-source.md"):
        continue
    dst_p = DST / p.name
    if p.is_dir():
        if dst_p.exists(): shutil.rmtree(dst_p)
        shutil.copytree(p, dst_p)
    else:
        shutil.copy2(p, dst_p)

# Write updated config.json
cfg = json.loads((SRC / "config.json").read_text())
cfg["quantization_config"] = build_mixed_quant_config()
cfg["ple_embedding_dtype"] = "float8_e4m3fn"
cfg["text_config"]["ple_embedding_dtype"] = "float8_e4m3fn"
(DST / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

shards = sorted(SRC.glob("model-*.safetensors"))
new_weight_map = {}
total_bytes = 0
int4_cos_list, int8_cos_list = [], []
n_int4, n_int8 = 0, 0

for idx_s, sh in enumerate(shards, 1):
    ts = time.time()
    tensors = load_file(str(sh), device="cpu")
    out = {}
    for name, ten in tensors.items():
        if EXPERT_S_RE.match(name):
            continue
        me = EXPERT_W_RE.match(name)
        if me:
            pref = me.group("prefix")
            sc = tensors[f"{pref}.weight_scale_inv"]
            wf = dequant_fp8_gpu(ten, sc)
            packed, s_bf16, w_shape, cos = quant_int4_g128_mse_gpu(wf)
            out[f"{pref}.weight_packed"] = packed
            out[f"{pref}.weight_scale"] = s_bf16
            out[f"{pref}.weight_shape"] = w_shape
            int4_cos_list.append(cos)
            n_int4 += 1
            continue
        md = DENSE_W_RE.match(name)
        if md:
            pref = md.group("prefix")
            q8, s8, cos = quant_int8_channel_gpu(ten)
            out[f"{pref}.weight"] = q8
            out[f"{pref}.weight_scale"] = s8
            int8_cos_list.append(cos)
            n_int8 += 1
            continue
        out[name] = ten

    dst_sh = DST / sh.name
    save_file(out, str(dst_sh), metadata={"format": "pt"})
    for k, v in out.items():
        new_weight_map[k] = sh.name
        total_bytes += v.numel() * v.element_size()
    print(f"[{idx_s:2d}/{len(shards)}] {sh.name}: {len(out)} tensors, {dst_sh.stat().st_size/1048576:.1f} MiB ({time.time()-ts:.1f}s)", flush=True)

index_obj = {"metadata": {"total_size": total_bytes}, "weight_map": new_weight_map}
(DST / "model.safetensors.index.json").write_text(json.dumps(index_obj, indent=2) + "\n")
print(f"\nCONVERSION COMPLETE in {time.time()-t0:.1f}s!", flush=True)
print(f"  Total weight size: {total_bytes / (1024**3):.2f} GiB (incl. 20.5 GiB FP8 PLE + MTP + visual)", flush=True)
print(f"  INT4-G128 routed expert matrices: {n_int4}, avg_cos={sum(int4_cos_list)/len(int4_cos_list):.6f}, min_cos={min(int4_cos_list):.6f}", flush=True)
print(f"  INT8-ch dense matrices: {n_int8}, avg_cos={sum(int8_cos_list)/len(int8_cos_list):.6f}, min_cos={min(int8_cos_list):.6f}", flush=True)
