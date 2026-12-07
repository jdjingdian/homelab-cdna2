#!/usr/bin/env python3
"""Tail-shape MoE timing at 200W with resolved production configs."""
import torch
from triton.testing import do_bench
import vllm.model_executor.layers.fused_moe.fused_moe as fm
from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts_impl

DEV = "cuda"
E, NB, K = 256, 512, 2048
torch.manual_seed(0)
W1 = torch.randint(-127, 127, (E, 2 * NB, K), dtype=torch.int8, device=DEV)
W2 = torch.randint(-127, 127, (E, K, NB), dtype=torch.int8, device=DEV)
W1S = (torch.rand(E, 2 * NB, device=DEV) + 0.5) * 0.01
W2S = (torch.rand(E, NB, device=DEV) + 0.5) * 0.01

CFG = {
    7392: dict(BLOCK_SIZE_M=128, BLOCK_SIZE_N=256, BLOCK_SIZE_K=128, GROUP_SIZE_M=1,
               num_warps=8, num_stages=2, waves_per_eu=0, matrix_instr_nonkdim=16, kpack=2),
    2112: dict(BLOCK_SIZE_M=128, BLOCK_SIZE_N=128, BLOCK_SIZE_K=64, GROUP_SIZE_M=8,
               num_warps=8, num_stages=2, waves_per_eu=0, matrix_instr_nonkdim=16, kpack=2),
    980: dict(BLOCK_SIZE_M=64, BLOCK_SIZE_N=128, BLOCK_SIZE_K=128, GROUP_SIZE_M=8,
              num_warps=8, num_stages=2, waves_per_eu=0, matrix_instr_nonkdim=16, kpack=2),
}


def run(cfg, h, w, t):
    fm.try_get_optimal_moe_config = lambda *a, **kk: dict(cfg)
    return fused_experts_impl(h, W1, W2, w, t, activation="silu",
                              use_int8_w8a8=True, per_channel_quant=True,
                              w1_scale=W1S, w2_scale=W2S, global_num_experts=E)


d = torch.load("/tmp/moe_routing_L20.pt", map_location="cpu")
hs = d["hidden_states"].to(DEV)
tw = d["topk_weights"].to(DEV).contiguous()
ti = d["topk_ids"].to(DEV).to(torch.int32).contiguous()

g = torch.Generator(device=DEV); g.manual_seed(7)
idx_all = torch.randperm(hs.shape[0], device=DEV, generator=g)
tot = 0.0
print("M     cfg(BM/BN/BK/G/w)      ms      GFLOP  TFLOPS", flush=True)
for M in (7392, 2112, 980, 676):
    idx = idx_all[:M]
    h, w, t = (hs, tw, ti) if M == 7392 else (hs[idx].contiguous(), tw[idx].contiguous(), ti[idx].contiguous())
    cfg = CFG[M]
    run(cfg, h, w, t); torch.cuda.synchronize()
    ms = float(do_bench(lambda: run(cfg, h, w, t), warmup=40, rep=300, return_mode="median"))
    fl = 2.0 * M * 8 * (2 * NB * K + NB * K) / 1e9
    print(f"{M:<5d} {cfg['BLOCK_SIZE_M']}/{cfg['BLOCK_SIZE_N']}/{cfg['BLOCK_SIZE_K']}/"
          f"{cfg['GROUP_SIZE_M']}/w{cfg['num_warps']} {ms:7.4f} {fl:7.1f} {fl/ms:6.1f}", flush=True)
