import torch
import vllm
from vllm import _custom_ops as vops
from vllm.model_executor.layers import qwen4_triton_gemv as Q


def ordered(t):
    u = (t.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF)
    return torch.where(u >= 0x8000, (~u) & 0xFFFF, u | 0x8000)


def exact_ulp(a, b):
    d = (ordered(a).to(torch.int64) - ordered(b).to(torch.int64)).abs()
    return int(d.max().item()), int((d > 0).sum().item()), int((d > 1).sum().item())


print("shape N K mark | max_exact_ulp n_diff n_gt1 (500 seeds)")
for (N, K), cfg in sorted(Q._DECODE_GEMV_CONFIGS.items()):
    mu = nd = ng = 0
    for seed in range(500):
        torch.manual_seed(seed)
        w = torch.randn(N, K, dtype=torch.bfloat16, device="cuda")
        x = torch.randn(1, K, dtype=torch.bfloat16, device="cuda")
        y0 = vops.wvSplitK(w, x, 104).reshape(1, N)
        yt = Q.maybe_decode_gemv(x, w)
        m, d, g = exact_ulp(yt.reshape(-1), y0.reshape(-1))
        mu = max(mu, m)
        nd += d
        ng += g
    status = "OK" if mu <= 1 else "FAIL"
    print(f"{N:7d} {K:5d} mark={cfg[3]} | max_exact_ulp={mu} total_diff={nd} total_gt1={ng} -> {status}")
