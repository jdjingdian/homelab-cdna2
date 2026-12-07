import os
import torch

from vllm.models.qwen4_exp.amd.ops.hc import _hc_gate_mix

HC, H = 4, 2048
DIM = HC * H

torch.manual_seed(7392)
x = torch.randn(7392, DIM, device="cuda", dtype=torch.bfloat16)
gate = torch.randn(7392, DIM, device="cuda", dtype=torch.bfloat16)
os.environ["QWEN4_HC_FAST"] = "0"
g0 = _hc_gate_mix(x, gate, HC)
os.environ["QWEN4_HC_FAST"] = "1"
g1 = _hc_gate_mix(x, gate, HC)

af, bf = g0.float(), g1.float()
diff = (bf - af).abs()
idx = torch.topk(diff.flatten(), 8).indices.tolist()
for i in idx:
    r, c = divmod(i, DIM)
    print(f"g0={af[r,c].item():.8f} g1={bf[r,c].item():.8f} diff={diff[r,c].item():.8e} "
          f"rel={diff[r,c].item()/max(abs(af[r,c].item()),1e-30):.3e}")
print("abs diff quantiles:",
      [float(torch.quantile(diff, q)) for q in (0.5, 0.9, 0.99, 0.999, 1.0)])
print("share of diffs <=2^-8:", float((diff <= 2 ** -8).float().mean()))
