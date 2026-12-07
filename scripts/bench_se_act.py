#!/usr/bin/env python3
"""Bench shared-expert activation path: inductor-style native vs _C.silu_and_mul."""
import torch
import torch.nn.functional as F

import vllm._custom_ops as ops


def native(x):
    d = x.shape[-1] // 2
    return F.silu(x[..., :d]) * x[..., d:]


def custom(x):
    d = x.shape[-1] // 2
    out = torch.empty(x.shape[:-1] + (d,), dtype=x.dtype, device=x.device)
    torch.ops._C.silu_and_mul(out, x)
    return out


def timeit(fn, iters=300, warmup=30):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(iters):
        fn()
    e1.record(); torch.cuda.synchronize()
    return e0.elapsed_time(e1) / iters


def main():
    torch.manual_seed(0)
    for M in (7392, 8192, 2112, 980):
        H = 1024
        for scale in (0.1, 3.0, 30.0):
            x = (torch.randn(M, H, device="cuda", dtype=torch.float32) * scale).to(torch.bfloat16)
            a = native(x); b = custom(x)
            torch.cuda.synchronize()
            neq = (a != b).sum().item()
            md = (a.float() - b.float()).abs().max().item()
            print(f"M={M} scale={scale}: neq={neq} maxabs={md:.3e}")
    M, H = 7392, 1024
    x = (torch.randn(M, H, device="cuda", dtype=torch.float32) * 0.1).to(torch.bfloat16)
    xc = x
    cn = torch.compile(native, fullgraph=True)
    oc = cn(xc)
    for name, fn in (("native-eager", lambda: native(x)),
                     ("compiled-inductor", lambda: cn(x)),
                     ("_C.silu_and_mul", lambda: custom(x))):
        t = timeit(fn)
        print(f"{name}: {t*1e3:.1f} us")
    # full shared-expert pattern: gate_up GEMM is separate; here just act
    print("neq compiled vs custom:", (cn(x) != custom(x)).sum().item())


if __name__ == "__main__":
    main()
