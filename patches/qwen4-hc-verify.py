import os, statistics, torch
DEV="cuda"; HC,H=4,2048; DIM=HC*H; EPS=1e-6

from vllm.models.qwen4_exp.amd.ops.hc import _hc_combine_norm, _hc_gate_mix

def bench(fn,iters=40,warmup=10):
    for _ in range(warmup): fn()
    torch.cuda.synchronize()
    evs=[(torch.cuda.Event(True),torch.cuda.Event(True)) for _ in range(iters)]
    for a,b in evs: a.record(); fn(); b.record()
    torch.cuda.synchronize()
    return statistics.median(sorted(a.elapsed_time(b) for a,b in evs))

print(f"{'M':>6} {'cm_old':>8} {'cm_new':>8} {'x':>5} {'cm_bit':>7} | {'gm_old':>8} {'gm_new':>8} {'x':>5} {'gm_bit':>7}")
for M in (1,4,16,64,256,976,2112,7392):
    torch.manual_seed(M)
    res=torch.randn(M,DIM,device=DEV,dtype=torch.bfloat16)*0.1
    blk=torch.randn(M,H,device=DEV,dtype=torch.bfloat16)
    inj=torch.randn(M,HC,device=DEV,dtype=torch.bfloat16)
    w=torch.randn(DIM,device=DEV,dtype=torch.bfloat16)*0.1
    x=torch.randn(M,DIM,device=DEV,dtype=torch.bfloat16)
    gate=torch.randn(M,DIM,device=DEV,dtype=torch.bfloat16)

    os.environ["QWEN4_HC_FAST"]="0"
    o0,y0=_hc_combine_norm(res,blk,inj,w,EPS,HC)
    g0=_hc_gate_mix(x,gate,HC)
    t_cm0=bench(lambda:_hc_combine_norm(res,blk,inj,w,EPS,HC))
    t_gm0=bench(lambda:_hc_gate_mix(x,gate,HC))

    os.environ["QWEN4_HC_FAST"]="1"
    o1,y1=_hc_combine_norm(res,blk,inj,w,EPS,HC)
    g1=_hc_gate_mix(x,gate,HC)
    t_cm1=bench(lambda:_hc_combine_norm(res,blk,inj,w,EPS,HC))
    t_gm1=bench(lambda:_hc_gate_mix(x,gate,HC))
    os.environ["QWEN4_HC_FAST"]="1"

    cmbit = (o1==o0).all().item() and (y1==y0).all().item()
    gmbit = (g1==g0).all().item()
    print(f"{M:6d} {t_cm0:8.4f} {t_cm1:8.4f} {t_cm0/t_cm1:5.2f} {str(cmbit):>7} | {t_gm0:8.4f} {t_gm1:8.4f} {t_gm0/t_gm1:5.2f} {str(gmbit):>7}", flush=True)
    del res,blk,inj,w,x,gate,o0,y0,g0,o1,y1,g1
    torch.cuda.empty_cache()
