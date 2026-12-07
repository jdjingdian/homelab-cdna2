"""recompute_w_u_fwd: BK/BV tile sweep at real GDN prefill shapes."""
import json, statistics, torch, triton
from vllm.third_party.flash_linear_attention.ops.wy_fast import recompute_w_u_fwd_kernel
DEV="cuda"
B,T,H,Hg,K,V,BT = 1,8192,32,16,128,128,64

def bench(fn,iters=30,warmup=10):
    for _ in range(warmup): fn()
    torch.cuda.synchronize()
    evs=[(torch.cuda.Event(True),torch.cuda.Event(True)) for _ in range(iters)]
    for a,b in evs: a.record(); fn(); b.record()
    torch.cuda.synchronize()
    return statistics.median(sorted(a.elapsed_time(b) for a,b in evs))

torch.manual_seed(0)
k=torch.randn(B,T,Hg,K,device=DEV,dtype=torch.bfloat16)
v=torch.randn(B,T,H,V,device=DEV,dtype=torch.bfloat16)
beta=torch.rand(B,T,H,device=DEV,dtype=torch.bfloat16)
g=(-torch.rand(B,T,H,device=DEV,dtype=torch.float32)*0.1)
A=torch.randn(B,T,H,BT,device=DEV,dtype=torch.bfloat16)*0.1
NT=T//BT
ref=None
out={}
for BK,BV in [(64,64),(128,64),(64,128),(128,128),(32,32)]:
    w=k.new_empty(B,T,H,K); u=torch.empty_like(v)
    def run():
        recompute_w_u_fwd_kernel[(NT,B*H)](k,v,beta,w,u,A,g,None,None,T,
            H=H,Hg=Hg,K=K,V=V,BT=BT,BK=BK,BV=BV)
    run(); torch.cuda.synchronize()
    if ref is None:
        ref=(w.clone(),u.clone()); d=0.0; db=True
    else:
        d=(w.float()-ref[0].float()).abs().max().item(); db=bool((w==ref[0]).all().item() and (u==ref[1]).all().item())
    t=bench(run)
    out[f"BK{BK}_BV{BV}"]=[round(t,4),round(d,7),db]
    print(f"BK={BK} BV={BV} t={t:.4f}ms bit={db} maxerr={d:.2e}",flush=True)
    del w,u
print(json.dumps(out))
