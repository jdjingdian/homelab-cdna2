"""Compare (rocBLAS up-GEMM + tuned gate_mix) vs fused Triton up-GEMM+gate_mix."""
import os, json, statistics
import torch, triton, triton.language as tl
torch.manual_seed(0)
DEV="cuda"; HC,H=4,2048; DIM=HC*H; LR=256; K=LR; N=DIM

@triton.jit
def gm2048(x_ptr,g_ptr,y_ptr,sx,sg,sy,HC_DIM: tl.constexpr,HC: tl.constexpr,BLOCK: tl.constexpr):
    row=tl.program_id(0)
    offs=tl.arange(0,BLOCK); m=offs<HC_DIM
    acc=tl.zeros([BLOCK],dtype=tl.float32)
    for s in tl.static_range(HC):
        o=s*HC_DIM+offs
        gg=tl.load(g_ptr+row*sg+o,m,other=0.0)
        xx=tl.load(x_ptr+row*sx+o,m,other=0.0)
        acc+=tl.sigmoid(gg.to(tl.float32))*xx.to(tl.float32)
    acc/=HC
    tl.store(y_ptr+row*sy+offs,acc,m)

@triton.jit
def up_gate(A, W, XN, OUT, M, sam, sak, swn, swk, sxm, sxn, som,
            K: tl.constexpr, H: tl.constexpr, HC: tl.constexpr,
            BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m=tl.program_id(0); pid_n=tl.program_id(1)
    rm=pid_m*BM+tl.arange(0,BM); rn=pid_n*BN+tl.arange(0,BN)
    mask_m=rm<M
    rk=tl.arange(0,BK)
    a_base=A+rm[:,None]*sam+rk[None,:]*sak
    acc=tl.zeros([BM,BN],dtype=tl.float32)
    for s in tl.static_range(HC):
        cols=s*H+rn
        w_ptr=W+cols[None,:]*swn+rk[:,None]*swk
        a_ptr=a_base
        accs=tl.zeros([BM,BN],dtype=tl.float32)
        for k in range(0,K,BK):
            a=tl.load(a_ptr,mask=mask_m[:,None],other=0.0)
            b=tl.load(w_ptr)
            accs+=tl.dot(a,b)
            a_ptr+=BK*sak; w_ptr+=BK*swk
        xn=tl.load(XN+rm[:,None]*sxm+cols[None,:]*sxn,mask=mask_m[:,None],other=0.0).to(tl.float32)
        acc+=tl.sigmoid(accs)*xn
    acc=acc/HC
    tl.store(OUT+rm[:,None]*som+rn[None,:],acc.to(OUT.dtype.element_ty),mask=mask_m[:,None])

def bench(fn,iters=30,warmup=10):
    for _ in range(warmup): fn()
    torch.cuda.synchronize()
    evs=[(torch.cuda.Event(True),torch.cuda.Event(True)) for _ in range(iters)]
    for a,b in evs: a.record(); fn(); b.record()
    torch.cuda.synchronize()
    return statistics.median(sorted(a.elapsed_time(b) for a,b in evs))

def run_fused(x, Wt, xn, out, BM,BN,BK,wp,st):
    M=x.shape[0]
    up_gate[(triton.cdiv(M,BM), H//BN)](x, Wt, xn, out, M, x.stride(0), x.stride(1),
        Wt.stride(0), Wt.stride(1), xn.stride(0), xn.stride(1), out.stride(0),
        K=K,H=H,HC=HC,BM=BM,BN=BN,BK=BK,num_warps=wp,num_stages=st)

def run_gm(xn, gate, y, BLOCK=2048, wp=4):
    M=xn.shape[0]
    gm2048[(M,)](xn,gate,y,xn.stride(0),gate.stride(0),y.stride(0),HC_DIM=H,HC=HC,BLOCK=BLOCK,num_warps=wp)

for M in (7392,2112,976):
    torch.manual_seed(M)
    lr=torch.randn(M,LR,device=DEV,dtype=torch.bfloat16)
    Wt=(torch.randn(N,LR,device=DEV,dtype=torch.bfloat16)*0.02).t().contiguous().t()  # [N,LR] row-major
    Wmat=Wt  # weight [N,LR]
    xn=torch.randn(M,DIM,device=DEV,dtype=torch.bfloat16)
    gate=torch.empty(M,DIM,device=DEV,dtype=torch.bfloat16)
    ref_out=torch.empty(M,H,device=DEV,dtype=torch.bfloat16)
    out=torch.empty(M,H,device=DEV,dtype=torch.bfloat16)
    # reference path: torch.mm + gm
    def sep():
        torch.mm(lr, Wmat.t(), out=gate)
        run_gm(xn, gate, ref_out)
    sep(); torch.cuda.synchronize()
    t_sep=bench(sep)
    t_mm=bench(lambda: torch.mm(lr, Wmat.t(), out=gate))
    t_gm=bench(lambda: run_gm(xn, gate, ref_out))
    row={"M":M,"sep":[round(t_sep,4),round(t_mm,4),round(t_gm,4)],"fused":{}}
    for BM,BN,BK,wp,st in [(64,64,64,4,2),(64,64,64,8,2),(128,64,64,8,2),(64,128,64,8,2),
                           (128,128,64,8,2),(64,64,64,4,3),(128,64,64,4,2),(32,128,64,4,2)]:
        try:
            run_fused(lr, Wmat, xn, out, BM,BN,BK,wp,st)
            torch.cuda.synchronize()
            d=(out.float()-ref_out.float()).abs().max().item()
            ok=bool((out==ref_out).all().item())
            t=bench(lambda: run_fused(lr, Wmat, xn, out, BM,BN,BK,wp,st))
            row["fused"][f"{BM}x{BN}x{BK}_w{wp}_s{st}"]=[round(t,4),round(d,6),ok]
        except Exception as e:
            row["fused"][f"{BM}x{BN}x{BK}_w{wp}_s{st}"]=str(e)[:80]
    print(json.dumps(row),flush=True)
    del lr,Wmat,xn,gate,ref_out,out; torch.cuda.empty_cache()
