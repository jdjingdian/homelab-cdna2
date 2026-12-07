"""hc combine_norm: correct per-stream norm, stream-grouped tiles, tuned warps."""
import json, statistics
import torch, triton, triton.language as tl
torch.manual_seed(0)
DEV="cuda"; HC,H=4,2048; DIM=HC*H; EPS=1e-6

@triton.jit
def orig_cm(bp,rp,ip,wp,op,yp,sb,sr,si,so,sy,HC_DIM: tl.constexpr,HC: tl.constexpr,
            EPS: tl.constexpr,BLOCK: tl.constexpr):
    HP: tl.constexpr=triton.next_power_of_2(HC)
    NT: tl.constexpr=triton.cdiv(HC_DIM,BLOCK); NTP: tl.constexpr=triton.next_power_of_2(NT)
    row=tl.program_id(0); st=tl.program_id(1)
    oh=tl.arange(0,HP); mh=oh<HC
    tids=tl.arange(0,NTP)
    oi=tids[:,None]*BLOCK+tl.arange(0,BLOCK)[None,:]
    mi=oi<HC_DIM
    offs=st*HC_DIM+oi
    res=tl.load(rp+row*sr+offs,mi,other=0.0)
    inj=tl.load(ip+row*si+oh,mh,other=0.0)
    blk=tl.load(bp+row*sb+oi,mi,other=0.0)
    inj=2.0*tl.sigmoid(inj.to(tl.float32)/HC)
    inj=tl.sum(tl.where(oh==st,inj,0.0))
    out=(res.to(tl.float32)+blk.to(tl.float32)*inj).to(op.dtype.element_ty)
    tl.store(op+row*so+offs,out,mask=mi)
    o=out.to(tl.float32)
    ss=tl.sum(tl.sum(o*o,axis=1),axis=0)
    rrms=tl.rsqrt(ss/HC_DIM+EPS)
    w=tl.load(wp+offs,mi,other=0.0)
    yv=o*rrms; yv+=yv*w.to(tl.float32)
    tl.store(yp+row*sy+offs,yv,mi)

@triton.jit
def new_cm(bp,rp,ip,wp,op,yp,sb,sr,si,so,sy,HC_DIM: tl.constexpr,HC: tl.constexpr,
           EPS: tl.constexpr,SPG: tl.constexpr,SUBT: tl.constexpr):
    """One program handles SPG streams x HC_DIM cols, reduced as [SPG, SUBT, HC_DIM//SUBT]
    to keep the original two-stage sum tree per stream."""
    HP: tl.constexpr=triton.next_power_of_2(SPG)
    row=tl.program_id(0); grp=tl.program_id(1)
    sub=tl.arange(0,SUBT)
    cols=tl.arange(0,HC_DIM//SUBT)
    sg=tl.arange(0,HP); msg=sg<SPG
    st=sg+grp*SPG
    offs=(st[:,None,None]*HC_DIM + sub[None,:,None]*(HC_DIM//SUBT) + cols[None,None,:])
    m=(msg[:,None,None])
    res=tl.load(rp+row*sr+offs,m,other=0.0)
    inj=tl.load(ip+row*si+st,msg,other=0.0)
    offs_b=sub[None,:,None]*(HC_DIM//SUBT)+cols[None,None,:]
    blk=tl.load(bp+row*sb+offs_b)
    injv=(2.0*tl.sigmoid(inj.to(tl.float32)/HC))[:,None,None]
    out=(res.to(tl.float32)+blk.to(tl.float32)*injv).to(op.dtype.element_ty)
    tl.store(op+row*so+offs,out,mask=m)
    o=out.to(tl.float32)
    ss=tl.sum(tl.sum(o*o,axis=2),axis=1)          # [HP] per stream
    rrms=tl.rsqrt(ss/HC_DIM+EPS)
    w=tl.load(wp+offs,m,other=0.0)
    yv=o*rrms[:,None,None]; yv+=yv*w.to(tl.float32)
    tl.store(yp+row*sy+offs,yv,m)

def bench(fn,iters=40,warmup=10):
    for _ in range(warmup): fn()
    torch.cuda.synchronize()
    evs=[(torch.cuda.Event(True),torch.cuda.Event(True)) for _ in range(iters)]
    for a,b in evs: a.record(); fn(); b.record()
    torch.cuda.synchronize()
    return statistics.median(sorted(a.elapsed_time(b) for a,b in evs))

def run_orig(res,blk,inj,w,out,y):
    M=res.shape[0]
    orig_cm[(M,HC)](blk,res,inj,w,out,y,blk.stride(0),res.stride(0),inj.stride(0),out.stride(0),y.stride(0),
                    HC_DIM=H,HC=HC,EPS=EPS,BLOCK=512,num_warps=4)

def run_new(res,blk,inj,w,out,y,SPG,SUBT,wp):
    M=res.shape[0]
    new_cm[(M,HC//SPG)](blk,res,inj,w,out,y,blk.stride(0),res.stride(0),inj.stride(0),out.stride(0),y.stride(0),
                        HC_DIM=H,HC=HC,EPS=EPS,SPG=SPG,SUBT=SUBT,num_warps=wp)

def ulpmax(a,b):
    d=(a.float()-b.float()).abs()
    big=torch.maximum(a.float().abs(),b.float().abs()).clamp_min(2**-40)
    ex=torch.frexp(big)[1]
    ulp=torch.pow(2.0, (ex-1).float())*2**-7
    return (d/ulp).max().item(), d.max().item(), (a!=b).float().mean().item()

for M in (7392,2112,976):
    torch.manual_seed(M)
    res=torch.randn(M,DIM,device=DEV,dtype=torch.bfloat16)*0.1
    blk=torch.randn(M,H,device=DEV,dtype=torch.bfloat16)
    inj=torch.randn(M,HC,device=DEV,dtype=torch.bfloat16)
    w=torch.randn(DIM,device=DEV,dtype=torch.bfloat16)*0.1
    o0=torch.empty_like(res);y0=torch.empty_like(res)
    o=torch.empty_like(res);y=torch.empty_like(res)
    run_orig(res,blk,inj,w,o0,y0)
    row={"M":M,"orig":round(bench(lambda:run_orig(res,blk,inj,w,o0,y0)),4),"v":{}}
    for SPG,SUBT,wp in [(4,4,4),(4,4,8),(4,4,16),(2,4,4),(2,4,8),(4,1,4),(4,1,8),(1,1,4)]:
        run_new(res,blk,inj,w,o,y,SPG,SUBT,wp)
        e=ulpmax(o,o0); e2=ulpmax(y,y0)
        t=bench(lambda:run_new(res,blk,inj,w,o,y,SPG,SUBT,wp))
        row["v"][f"spg{SPG}_sub{SUBT}_w{wp}"]=[round(t,4),round(max(e[0],e2[0]),2),round(max(e[1],e2[1]),6),round(max(e[2],e2[2]),4)]
    print(json.dumps(row),flush=True)
    del res,blk,inj,w,o,y,o0,y0; torch.cuda.empty_cache()
