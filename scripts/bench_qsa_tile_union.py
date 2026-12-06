import torch, triton, triton.language as tl
import vllm.models.qwen4_exp.amd.ops.qsa as qsa_mod
from triton.testing import do_bench

dev="cuda"; torch.manual_seed(0)
T=8192; NQ=16; NKV=2; D=256; G=8; NB_SEL=512; TOPK=NB_SEL*4; PAGE=1056; TABLE_W=64; NBLK=TABLE_W
NB_ALL=4096
k=torch.randn(NBLK,PAGE,NKV,D,dtype=torch.bfloat16,device=dev)
v=torch.randn(NBLK,PAGE,NKV,D,dtype=torch.bfloat16,device=dev)
bt=torch.arange(TABLE_W,dtype=torch.int32,device=dev).reshape(1,TABLE_W)
t2r=torch.zeros(T,dtype=torch.int32,device=dev)
q=torch.randn(T,NQ,D,dtype=torch.bfloat16,device=dev)

hot=torch.randperm(NB_ALL,device=dev)[:NB_SEL]
score=torch.rand(T,NB_ALL,device=dev); score[:,hot]+=2.0
nonhot=torch.argsort(score,dim=1)[:,:NB_SEL]          # unique, disjoint from hot
keep=(torch.rand(T,NB_SEL,device=dev)<0.90)
sel_blocks=torch.sort(torch.where(keep,hot[None,:],nonhot),dim=1)[0].to(torch.int32)
sel_tok=(sel_blocks[:,:,None]*4+torch.arange(4,device=dev)[None,None,:]).reshape(T,TOPK).to(torch.int32).contiguous()
print("sel",tuple(sel_tok.shape),"union-blocks~",int((sel_blocks[0:2].unique()).numel()),flush=True)

def launch_current():
    out=torch.empty_like(q); qsa_mod.qsa_sparse_paged_attention(q,k,v,sel_tok,bt,t2r,out); return out

def build_union(R):
    ntiles=T//R
    tile_of_row=torch.arange(T,device=dev)//R
    keys=tile_of_row[:,None]*NB_ALL+sel_blocks.long()
    flat=keys.reshape(-1)
    ukeys=torch.unique(flat)
    tile_of_u=ukeys//NB_ALL; block_of_u=(ukeys%NB_ALL).to(torch.int32)
    counts=torch.bincount(tile_of_u,minlength=ntiles)
    Umaxb=int(counts.max().item())
    offsets=torch.cumsum(counts,0)-counts
    local=torch.arange(ukeys.numel(),device=dev)-offsets[tile_of_u]
    Ub=torch.full((ntiles,Umaxb),-1,dtype=torch.int32,device=dev)
    Ub[tile_of_u,local]=block_of_u
    M=torch.zeros((ntiles,R,Umaxb),dtype=torch.int8,device=dev)
    pos=torch.searchsorted(ukeys,keys)
    lr=pos-offsets[tile_of_row][:,None]
    rs=(torch.arange(T,device=dev)%R)[:,None].expand_as(lr)
    M[tile_of_row[:,None].expand_as(lr),rs,lr]=1
    toks=(Ub[:,:,None]*4+torch.arange(4,device=dev)[None,None,:]).reshape(ntiles,Umaxb*4)
    Mm=M.repeat_interleave(4,dim=2).contiguous()
    L=(counts*4).to(torch.int32)
    return toks,Mm,L,Umaxb*4

@triton.jit
def union_attn(q_ptr,k_ptr,v_ptr,u_ptr,l_ptr,m_ptr,bt_ptr,o_ptr,
               sq_row,sq_head,sk_blk,sk_tok,sk_head,sv_blk,sv_tok,sv_head,
               su_tile,sm_tile,sm_row,sbt_req,num_rows,num_blocks,
               UMAX:tl.constexpr,R:tl.constexpr,BN:tl.constexpr,G:tl.constexpr,MR:tl.constexpr,
               DIM:tl.constexpr,PAGE:tl.constexpr,TW:tl.constexpr):
    tile=tl.program_id(0); kvh=tl.program_id(1)
    m_off=tl.arange(0,MR); d_off=tl.arange(0,DIM)
    r_idx=m_off//G; h_idx=kvh*G+(m_off%G); rows=tile*R+r_idx
    qq=tl.load(q_ptr+rows[:,None]*sq_row+h_idx[:,None]*sq_head+d_off[None,:],
               mask=rows[:,None]<num_rows,other=0.0)
    ulen=tl.load(l_ptr+tile); mx=tl.cdiv(UMAX,BN)
    mval=tl.full((MR,),-1.0e20,dtype=tl.float32); mnorm=tl.zeros((MR,),dtype=tl.float32)
    acc=tl.zeros((MR,DIM),dtype=tl.float32)
    sc:tl.constexpr=(DIM**-0.5)*1.4426950408889634
    for tb in range(0,mx):
        cols=tb*BN+tl.arange(0,BN)
        tok=tl.load(u_ptr+tile*su_tile+cols,mask=cols<ulen,other=-1)
        valid=(cols<ulen)&(tok>=0)
        page=tok//PAGE; off=tok%PAGE
        phys=tl.load(bt_ptr+tl.minimum(page,TW-1),mask=valid,other=-1)
        valid=valid&(phys>=0)&(phys<num_blocks)
        kk=tl.load(k_ptr+phys[None,:]*sk_blk+off[None,:]*sk_tok+kvh*sk_head+d_off[:,None],
                   mask=valid[None,:],other=0.0)
        mm=tl.load(m_ptr+tile*sm_tile+r_idx[:,None]*sm_row+cols[None,:],mask=valid[None,:],other=0)
        s=tl.dot(qq,kk)*sc
        s=tl.where((mm!=0)&valid[None,:],s,-1.0e20)
        nx=tl.maximum(mval,tl.max(s,axis=1)); alpha=tl.math.exp2(mval-nx)
        p=tl.math.exp2(s-nx[:,None])
        vv=tl.load(v_ptr+phys[:,None]*sv_blk+off[:,None]*sv_tok+kvh*sv_head+d_off[None,:],
                   mask=valid[:,None],other=0.0)
        acc=tl.dot(p.to(vv.dtype),vv,acc=acc*alpha[:,None])
        mnorm=mnorm*alpha+tl.sum(p,axis=1); mval=nx
    outv=acc/tl.maximum(mnorm[:,None],1e-20)
    tl.store(o_ptr+rows[:,None]*sq_row+h_idx[:,None]*sq_head+d_off[None,:],outv,mask=rows[:,None]<num_rows)

def make_launcher(U,Mm,L,Umax,R,BN,warps,stages):
    ntiles=U.shape[0]
    def run():
        out=torch.empty_like(q)
        union_attn[(ntiles,NKV)](q,k,v,U,L,Mm,bt,out,
            q.stride(0),q.stride(1),k.stride(0),k.stride(1),k.stride(2),
            v.stride(0),v.stride(1),v.stride(2),U.stride(0),Mm.stride(0),Mm.stride(1),bt.stride(0),
            T,NBLK,UMAX=Umax,R=R,BN=BN,G=G,MR=R*G,DIM=D,PAGE=PAGE,TW=TABLE_W,
            num_warps=warps,num_stages=stages)
        return out
    return run

t_cur=do_bench(launch_current,warmup=20,rep=100); ref=launch_current()
print(f"current per-row (TOPK={TOPK}): {t_cur:8.3f} ms",flush=True)
for R,BN,warps,stages in [(2,64,4,1),(2,32,4,1),(2,64,2,1),(2,128,4,1),(4,32,4,1),(4,64,4,1),(4,64,8,1),(8,32,4,1)]:
    if T%R: continue
    try:
        U,Mm,L,Umax=build_union(R)
        run=make_launcher(U,Mm,L,Umax,R,BN,warps,stages)
        out=run(); torch.cuda.synchronize()
        err=(out.float()-ref.float()).abs().max().item()
        ms=do_bench(run,warmup=20,rep=100)
        print(f"union R={R} BN={BN:3d} w={warps} s={stages}: {ms:8.3f} ms  speedup={t_cur/ms:.2f}x  maxerr={err:.4f}",flush=True)
    except Exception as e:
        print(f"union R={R} BN={BN} w={warps} s={stages}: FAIL {type(e).__name__}: {str(e)[:120]}",flush=True)
