import torch, triton, triton.language as tl
import vllm.models.qwen4_exp.amd.ops.qsa as qsa_mod
from triton.testing import do_bench

dev="cuda"
sel_all=torch.load("/tmp/qsa_l3.pt", map_location="cpu")
print("dump",tuple(sel_all.shape),int(sel_all.min()),int(sel_all.max()),flush=True)
sel_all=sel_all.to(dev).int()
# rows 2048..8191 are fully visible in the first 8192 chunk
sel=sel_all.contiguous()
T=sel.shape[0]; TOPK=sel.shape[1]
print("using T",T,"TOPK",TOPK,"min",int(sel.min()),flush=True)
NQ=16; NKV=2; D=256; G=8; PAGE=1056; TABLE_W=64; NBLK=TABLE_W; NTOK=NBLK*PAGE
k=torch.randn(NBLK,PAGE,NKV,D,dtype=torch.bfloat16,device=dev)
v=torch.randn(NBLK,PAGE,NKV,D,dtype=torch.bfloat16,device=dev)
bt=torch.arange(TABLE_W,dtype=torch.int32,device=dev).reshape(1,TABLE_W)
t2r=torch.zeros(T,dtype=torch.int32,device=dev)
q=torch.randn(T,NQ,D,dtype=torch.bfloat16,device=dev)
def launch_current():
    out=torch.empty_like(q); qsa_mod.qsa_sparse_paged_attention(q,k,v,sel,bt,t2r,out); return out

def build_union(R):
    ntiles=T//R
    tile=torch.arange(T,device=dev)//R
    valid=sel>=0
    keys=tile[:,None]*NTOK+torch.where(valid,sel,torch.full_like(sel,NTOK-1)).long()
    flat=keys.reshape(-1)
    ukeys=torch.unique(flat)
    tile_u=ukeys//NTOK; tok_u=(ukeys%NTOK).to(torch.int32)
    counts=torch.bincount(tile_u,minlength=ntiles)
    Umax=int(counts.max().item()); offs=torch.cumsum(counts,0)-counts
    local=torch.arange(ukeys.numel(),device=dev)-offs[tile_u]
    U=torch.full((ntiles,Umax),-1,dtype=torch.int32,device=dev); U[tile_u,local]=tok_u
    M=torch.zeros((ntiles,R,Umax),dtype=torch.int8,device=dev)
    pos=torch.searchsorted(ukeys,keys); lr=pos-offs[tile][:,None]
    rs=(torch.arange(T,device=dev)%R)[:,None].expand_as(lr)
    flat_idx=((tile[:,None]*R+rs)*Umax+lr).reshape(-1)
    Mflat=M.view(-1)
    Mflat[flat_idx[valid.reshape(-1)]]=1
    L=counts.to(torch.int32)
    return U,M,L,Umax

@triton.jit
def union_attn(q_ptr,k_ptr,v_ptr,u_ptr,l_ptr,m_ptr,bt_ptr,o_ptr,
               sq_row,sq_head,sk_blk,sk_tok,sk_head,sv_blk,sv_tok,sv_head,
               su_tile,sm_tile,sm_row,num_rows,num_blocks,
               UMAX:tl.constexpr,R:tl.constexpr,BN:tl.constexpr,G:tl.constexpr,MR:tl.constexpr,
               DIM:tl.constexpr,PAGE:tl.constexpr,TW:tl.constexpr):
    tile=tl.program_id(0); kvh=tl.program_id(1)
    m_off=tl.arange(0,MR); d_off=tl.arange(0,DIM)
    r_idx=m_off//G; h_idx=kvh*G+(m_off%G); rows=tile*R+r_idx
    qq=tl.load(q_ptr+rows[:,None]*sq_row+h_idx[:,None]*sq_head+d_off[None,:],
               mask=rows[:,None]<num_rows,other=0.0)
    ulen=tl.load(l_ptr+tile); mx=tl.cdiv(UMAX,BN)
    mval=tl.full((MR,),-1.0e20,dtype=tl.float32); mnorm=tl.zeros((MR,),dtype=tl.float32)
    acc=tl.zeros((MR,DIM),dtype=tl.float32); sc:tl.constexpr=(DIM**-0.5)*1.4426950408889634
    for tb in range(0,mx):
        cols=tb*BN+tl.arange(0,BN)
        tok=tl.load(u_ptr+tile*su_tile+cols,mask=cols<ulen,other=-1)
        valid=(cols<ulen)&(tok>=0)
        page=tok//PAGE; offv=tok%PAGE
        phys=tl.load(bt_ptr+tl.minimum(page,TW-1),mask=valid,other=-1)
        valid=valid&(phys>=0)&(phys<num_blocks)
        kk=tl.load(k_ptr+phys[None,:]*sk_blk+offv[None,:]*sk_tok+kvh*sk_head+d_off[:,None],
                   mask=valid[None,:],other=0.0)
        mm=tl.load(m_ptr+tile*sm_tile+r_idx[:,None]*sm_row+cols[None,:],mask=valid[None,:],other=0)
        s=tl.dot(qq,kk)*sc
        s=tl.where((mm!=0)&valid[None,:],s,-1.0e20)
        nx=tl.maximum(mval,tl.max(s,axis=1)); alpha=tl.math.exp2(mval-nx)
        p=tl.math.exp2(s-nx[:,None])
        vv=tl.load(v_ptr+phys[:,None]*sv_blk+offv[:,None]*sv_tok+kvh*sv_head+d_off[None,:],
                   mask=valid[:,None],other=0.0)
        acc=tl.dot(p.to(vv.dtype),vv,acc=acc*alpha[:,None])
        mnorm=mnorm*alpha+tl.sum(p,axis=1); mval=nx
    outv=acc/tl.maximum(mnorm[:,None],1e-20)
    tl.store(o_ptr+rows[:,None]*sq_row+h_idx[:,None]*sq_head+d_off[None,:],outv,mask=rows[:,None]<num_rows)

def make_launcher(U,Mm,L,Umax,R,BN,w,s):
    nt=U.shape[0]
    def run():
        out=torch.empty_like(q)
        union_attn[(nt,NKV)](q,k,v,U,L,Mm,bt,out,
            q.stride(0),q.stride(1),k.stride(0),k.stride(1),k.stride(2),
            v.stride(0),v.stride(1),v.stride(2),U.stride(0),Mm.stride(0),Mm.stride(1),
            T,NBLK,UMAX=Umax,R=R,BN=BN,G=G,MR=R*G,DIM=D,PAGE=PAGE,TW=TABLE_W,
            num_warps=w,num_stages=s)
        return out
    return run

t_cur=do_bench(launch_current,warmup=20,rep=100); ref=launch_current()
print(f"current per-row: {t_cur:.3f} ms  ({T} rows)",flush=True)
for R,BN,w,s in [(2,32,4,1),(4,32,4,1),(4,32,2,1),(4,16,4,1),(8,16,4,1),(8,32,4,1),(8,16,2,1)]:
    tb=do_bench(lambda: build_union(R),warmup=3,rep=10)
    U,Mm,L,Umax=build_union(R)
    try:
        run=make_launcher(U,Mm,L,Umax,R,BN,w,s); out=run(); torch.cuda.synchronize()
        err=(out.float()-ref.float()).abs().max().item(); ms=do_bench(run,warmup=20,rep=100)
        print(f"R={R} BN={BN:3d} w={w} s={s}: {ms:7.3f} ms speedup={t_cur/ms:.2f}x build={tb:.2f}ms Umax={Umax} avgU={float(L.float().mean()):.0f} err={err:.4f}",flush=True)
    except Exception as e:
        print(f"R={R} BN={BN} w={w} s={s}: FAIL {type(e).__name__}: {str(e)[:100]}",flush=True)
