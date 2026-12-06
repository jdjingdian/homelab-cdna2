import torch, triton, triton.language as tl
import vllm.models.qwen4_exp.amd.ops.qsa as qsa_mod
from triton.testing import do_bench

dev="cuda"
sel_all=torch.load("/tmp/qsa_l3.pt",map_location="cpu").to(dev).int()
sel=sel_all.contiguous()
T=sel.shape[0]; TOPK=sel.shape[1]
blocks=(sel[:,:2048].reshape(T,512,4)[:,:,0]//4).to(torch.int32).contiguous()
print("T",T,"TOPK",TOPK,"blocks",tuple(blocks.shape),flush=True)
NQ=16; NKV=2; D=256; G=8; PAGE=1056; TABLE_W=64; NBLK=TABLE_W; NB=512
k=torch.randn(NBLK,PAGE,NKV,D,dtype=torch.bfloat16,device=dev)
v=torch.randn(NBLK,PAGE,NKV,D,dtype=torch.bfloat16,device=dev)
bt=torch.arange(TABLE_W,dtype=torch.int32,device=dev).reshape(1,TABLE_W)
t2r=torch.zeros(T,dtype=torch.int32,device=dev)
q=torch.randn(T,NQ,D,dtype=torch.bfloat16,device=dev)
def launch_current():
    out=torch.empty_like(q); qsa_mod.qsa_sparse_paged_attention(q,k,v,sel,bt,t2r,out); return out

def build_union(R):
    nt=T//R; Ucap=R*NB; U4=Ucap*4
    Bf=blocks.view(nt,R*NB)
    vals,idx=torch.sort(Bf,dim=1)
    prev=torch.cat([torch.full((nt,1),-1,dtype=torch.int32,device=dev),vals[:,:-1]],dim=1)
    valid=vals!=prev
    pos=torch.cumsum(valid.to(torch.int32),dim=1)-1
    counts=valid.sum(dim=1).to(torch.int32)
    rows=torch.arange(nt,device=dev)[:,None].expand(nt,R*NB)
    U=torch.full((nt,Ucap),-1,dtype=torch.int32,device=dev)
    dest=(rows*Ucap+pos)[valid]
    U.view(-1)[dest]=vals[valid]
    src_row=(torch.arange(R*NB,device=dev)//NB)[None,:].expand(nt,R*NB).gather(1,idx)
    M=torch.zeros((nt,R,Ucap),dtype=torch.int8,device=dev)
    mflat=(rows*R+src_row)*Ucap+pos
    M.view(-1)[mflat.reshape(-1)]=1
    U4t=(U[:,:,None]*4+torch.arange(4,device=dev)[None,None,:]).reshape(nt,U4)
    Mt=M.repeat_interleave(4,dim=2).contiguous()
    return U4t,Mt,counts*4,U4

@triton.jit
def union_attn(q_ptr,k_ptr,v_ptr,u_ptr,l_ptr,m_ptr,bt_ptr,o_ptr,
               sq_row,sq_head,sk_blk,sk_tok,sk_head,sv_blk,sv_tok,sv_head,
               su_tile,sm_tile,sm_row,num_rows,num_blocks,
               R:tl.constexpr,BN:tl.constexpr,G:tl.constexpr,MR:tl.constexpr,
               DIM:tl.constexpr,PAGE:tl.constexpr,TW:tl.constexpr):
    tile=tl.program_id(0); kvh=tl.program_id(1)
    m_off=tl.arange(0,MR); d_off=tl.arange(0,DIM)
    r_idx=m_off//G; h_idx=kvh*G+(m_off%G); rows=tile*R+r_idx
    qq=tl.load(q_ptr+rows[:,None]*sq_row+h_idx[:,None]*sq_head+d_off[None,:],
               mask=rows[:,None]<num_rows,other=0.0)
    ulen=tl.load(l_ptr+tile); mx=tl.cdiv(ulen,BN)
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

def make_launcher(U,Mm,L,R,BN,w,s):
    nt=U.shape[0]
    def run():
        out=torch.empty_like(q)
        union_attn[(nt,NKV)](q,k,v,U,L,Mm,bt,out,
            q.stride(0),q.stride(1),k.stride(0),k.stride(1),k.stride(2),
            v.stride(0),v.stride(1),v.stride(2),U.stride(0),Mm.stride(0),Mm.stride(1),
            T,NBLK,R=R,BN=BN,G=G,MR=R*G,DIM=D,PAGE=PAGE,TW=TABLE_W,
            num_warps=w,num_stages=s)
        return out
    return run

t_cur=do_bench(launch_current,warmup=20,rep=100); ref=launch_current()
print(f"current per-row: {t_cur:.3f} ms",flush=True)
for R,BN,w,s in [(2,32,4,1),(2,32,2,1),(4,32,2,1),(4,32,4,1),(4,16,4,1),(8,16,4,1),(8,32,4,1)]:
    tb=do_bench(lambda: build_union(R),warmup=3,rep=10)
    U,Mm,L,_=build_union(R)
    try:
        run=make_launcher(U,Mm,L,R,BN,w,s); out=run(); torch.cuda.synchronize()
        err=(out.float()-ref.float()).abs().max().item(); ms=do_bench(run,warmup=20,rep=100)
        print(f"R={R} BN={BN:3d} w={w} s={s}: kernel={ms:6.3f}ms build={tb:5.3f}ms net={t_cur/(ms+tb):.2f}x kernel_only={t_cur/ms:.2f}x avgU={float(L.float().mean()):.0f} err={err:.4f}",flush=True)
    except Exception as e:
        print(f"R={R} BN={BN} w={w} s={s}: FAIL {type(e).__name__}: {str(e)[:100]}",flush=True)
