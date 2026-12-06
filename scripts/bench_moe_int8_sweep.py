import torch
from triton.testing import do_bench
import vllm.model_executor.layers.fused_moe.fused_moe as fm
from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts_impl

torch.manual_seed(0); dev="cuda"
E,N,K = 256, 512, 2048; TOPK=8
w1 = torch.randint(-127,127,(E,2*N,K),dtype=torch.int8,device=dev)
w2 = torch.randint(-127,127,(E,K,N),dtype=torch.int8,device=dev)
w1s = (torch.rand(E,2*N,device=dev)+0.5)*0.01
w2s = (torch.rand(E,N,device=dev)+0.5)*0.01

def bench(M, cfgs):
    hidden = torch.randn(M,K,dtype=torch.bfloat16,device=dev)
    tw = torch.rand(M,TOPK,device=dev); tw = tw/tw.sum(-1,keepdim=True)
    ti = torch.randint(0,E,(M,TOPK),dtype=torch.int32,device=dev)
    def run(cfg):
        fm.try_get_optimal_moe_config = lambda *a, **k: cfg
        return fused_experts_impl(hidden,w1,w2,tw,ti,activation="silu",
            use_int8_w8a8=True, per_channel_quant=True,
            w1_scale=w1s, w2_scale=w2s, global_num_experts=E)
    res=[]
    for cfg in cfgs:
        name=cfg.pop("_name")
        try:
            run(cfg); torch.cuda.synchronize()
            ms=do_bench(lambda: run(cfg), warmup=10, rep=50)
            res.append((ms,name)); print(f"M={M:5d} {name:18s} {ms:8.3f} ms", flush=True)
        except Exception as e:
            print(f"M={M:5d} {name:18s} FAIL {type(e).__name__}: {str(e)[:100]}", flush=True)
    print(f"--- M={M} sorted ---", flush=True)
    for ms,n in sorted(res): print(f"{ms:8.4f} ms  {n}", flush=True)
    return res

def C(name,**kw):
    d=dict(GROUP_SIZE_M=8,num_warps=4,num_stages=2,waves_per_eu=0,matrix_instr_nonkdim=16,kpack=2); d.update(kw); d["_name"]=name; return d

c8=[
 C("M64N64K128",BLOCK_SIZE_M=64,BLOCK_SIZE_N=64,BLOCK_SIZE_K=128),
 C("M64N64K128_w2",BLOCK_SIZE_M=64,BLOCK_SIZE_N=64,BLOCK_SIZE_K=128,num_warps=2),
 C("M64N64K128_s1",BLOCK_SIZE_M=64,BLOCK_SIZE_N=64,BLOCK_SIZE_K=128,num_stages=1),
 C("M64N64K128_w8",BLOCK_SIZE_M=64,BLOCK_SIZE_N=64,BLOCK_SIZE_K=128,num_warps=8),
 C("M64N64K64",BLOCK_SIZE_M=64,BLOCK_SIZE_N=64,BLOCK_SIZE_K=64),
 C("M64N64K256",BLOCK_SIZE_M=64,BLOCK_SIZE_N=64,BLOCK_SIZE_K=256),
 C("M64N128K128",BLOCK_SIZE_M=64,BLOCK_SIZE_N=128,BLOCK_SIZE_K=128),
 C("M64N128K64",BLOCK_SIZE_M=64,BLOCK_SIZE_N=128,BLOCK_SIZE_K=64),
 C("M32N64K128",BLOCK_SIZE_M=32,BLOCK_SIZE_N=64,BLOCK_SIZE_K=128),
 C("M16N64K128",BLOCK_SIZE_M=16,BLOCK_SIZE_N=64,BLOCK_SIZE_K=128),
 C("M64N64K128_G1",BLOCK_SIZE_M=64,BLOCK_SIZE_N=64,BLOCK_SIZE_K=128,GROUP_SIZE_M=1),
 C("M64N64K128_G16",BLOCK_SIZE_M=64,BLOCK_SIZE_N=64,BLOCK_SIZE_K=128,GROUP_SIZE_M=16),
 C("M64N64K128_k1",BLOCK_SIZE_M=64,BLOCK_SIZE_N=64,BLOCK_SIZE_K=128,kpack=1),
]
def C1(name,**kw):
    d=dict(GROUP_SIZE_M=1,num_warps=4,num_stages=2,waves_per_eu=0,matrix_instr_nonkdim=16,kpack=1); d.update(kw); d["_name"]=name; return d
c1=[
 C1("cur_M16N16K256",BLOCK_SIZE_M=16,BLOCK_SIZE_N=16,BLOCK_SIZE_K=256),
 C1("M16N32K128",BLOCK_SIZE_M=16,BLOCK_SIZE_N=32,BLOCK_SIZE_K=128,num_warps=2),
 C1("M16N32K256",BLOCK_SIZE_M=16,BLOCK_SIZE_N=32,BLOCK_SIZE_K=256,num_warps=2),
 C1("M16N64K128_w4",BLOCK_SIZE_M=16,BLOCK_SIZE_N=64,BLOCK_SIZE_K=128),
 C1("M16N64K128_w2",BLOCK_SIZE_M=16,BLOCK_SIZE_N=64,BLOCK_SIZE_K=128,num_warps=2),
 C1("M16N64K256",BLOCK_SIZE_M=16,BLOCK_SIZE_N=64,BLOCK_SIZE_K=256,num_warps=2),
 C1("M16N128K128",BLOCK_SIZE_M=16,BLOCK_SIZE_N=128,BLOCK_SIZE_K=128),
 C1("M16N16K128_w2",BLOCK_SIZE_M=16,BLOCK_SIZE_N=16,BLOCK_SIZE_K=128,num_warps=2),
 C1("M32N32K128",BLOCK_SIZE_M=32,BLOCK_SIZE_N=32,BLOCK_SIZE_K=128),
 C1("M32N64K128",BLOCK_SIZE_M=32,BLOCK_SIZE_N=64,BLOCK_SIZE_K=128),
 C1("M16N32K128_s1",BLOCK_SIZE_M=16,BLOCK_SIZE_N=32,BLOCK_SIZE_K=128,num_warps=2,num_stages=1),
]
bench(8192,c8); bench(1,c1)
