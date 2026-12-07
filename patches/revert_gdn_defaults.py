import os

ROOT = "/home/magicdian/vllm033/lib/python3.12/site-packages/vllm"
B = ROOT + "/third_party/flash_linear_attention/ops"

for rel in ["third_party/flash_linear_attention/ops/chunk_o.py",
            "third_party/flash_linear_attention/ops/wy_fast.py",
            "model_executor/layers/mamba/ops/causal_conv1d.py"]:
    p = ROOT + "/" + rel
    s = open(p).read()
    n = s.count('os.environ.get("VLLM_GDN_TUNE", "1")')
    s = s.replace('os.environ.get("VLLM_GDN_TUNE", "1")',
                  'os.environ.get("VLLM_GDN_TUNE", "0")')
    open(p, "w").write(s)
    print(rel, "defaults flipped:", n)

# startup script: production stays on the old (= off) configuration
p = "/home/magicdian/start-qwen4-160w.sh"
s = open(p).read()
s = s.replace("GDN_TUNE=${GDN_TUNE:-1}", "GDN_TUNE=${GDN_TUNE:-0}")
s = s.replace("GDN_AITER_PREP=${GDN_AITER_PREP:-1}", "GDN_AITER_PREP=${GDN_AITER_PREP:-0}")
s = s.replace("GDN_AITER_AUTOTUNE=${GDN_AITER_AUTOTUNE:-1}",
              "GDN_AITER_AUTOTUNE=${GDN_AITER_AUTOTUNE:-0}")
open(p, "w").write(s)
print("startup defaults flipped to 0")
