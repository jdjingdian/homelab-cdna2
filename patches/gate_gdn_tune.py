import os

ROOT = "/home/magicdian/vllm033/lib/python3.12/site-packages/vllm"
B = ROOT + "/third_party/flash_linear_attention/ops"

# ---- chunk_o.py: gate on VLLM_GDN_TUNE
p = B + "/chunk_o.py"
s = open(p).read()
if 'VLLM_GDN_TUNE"' not in s:
    s = s.replace("import torch\n", "import os\n\nimport torch\n", 1)
    s = s.replace(
        """if torch.version.hip:
    # MI2xx has 64 KiB LDS; a BK/BV=128 tile still fits and is faster than 64.
    BKV_LIST = [64, 128]""",
        """if torch.version.hip and os.environ.get("VLLM_GDN_TUNE", "1") == "1":
    # MI2xx has 64 KiB LDS; a BK/BV=128 tile still fits and is faster than 64.
    BKV_LIST = [64, 128]""", 1)
    open(p, "w").write(s)
    print("chunk_o gated")

# ---- wy_fast.py: gate on VLLM_GDN_TUNE
p = B + "/wy_fast.py"
s = open(p).read()
if 'VLLM_GDN_TUNE"' not in s:
    s = s.replace("import torch\n", "import os\n\nimport torch\n", 1)
    s = s.replace("""    BK = 128
    BV = 128""",
                  """    if os.environ.get("VLLM_GDN_TUNE", "1") == "1":
        BK, BV = 128, 128
    else:
        BK, BV = 64, 64""", 1)
    open(p, "w").write(s)
    print("wy_fast gated")

# ---- causal_conv1d defaults: gate on VLLM_GDN_TUNE
p = ROOT + "/model_executor/layers/mamba/ops/causal_conv1d.py"
s = open(p).read()
s = s.replace(
    'BLOCK_M = int(os.environ.get("VLLM_CONV1D_BLOCK_M", "32"))',
    'BLOCK_M = int(os.environ.get("VLLM_CONV1D_BLOCK_M", '
    '"32" if os.environ.get("VLLM_GDN_TUNE", "1") == "1" else "8"))', 1)
s = s.replace(
    'BLOCK_N=int(os.environ.get("VLLM_CONV1D_BLOCK_N", "512")),',
    'BLOCK_N=int(os.environ.get("VLLM_CONV1D_BLOCK_N", '
    '"512" if os.environ.get("VLLM_GDN_TUNE", "1") == "1" else "256")),', 1)
s = s.replace(
    'num_warps=int(os.environ.get("VLLM_CONV1D_NUM_WARPS", "2")),',
    'num_warps=int(os.environ.get("VLLM_CONV1D_NUM_WARPS", '
    '"2" if os.environ.get("VLLM_GDN_TUNE", "1") == "1" else "4")),', 1)
open(p, "w").write(s)
print("conv1d gated")
