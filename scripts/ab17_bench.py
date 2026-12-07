#!/usr/bin/env python3
"""Experiment #17 driver: HBM-gated 32K/256K prefill benchmark.

usage: ab17.py <label> <32k|256k> <runs> [out_tokens]
"""
import json
import re
import subprocess
import sys
import time

BENCH = "/home/magicdian/bench_qwen4_ctx.py"
PY = "/home/magicdian/vllm033/bin/python"
ENV = {
    "LD_LIBRARY_PATH": "/opt/rocm/lib:/opt/rocm/lib64",
    "ROCM_PATH": "/opt/rocm",
    "HIP_PATH": "/opt/rocm",
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
}


def temps():
    out = subprocess.run(["rocm-smi", "--showtemp"], capture_output=True, text=True).stdout
    vals = [float(x) for x in re.findall(r"\(C\):\s*([0-9.]+)", out)]
    edge = None
    hbm = []
    mem = None
    for line in out.splitlines():
        m = re.search(r"\(C\):\s*([0-9.]+)", line)
        if not m:
            continue
        v = float(m.group(1))
        if "Sensor edge" in line:
            edge = v
        elif "Sensor memory" in line:
            mem = v
        elif "HBM" in line:
            hbm.append(v)
    return edge, mem, hbm


def wait_cool(limit=85.0, timeout=1800):
    t0 = time.time()
    while True:
        e, m, h = temps()
        mx = max([x for x in ([m] + h) if x is not None])
        if mx <= limit:
            print(f"  gate ok: hbm_max={mx} (edge={e}) after {time.time()-t0:.0f}s", flush=True)
            return
        print(f"  waiting: hbm_max={mx} edge={e}", flush=True)
        if time.time() - t0 > timeout:
            raise SystemExit("cooldown timeout")
        time.sleep(20)


def run_one(target, nonce, out_tokens):
    cmd = [PY, BENCH, str(target), nonce, str(out_tokens)]
    import os
    env = dict(os.environ)
    env.update(ENV)
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    txt = r.stdout + r.stderr
    res = {}
    for line in txt.splitlines():
        for key in ("ttft_s", "prefill_tok_s", "decode_tok_s", "prompt_tokens_local"):
            if line.startswith(key + " "):
                parts = line.split()
                try:
                    res[key] = float(parts[1])
                except (IndexError, ValueError):
                    pass
    if "prefill_tok_s" not in res:
        print(txt[-2000:])
        raise SystemExit("bench failed")
    return res


def main():
    label, mode, runs = sys.argv[1], sys.argv[2], int(sys.argv[3])
    out_tokens = int(sys.argv[4]) if len(sys.argv) > 4 else (32 if mode == "32k" else 16)
    target = 32768 if mode == "32k" else 260000
    results = []
    if mode == "32k":
        warm = run_one(target, f"{label}-warmup-{int(time.time())}", out_tokens)
        print(f"{label} 32k warmup: ttft={warm['ttft_s']:.2f}s prefill={warm['prefill_tok_s']:.1f}", flush=True)
    for i in range(runs):
        if mode == "256k":
            wait_cool()
        else:
            # 32K hot: only require the 256K gate on the first run
            if i == 0:
                e, m, h = temps()
                print(f"  start temps edge={e} mem={m} hbm={h}", flush=True)
        nonce = f"{label}-{mode}-{i}-{int(time.time())}"
        r = run_one(target, nonce, out_tokens)
        e, m, h = temps()
        r["hbm_max"] = max([x for x in ([m] + h) if x is not None])
        r["edge"] = e
        print(f"{label} {mode} run{i+1}: ttft={r['ttft_s']:.2f}s "
              f"prefill={r['prefill_tok_s']:.1f} decode={r.get('decode_tok_s',0):.1f} "
              f"hbm_start_after={r['hbm_max']}", flush=True)
        results.append(r)
        time.sleep(3)
    if len(results) > 1:
        vals = sorted(x["prefill_tok_s"] for x in results)
        med = vals[len(vals) // 2] if len(vals) % 2 else (vals[len(vals)//2 - 1] + vals[len(vals)//2]) / 2
        print(f"SUMMARY {label} {mode}: n={len(results)} median_prefill={med:.1f} "
              f"runs={[round(x['prefill_tok_s'],1) for x in results]} "
              f"ttft={[round(x['ttft_s'],2) for x in results]}", flush=True)
    json.dump(results, open(f"/tmp/ab17-{label}-{mode}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
