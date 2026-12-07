#!/usr/bin/env python3
"""Decode A/B harness: fixed prompt tokens, greedy, N runs, median.

Usage: python bench_qwen4_decode.py [prompt_tokens] [out_tokens] [runs]
Prints decode_after_first=(completion-1)/(total-ttft) and decode_all.
"""
import json, time, urllib.request, sys, statistics
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("/home/magicdian/qwen4-w8a8-exp", trust_remote_code=True)
base = ("SR-IOV is a PCIe standard for hardware virtualization. It allows one physical "
        "device to present multiple virtual functions, each with its own configuration "
        "space and BARs. ") * 20
bt = len(tok.encode(base, add_special_tokens=False))
target = int(sys.argv[1]) if len(sys.argv) > 1 else 2048
out_tokens = int(sys.argv[2]) if len(sys.argv) > 2 else 128
runs = int(sys.argv[3]) if len(sys.argv) > 3 else 3
reps = max(1, target // bt)
res = []
for i in range(runs):
    nonce = "d%d-%d-%s" % (target, out_tokens, time.time())
    text = nonce + " " + base * reps
    n = len(tok.encode(text, add_special_tokens=False))
    body = {"model": "Qwen4-35B-A3B", "prompt": text, "max_tokens": out_tokens,
            "temperature": 0, "ignore_eos": True, "stream": True,
            "stream_options": {"include_usage": True}}
    req = urllib.request.Request("http://127.0.0.1:8000/v1/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time(); first = None; usage = None; chunks = 0
    with urllib.request.urlopen(req, timeout=3600) as r:
        for line in r:
            if line.startswith(b"data: "):
                s = line[6:].strip()
                if s == b"[DONE]":
                    break
                d = json.loads(s)
                if first is None:
                    first = time.time()
                chunks += 1
                if d.get("usage"):
                    usage = d["usage"]
    t1 = time.time()
    ttft = first - t0
    pt = usage.get("prompt_tokens", n) if usage else n
    ct = usage.get("completion_tokens", out_tokens) if usage else out_tokens
    dec1 = (ct - 1) / (t1 - first)
    dec0 = ct / (t1 - first)
    res.append((dec1, dec0, ttft, pt / ttft))
    print("run%d prompt=%d out=%d ttft=%.3f prefill=%.0f decode_after_first=%.2f decode_all=%.2f"
          % (i, pt, ct, ttft, pt / ttft, dec1, dec0), flush=True)
print("MEDIAN decode_after_first=%.2f decode_all=%.2f"
      % (statistics.median([r[0] for r in res]), statistics.median([r[1] for r in res])))
