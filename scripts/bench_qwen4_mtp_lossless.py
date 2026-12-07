#!/usr/bin/env python3
"""Fixed-prompt greedy output dump (non-stream): non-spec vs MTP token compare.

Usage: python bench_qwen4_mtp_lossless.py <tag> [out_tokens] [runs] [prompt_mode]
  prompt_mode: short|2k   (default short)
Prints one JSON line per run with token_ids, text, and per-token top1-top2 margins.
"""
import json, time, urllib.request, sys

TAG = sys.argv[1] if len(sys.argv) > 1 else "tag"
OUT = int(sys.argv[2]) if len(sys.argv) > 2 else 64
RUNS = int(sys.argv[3]) if len(sys.argv) > 3 else 1
MODE = sys.argv[4] if len(sys.argv) > 4 else "short"

SHORT = ("You are an expert systems engineer. Explain, step by step, how a PCIe "
         "SR-IOV virtual function handles a memory-mapped BAR access from a guest "
         "VM, including the role of the IOMMU and the PF driver.")
BASE = ("SR-IOV is a PCIe standard for hardware virtualization. It allows one "
        "physical device to present multiple virtual functions, each with its own "
        "configuration space and BARs. ")
PROMPT = ("fixed-2k " + BASE * 12) if MODE == "2k" else SHORT


def run(i):
    body = {"model": "Qwen4-35B-A3B", "prompt": PROMPT, "max_tokens": OUT,
            "temperature": 0, "ignore_eos": True, "logprobs": 5,
            "return_token_ids": True}
    req = urllib.request.Request("http://127.0.0.1:8000/v1/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=3600) as r:
        d = json.load(r)
    dt = time.time() - t0
    c = d["choices"][0]
    lp = c.get("logprobs") or {}
    tops = lp.get("top_logprobs") or []
    margins = []
    for pos in tops:
        vals = sorted(pos.values(), reverse=True)
        if len(vals) >= 2:
            margins.append(round(vals[0] - vals[1], 4))
    usage = d.get("usage") or {}
    rec = {"tag": TAG, "mode": MODE, "run": i,
           "prompt_tokens": usage.get("prompt_tokens", -1),
           "completion_tokens": usage.get("completion_tokens", -1),
           "wall": round(dt, 3),
           "token_ids": c.get("token_ids"),
           "text": c.get("text"),
           "margins": margins[:16],
           "min_margin_all": min(margins) if margins else None,
           "n_margin_lt_0.1": sum(1 for m in margins if m < 0.1)}
    print(json.dumps(rec, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    for i in range(RUNS):
        run(i)
