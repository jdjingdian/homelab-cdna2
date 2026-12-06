#!/usr/bin/env python3
"""Fixed-prompt greedy client for A/B quality checks.

Usage: quality_ab.py <target_tokens> <tag> [max_tokens]
Prints one JSON line: {"tag", "prompt_tokens", "text", "usage"}.
"""

import json
import sys
import urllib.request

from transformers import AutoTokenizer

MODEL = "/home/magicdian/qwen4-w8a8-exp"
BASE = (
    "SR-IOV is a PCIe standard for hardware virtualization. It allows one "
    "physical device to present multiple virtual functions, each with its own "
    "configuration space and BARs. "
)


def main() -> None:
    target = int(sys.argv[1])
    tag = sys.argv[2]
    max_tokens = int(sys.argv[3]) if len(sys.argv) > 3 else 32
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    base_tokens = len(tok.encode(BASE, add_special_tokens=False))
    reps = max(1, target // base_tokens)
    text = f"{tag}: " + BASE * reps
    n = len(tok.encode(text, add_special_tokens=False))
    body = {
        "model": "Qwen4-35B-A3B",
        "prompt": text,
        "max_tokens": max_tokens,
        "temperature": 0,
        "top_p": 1,
        "top_k": -1,
        "ignore_eos": True,
        "stream": False,
    }
    req = urllib.request.Request(
        "http://127.0.0.1:8000/v1/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=3600) as r:
        data = json.load(r)
    out = data["choices"][0]["text"]
    print(json.dumps({
        "tag": tag,
        "prompt_tokens": n,
        "text": out,
        "usage": data.get("usage"),
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
