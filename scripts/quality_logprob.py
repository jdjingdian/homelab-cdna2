#!/usr/bin/env python3
"""Print the first-token top-2 logprobs for a fixed prompt."""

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
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    reps = max(1, target // len(tok.encode(BASE, add_special_tokens=False)))
    text = f"{tag}: " + BASE * reps
    body = {
        "model": "Qwen4-35B-A3B",
        "prompt": text,
        "max_tokens": 1,
        "temperature": 0,
        "top_p": 1,
        "top_k": -1,
        "ignore_eos": True,
        "stream": False,
        "logprobs": 2,
    }
    req = urllib.request.Request(
        "http://127.0.0.1:8000/v1/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=3600) as r:
        data = json.load(r)
    choice = data["choices"][0]
    lp = choice.get("logprobs") or {}
    tops = lp.get("top_logprobs") or []
    print(json.dumps({
        "tag": tag,
        "text": choice["text"],
        "top": tops[0] if tops else None,
        "usage": data.get("usage"),
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
