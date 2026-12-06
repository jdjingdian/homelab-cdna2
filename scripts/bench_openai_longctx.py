#!/usr/bin/env python3
"""Measure TTFT, prefill and decode for a long prompt on an OpenAI-compatible endpoint.

Run this with the vLLM venv Python and the same LD_LIBRARY_PATH as the server if
transformers imports torch (the Qwen4 tokenizer path does).

Example:
  ~/vllm033/bin/python scripts/bench_openai_longctx.py \
    --tokenizer ~/qwen4-w8a8-exp --prompt-tokens 260000 --max-tokens 16 \
    --nonce "$(date +%s)"
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request

BASE_TEXT = (
    "SR-IOV is a PCIe standard for hardware virtualization. "
    "It allows one physical device to present multiple virtual functions, "
    "each with its own configuration space and BARs. "
) * 20


def build_prompt(tokenizer, target_tokens: int, nonce: str) -> tuple[str, int]:
    base_tokens = len(tokenizer.encode(BASE_TEXT, add_special_tokens=False))
    if base_tokens <= 0:
        raise RuntimeError("tokenizer returned an empty encoding for the base text")
    repeats = max(1, target_tokens // base_tokens)
    text = (f"{nonce} " if nonce else "") + BASE_TEXT * repeats
    count = len(tokenizer.encode(text, add_special_tokens=False))

    # Trim once if the repeated text overshoots the caller's budget.
    for _ in range(5):
        if count <= int(target_tokens * 1.01):
            break
        text = text[: int(len(text) * target_tokens / count)]
        count = len(tokenizer.encode(text, add_special_tokens=False))
    return text, count


def request_stream(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    timeout: float,
) -> dict:
    body = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        base_url.rstrip("/") + "/v1/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )

    started = time.monotonic()
    first = None
    usage = None
    chunks = 0
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            for raw in response:
                if not raw.startswith(b"data: "):
                    continue
                payload = raw[6:].strip()
                if payload == b"[DONE]":
                    break
                data = json.loads(payload)
                if first is None:
                    first = time.monotonic()
                chunks += 1
                if data.get("usage"):
                    usage = data["usage"]
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise SystemExit(f"HTTP {exc.code}: {detail[:1000]}") from exc

    finished = time.monotonic()
    ttft = (first - started) if first is not None else None
    total = finished - started
    return {
        "ttft_s": round(ttft, 3) if ttft is not None else None,
        "total_s": round(total, 3),
        "chunks": chunks,
        "usage": usage,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="Qwen4-35B-A3B")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--prompt-tokens", type=int, default=260000)
    ap.add_argument("--max-tokens", type=int, default=16)
    ap.add_argument("--nonce", default="", help="change the prompt prefix to avoid prefix cache")
    ap.add_argument("--timeout", type=float, default=3600)
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    prompt, local_tokens = build_prompt(tokenizer, args.prompt_tokens, args.nonce)
    print(
        json.dumps(
            {
                "event": "prompt",
                "prompt_tokens_local": local_tokens,
                "chars": len(prompt),
                "nonce": args.nonce,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    result = request_stream(
        args.base_url, args.model, prompt, args.max_tokens, args.timeout
    )
    usage = result["usage"] or {}
    prompt_tokens = int(usage.get("prompt_tokens", local_tokens))
    completion_tokens = int(usage.get("completion_tokens", 0))
    ttft = result["ttft_s"]
    total = result["total_s"]

    prefill_tok_s = None
    decode_tok_s = None
    decode_after_first = None
    if ttft and ttft > 0:
        prefill_tok_s = round(prompt_tokens / ttft, 1)
    if ttft is not None and total > ttft and completion_tokens > 0:
        decode_tok_s = round(completion_tokens / (total - ttft), 2)
        decode_after_first = round(max(completion_tokens - 1, 0) / (total - ttft), 2)

    print(
        json.dumps(
            {
                "event": "result",
                "model": args.model,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "ttft_s": ttft,
                "total_s": total,
                "prefill_tok_s": prefill_tok_s,
                "decode_tok_s": decode_tok_s,
                "decode_after_first_tok_s": decode_after_first,
                "nonce": args.nonce,
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
