#!/usr/bin/env python3
"""Honest multi-domain benchmark (Code, Math, General Prose) with greedy lossless check & AL reporting."""
import argparse, json, time, urllib.request
from pathlib import Path

PROMPTS = {
    "code_python": (
        "Write a complete, well-structured Python implementation of an LRU Cache with O(1) get and put "
        "using a custom doubly-linked list and hash map, including TTL expiration support, thread safety "
        "with threading.RLock, and comprehensive unit tests using unittest."
    ),
    "math_reasoning": (
        "Solve the following math problems step by step with full algebraic derivations:\n"
        "1. Find all positive integers n such that n^2 + 3n + 11 is divisible by n + 2.\n"
        "2. Compute the exact sum of the series sum_{k=1}^{100} k * 2^k and prove the closed-form formula by induction.\n"
        "3. A box contains 5 red, 4 blue, and 3 green balls. Four balls are drawn without replacement. "
        "Calculate the exact probability that at least one ball of each color is drawn."
    ),
    "general_prose": (
        "Explain the architectural evolution of modern heterogeneous datacenter accelerators from early GPGPU "
        "pipelines to disaggregated memory hierarchies, covering HBM bandwidth bottlenecks, cache coherence "
        "trade-offs, matrix instruction scheduling, thermal envelopes, and software compiler challenges in "
        "clear, detailed technical prose."
    ),
}

def call_chat(url, model, prompt, max_tokens=256):
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": False,
    }).encode()
    req = urllib.request.Request(
        f"{url}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read().decode())
    dt = time.perf_counter() - t0
    msg = data["choices"][0]["message"]
    text = (msg.get("reasoning_content") or "") + (msg.get("content") or "")
    usage = data.get("usage", {})
    pt = usage.get("prompt_tokens", 0)
    ct = usage.get("completion_tokens", 0)
    return {
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "wall_s": round(dt, 4),
        "tok_s": round(ct / dt, 2) if dt > 0 else 0.0,
        "text": text,
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:30000")
    ap.add_argument("--model", default="Qwen4-35B-A3B")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--ref", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    # Warmup
    call_chat(args.url, args.model, "Count from 1 to 10.", max_tokens=16)

    ref_data = json.loads(Path(args.ref).read_text()) if args.ref and Path(args.ref).exists() else None
    results = {}
    for k, p in PROMPTS.items():
        r = call_chat(args.url, args.model, p, max_tokens=args.max_tokens)
        match = None
        prefix_match_chars = None
        if ref_data and k in ref_data:
            rt = ref_data[k]["text"]
            gt = r["text"]
            match = (rt == gt)
            n_common = 0
            for a, b in zip(rt, gt):
                if a != b: break
                n_common += 1
            prefix_match_chars = f"{n_common}/{min(len(rt), len(gt))}"
        r["greedy_exact_match"] = match
        r["prefix_match_chars"] = prefix_match_chars
        results[k] = r
        print(f"[{k:14s}] ct={r['completion_tokens']:3d} wall={r['wall_s']:6.3f}s tok/s={r['tok_s']:6.2f} match={match} ({prefix_match_chars})", flush=True)
    Path(args.out).write_text(json.dumps(results, indent=2) + "\n")

if __name__ == "__main__":
    main()
