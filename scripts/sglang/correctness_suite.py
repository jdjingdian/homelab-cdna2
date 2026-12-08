#!/usr/bin/env python3
"""Fixed >=10-prompt greedy correctness suite for Qwen4-35B-A3B (incl. 32K/128K/250K NIAH)."""
import argparse
import json
import re
import sys
import time
import urllib.request
from transformers import AutoTokenizer

TOKENIZER_PATH = "/mnt/qnap/llm-models/Qwen4-35B-A3B/local-Qwen4-35B-A3B-W8A8-INT8"
FILLER_SENT = (
    "SR-IOV is a PCIe standard for hardware virtualization. "
    "It allows one physical device to present multiple virtual functions, "
    "each with its own configuration space and BARs. "
)


def call_completion(url, model, prompt, max_tokens=128):
    body = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0,
        "stop": ["\n\nQuestion:", "<|im_end|>"],
    }
    req = urllib.request.Request(
        f"{url}/v1/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.loads(r.read().decode())
    dt = time.perf_counter() - t0
    txt = d["choices"][0]["text"]
    return txt, d.get("usage", {}), round(dt, 2)


def make_niah(tok, target_tokens, depth_frac, key_label, secret_value):
    needle = f"\n[IMPORTANT RECORD] The secret verification code for {key_label} is {secret_value}. Remember this exact code.\n"
    question = f"\nQuestion: Based solely on the text above, what is the exact secret verification code for {key_label}? Reply with ONLY the code and nothing else.\nAnswer:"
    unit_ids = tok.encode(FILLER_SENT * 10, add_special_tokens=False)
    needle_ids = tok.encode(needle, add_special_tokens=False)
    q_ids = tok.encode(question, add_special_tokens=False)
    filler_budget = target_tokens - len(needle_ids) - len(q_ids)
    pre_budget = int(filler_budget * depth_frac)
    post_budget = filler_budget - pre_budget
    pre_ids = (unit_ids * ((pre_budget // len(unit_ids)) + 1))[:pre_budget]
    post_ids = (unit_ids * ((post_budget // len(unit_ids)) + 1))[:post_budget]
    return pre_ids + needle_ids + post_ids + q_ids


def build_cases(tok, include_250k=True):
    cases = [
        {
            "id": "01_math_arith",
            "prompt": "Compute 347 * 28 + 195 step by step, then write the final integer answer after FINAL_ANSWER=.\nSolution:",
            "max_tokens": 128,
            "check": lambda t: "9911" in t.replace(",", ""),
            "expect": "9911",
        },
        {
            "id": "02_math_algebra",
            "prompt": "Solve for x: 5x - 17 = 2x + 19. Show your work and end with x = <number>.\nSolution:",
            "max_tokens": 96,
            "check": lambda t: bool(re.search(r"x\s*=\s*12\b", t)),
            "expect": "x = 12",
        },
        {
            "id": "03_code_python",
            "prompt": "Write a Python function `def is_prime(n: int) -> bool:` that returns True iff n is a prime number. Output only valid Python code:\n```python\n",
            "max_tokens": 128,
            "check": lambda t: ("def is_prime" in t or "return" in t) and ("%" in t or "range" in t),
            "expect": "valid prime-check Python code",
        },
        {
            "id": "04_zh_factual",
            "prompt": "问题：请用简洁准确的中文回答，中国最长的河流叫什么名字？\n回答：",
            "max_tokens": 64,
            "check": lambda t: "长江" in t,
            "expect": "包含「长江」",
        },
        {
            "id": "05_en_factual",
            "prompt": "Question: What is the chemical symbol for Tungsten and what is its atomic number?\nAnswer:",
            "max_tokens": 64,
            "check": lambda t: ("W" in t) and ("74" in t),
            "expect": "W and 74",
        },
        {
            "id": "06_logic_syllogism",
            "prompt": "Premise 1: All blorps are snarks. Premise 2: No snarks are quuxes. Premise 3: Zog is a blorp.\nQuestion: Can Zog be a quux? Answer Yes or No and explain in one sentence.\nAnswer:",
            "max_tokens": 96,
            "check": lambda t: bool(re.search(r"\bNo\b", t, re.IGNORECASE)),
            "expect": "No",
        },
        {
            "id": "07_json_extract",
            "prompt": "Extract name, gpu, and power_w as a valid JSON object from: 'Host mi210-pf runs AMD MI210 capped at 160 watts.'\nJSON:\n{",
            "max_tokens": 96,
            "check": lambda t: ("mi210-pf" in t) and ("160" in t) and ("}" in t),
            "expect": "JSON with mi210-pf and 160",
        },
        {
            "id": "08_niah_32k_mid",
            "prompt": make_niah(tok, 32768, 0.50, "PROJECT_AURORA", "XK94-7721-ZETA"),
            "max_tokens": 32,
            "check": lambda t: "XK94-7721-ZETA" in t,
            "expect": "XK94-7721-ZETA",
        },
        {
            "id": "09_niah_128k_early",
            "prompt": make_niah(tok, 131072, 0.20, "VAULT_CDNA2", "QM38-5509-ORION"),
            "max_tokens": 32,
            "check": lambda t: "QM38-5509-ORION" in t,
            "expect": "QM38-5509-ORION",
        },
    ]
    if include_250k:
        cases.append(
            {
                "id": "10_niah_250k_late",
                "prompt": make_niah(tok, 250000, 0.78, "KERNEL_TRITON", "VN82-4190-HELIX"),
                "max_tokens": 32,
                "check": lambda t: "VN82-4190-HELIX" in t,
                "expect": "VN82-4190-HELIX",
            }
        )
    return cases


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:30000")
    ap.add_argument("--model", default="Qwen4-35B-A3B")
    ap.add_argument("--no-250k", action="store_true")
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--ref-json", default=None)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(TOKENIZER_PATH, trust_remote_code=True)
    cases = build_cases(tok, include_250k=not args.no_250k)
    ref_map = {}
    if args.ref_json:
        with open(args.ref_json) as f:
            ref_data = json.load(f)
            ref_map = {r["id"]: r["output"] for r in ref_data.get("results", [])}

    results = []
    passed = 0
    exact_match = 0
    for c in cases:
        txt, usage, dt = call_completion(args.url, args.model, c["prompt"], c["max_tokens"])
        ok = bool(c["check"](txt))
        passed += int(ok)
        ref_eq = (txt == ref_map[c["id"]]) if c["id"] in ref_map else None
        if ref_eq:
            exact_match += 1
        rec = {
            "id": c["id"],
            "pass": ok,
            "expect": c["expect"],
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "elapsed_s": dt,
            "exact_match_ref": ref_eq,
            "output": txt,
        }
        results.append(rec)
        preview = txt.replace("\n", "\\n")[:110]
        print(f"[{'PASS' if ok else 'FAIL'}] {c['id']:20s} pt={str(rec['prompt_tokens']):>6s} dt={dt:5.2f}s ref_eq={ref_eq} | {preview}", flush=True)

    summary = {
        "passed": passed,
        "total": len(cases),
        "all_passed": passed == len(cases),
        "exact_match_ref": exact_match if ref_map else None,
        "results": results,
    }
    print(f"=== CORRECTNESS: {passed}/{len(cases)} PASSED (exact_match_ref={summary['exact_match_ref']}) ===", flush=True)
    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
    sys.exit(0 if passed == len(cases) else 1)


if __name__ == "__main__":
    main()
