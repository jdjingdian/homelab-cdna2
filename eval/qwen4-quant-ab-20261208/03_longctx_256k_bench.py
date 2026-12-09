#!/usr/bin/env python3
"""128K & 256K Long-Context Multi-Needle + Aggregation + Variable-Tracking Suite.

Tests 4 deterministic RULER-style long-context tasks against an OpenAI-compatible
SGLang endpoint with temperature=0.0, seed=42, measuring both exact accuracy
(sub-item recall + full-task pass) and prefill/decode throughput.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List

import requests


FILLER_PARAGRAPHS = [
    "In modern distributed systems, consensus protocols balance consistency, availability, and partition tolerance across asynchronous networks while handling message reordering and node restarts.",
    "Compiler optimization passes transform intermediate representations through static single assignment, loop invariant code motion, register allocation, and instruction scheduling to maximize throughput.",
    "High-bandwidth memory subsystems achieve multi-terabyte transfer rates by stacking DRAM dies vertically over a silicon interposer connected through wide parallel channels.",
    "Database storage engines organize write-ahead logs and log-structured merge trees to convert random mutations into sequential disk writes while background compaction reclaims space.",
    "Numerical linear algebra kernels exploit hierarchical tiling across registers, shared memory, and L2 cache to approach hardware matrix multiplication ceilings.",
    "Network congestion control algorithms estimate bottleneck link capacity and round-trip propagation delay to regulate packet pacing without inducing standing buffer queues.",
]


def make_haystack(target_tokens: int, inserts: List[tuple[float, str]]) -> str:
    """Build deterministic haystack of ~target_tokens with needles inserted at fractional depths."""
    # ~37.2 tokens per paragraph on Qwen4 tokenizer -> target_tokens / 37 paragraphs
    n_paras = max(20, int(target_tokens / 37.5))
    insert_map: Dict[int, List[str]] = {}
    for frac, needle in inserts:
        idx = max(1, min(n_paras - 1, int(n_paras * frac)))
        insert_map.setdefault(idx, []).append(needle)
    chunks: List[str] = []
    for i in range(n_paras):
        if i in insert_map:
            for n in insert_map[i]:
                chunks.append(n)
        chunks.append(f"[Log-{i:05d}] {FILLER_PARAGRAPHS[i % len(FILLER_PARAGRAPHS)]}")
    return "\n".join(chunks)


def build_tasks() -> List[Dict[str, Any]]:
    tasks = []

    # Task 1: 128K 4-Needle Multi-Retrieval
    needles_128 = [
        (0.10, "CRITICAL RECORD ALPHA: The authentication cipher for Sector-North is NORTH-7492-XK."),
        (0.37, "CRITICAL RECORD BETA: The authentication cipher for Sector-East is EAST-3185-QM."),
        (0.68, "CRITICAL RECORD GAMMA: The authentication cipher for Sector-South is SOUTH-9041-VP."),
        (0.92, "CRITICAL RECORD DELTA: The authentication cipher for Sector-West is WEST-6628-ZR."),
    ]
    tasks.append({
        "id": "ruler_128k_4needle",
        "target_ctx": 128000,
        "prompt": (
            make_haystack(125000, needles_128)
            + "\n\nQuestion: Extract all four CRITICAL RECORD authentication ciphers (North, East, South, West). "
            "Respond strictly as a JSON object with keys North, East, South, West."
        ),
        "expected": {
            "North": "NORTH-7492-XK",
            "East": "EAST-3185-QM",
            "South": "SOUTH-9041-VP",
            "West": "WEST-6628-ZR",
        },
        "type": "multi_needle",
    })

    # Task 2: 128K Cross-Needle Arithmetic Aggregation
    budgets = [
        (0.08, "QUARTERLY AUDIT ENTRY: Department Compute-Core allocated exactly 14250 credits."),
        (0.29, "QUARTERLY AUDIT ENTRY: Department Storage-Mesh allocated exactly 8730 credits."),
        (0.54, "QUARTERLY AUDIT ENTRY: Department Network-Fabric allocated exactly 21940 credits."),
        (0.76, "QUARTERLY AUDIT ENTRY: Department Kernel-Lab allocated exactly 6180 credits."),
        (0.94, "QUARTERLY AUDIT ENTRY: Department Security-Ops allocated exactly 11520 credits."),
    ]
    # Sum = 14250 + 8730 + 21940 + 6180 + 11520 = 62620, Max = Network-Fabric (21940)
    tasks.append({
        "id": "ruler_128k_aggregation",
        "target_ctx": 128000,
        "prompt": (
            make_haystack(125000, budgets)
            + "\n\nQuestion: Find all five QUARTERLY AUDIT ENTRY credit allocations, compute their exact total sum, "
            "and identify the department with the maximum allocation. "
            "Respond with a JSON object: {\"total_sum\": <int>, \"max_department\": \"<name>\", \"max_value\": <int>}."
        ),
        "expected": {"total_sum": 62620, "max_department": "Network-Fabric", "max_value": 21940},
        "type": "aggregation",
    })

    # Task 3: 256K 4-Needle Multi-Retrieval
    needles_256 = [
        (0.11, "VAULT KEY #1: Artifact-Orion checksum token is ORION-5829-LT."),
        (0.41, "VAULT KEY #2: Artifact-Vega checksum token is VEGA-1947-CB."),
        (0.73, "VAULT KEY #3: Artifact-Lyra checksum token is LYRA-8364-NF."),
        (0.95, "VAULT KEY #4: Artifact-Draco checksum token is DRACO-4073-HJ."),
    ]
    tasks.append({
        "id": "ruler_256k_4needle",
        "target_ctx": 256000,
        "prompt": (
            make_haystack(252000, needles_256)
            + "\n\nQuestion: Extract all four VAULT KEY checksum tokens for Orion, Vega, Lyra, and Draco. "
            "Respond strictly as a JSON object with keys Orion, Vega, Lyra, Draco."
        ),
        "expected": {
            "Orion": "ORION-5829-LT",
            "Vega": "VEGA-1947-CB",
            "Lyra": "LYRA-8364-NF",
            "Draco": "DRACO-4073-HJ",
        },
        "type": "multi_needle",
    })

    # Task 4: 256K Chronological Variable Tracking (4 state transitions)
    revs = [
        (0.12, "CONFIG REVISION 1: Set cluster parameter `PRIMARY_EPOCH_TAG` = \"EPOCH-ALPHA-101\"."),
        (0.38, "CONFIG REVISION 2: Override `PRIMARY_EPOCH_TAG` from \"EPOCH-ALPHA-101\" to \"EPOCH-BETA-204\"."),
        (0.67, "CONFIG REVISION 3: Override `PRIMARY_EPOCH_TAG` from \"EPOCH-BETA-204\" to \"EPOCH-GAMMA-309\"."),
        (0.91, "CONFIG REVISION 4 (FINAL): Override `PRIMARY_EPOCH_TAG` from \"EPOCH-GAMMA-309\" to \"EPOCH-OMEGA-417\"."),
    ]
    tasks.append({
        "id": "ruler_256k_var_tracking",
        "target_ctx": 256000,
        "prompt": (
            make_haystack(252000, revs)
            + "\n\nQuestion: Trace all CONFIG REVISION updates to `PRIMARY_EPOCH_TAG` in chronological order "
            "and report the final active value. "
            "Respond strictly as JSON: {\"history\": [\"...\", ...], \"final_value\": \"...\"}."
        ),
        "expected": {
            "history": ["EPOCH-ALPHA-101", "EPOCH-BETA-204", "EPOCH-GAMMA-309", "EPOCH-OMEGA-417"],
            "final_value": "EPOCH-OMEGA-417",
        },
        "type": "var_tracking",
    })

    return tasks


def grade(task: Dict[str, Any], content: str) -> Dict[str, Any]:
    exp = task["expected"]
    ttype = task["type"]
    text = content or ""
    if ttype == "multi_needle":
        hits = {k: (v in text) for k, v in exp.items()}
        return {"passed": all(hits.values()), "recall": sum(hits.values()) / len(hits), "details": hits}
    if ttype == "aggregation":
        has_sum = str(exp["total_sum"]) in text.replace(",", "")
        has_dept = exp["max_department"] in text
        has_max = str(exp["max_value"]) in text.replace(",", "")
        hits = {"total_sum": has_sum, "max_department": has_dept, "max_value": has_max}
        return {"passed": all(hits.values()), "recall": sum(hits.values()) / len(hits), "details": hits}
    if ttype == "var_tracking":
        hist_hits = [v in text for v in exp["history"]]
        # Check JSON final_value if parseable, else check final token appears after others
        final_ok = False
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            try:
                obj = json.loads(m.group(0))
                final_ok = obj.get("final_value") == exp["final_value"]
            except Exception:
                final_ok = exp["final_value"] in text
        else:
            final_ok = exp["final_value"] in text
        all_ok = all(hist_hits) and final_ok
        return {
            "passed": all_ok,
            "recall": (sum(hist_hits) + int(final_ok)) / (len(hist_hits) + 1),
            "details": {"history_hits": hist_hits, "final_ok": final_ok},
        }
    return {"passed": False, "recall": 0.0, "details": {}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:30000/v1")
    ap.add_argument("--model", default="Qwen4-35B-A3B")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tasks = build_tasks()
    results = []
    for t in tasks:
        t0 = time.time()
        resp = requests.post(
            f"{args.base_url.rstrip('/')}/chat/completions",
            json={
                "model": args.model,
                "messages": [{"role": "user", "content": t["prompt"]}],
                "temperature": 0.0,
                "top_p": 1.0,
                "seed": 42,
                "max_tokens": 2048,
            },
            timeout=600,
        )
        resp.raise_for_status()
        dt = time.time() - t0
        data = resp.json()
        msg = data["choices"][0]["message"]
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or ""
        usage = data.get("usage", {})
        g = grade(t, content)
        rec = {
            "id": t["id"],
            "passed": g["passed"],
            "recall": g["recall"],
            "details": g["details"],
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "elapsed_s": round(dt, 2),
            "content": content,
            "reasoning_len_chars": len(reasoning),
        }
        print(f"  [{t['id']}] passed={rec['passed']} recall={rec['recall']:.2f} prompt_tok={rec['prompt_tokens']} comp_tok={rec['completion_tokens']} elapsed={rec['elapsed_s']}s")
        results.append(rec)

    summary = {
        "passed_count": sum(1 for r in results if r["passed"]),
        "total": len(results),
        "avg_recall": round(sum(r["recall"] for r in results) / len(results), 4),
        "results": results,
    }
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Long-context summary: {summary['passed_count']}/{summary['total']} passed (avg recall {summary['avg_recall']:.2%})")


if __name__ == "__main__":
    main()
