#!/usr/bin/env python3
"""Statistical McNemar Paired Analysis + OpenCode Double-Blind Judge for W8A8 vs MoE4-Dense8.

Loads:
  - Pillar 1: KL/PPL probe comparison JSON (kl_compare.json)
  - Pillar 2: EvalScope per-item review/prediction JSONLs for humaneval, ifeval, math_500, ceval
  - Pillar 3: 128K/256K long-context results JSON
  - Pillar 4: Real OpenCode Agent 8-task coding suite JSON

Computes for every benchmark:
  - Accuracy A vs B, delta (pp)
  - Exact paired contingency table: (both_pass, a_only/lost, b_only/gained, both_fail)
  - Flip Rate = (lost + gained) / N
  - Two-sided exact McNemar p-value via scipy.stats.binomtest

Then runs OpenCode (with an external judge model) in strict DOUBLE-BLIND randomized
A/B order on anonymized coding diffs & divergent benchmark items, and emits a
complete JSON + Markdown decision summary.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def _exact_two_sided_mcnemar_p(k: int, n: int) -> float:
    """Exact two-sided binomial test p-value for H0: p = 0.5 (identical to scipy.stats.binomtest)."""
    if n == 0:
        return 1.0
    m = min(k, n - k)
    tail = sum(math.comb(n, i) for i in range(m + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


OPENCODE_BIN = "/Users/magicdian/.opencode/bin/opencode"


def mcnemar_stats(items_a: Dict[str, bool], items_b: Dict[str, bool]) -> Dict[str, Any]:
    common = sorted(set(items_a.keys()) & set(items_b.keys()))
    n = len(common)
    if n == 0:
        return {"n": 0, "error": "no overlapping items"}
    both_pass = sum(1 for k in common if items_a[k] and items_b[k])
    lost = sum(1 for k in common if items_a[k] and not items_b[k])       # A pass, B fail
    gained = sum(1 for k in common if not items_a[k] and items_b[k])     # A fail, B pass
    both_fail = sum(1 for k in common if not items_a[k] and not items_b[k])
    acc_a = (both_pass + lost) / n
    acc_b = (both_pass + gained) / n
    discordant = lost + gained
    pval = _exact_two_sided_mcnemar_p(lost, discordant) if discordant > 0 else 1.0
    return {
        "n": n,
        "acc_a": round(acc_a * 100.0, 2),
        "acc_b": round(acc_b * 100.0, 2),
        "delta_pp": round((acc_b - acc_a) * 100.0, 2),
        "both_pass": both_pass,
        "lost_a_only": lost,
        "gained_b_only": gained,
        "both_fail": both_fail,
        "flip_rate_pct": round(discordant / n * 100.0, 2),
        "mcnemar_p": round(pval, 5),
        "significant_0.05": pval < 0.05,
        "lost_ids": [k for k in common if items_a[k] and not items_b[k]],
        "gained_ids": [k for k in common if not items_a[k] and items_b[k]],
    }


def extract_evalscope_verdicts(work_dir: Path, dataset_hint: str) -> Tuple[Dict[str, bool], Dict[str, Dict[str, Any]]]:
    """Recursively locate EvalScope review JSONL files for a dataset and extract per-item bool verdicts."""
    verdicts: Dict[str, bool] = {}
    samples: Dict[str, Dict[str, Any]] = {}
    # EvalScope stores reviews under <work_dir>/**/reviews/**/*.jsonl
    candidates = sorted(work_dir.rglob("*.jsonl"))
    review_files = [
        p for p in candidates
        if "review" in str(p.parent).lower() and dataset_hint.lower() in p.name.lower()
    ]
    if not review_files:
        # Fallback: match dataset_hint anywhere in path under reviews/
        review_files = [
            p for p in candidates
            if "review" in str(p).lower() and dataset_hint.lower() in str(p).lower()
        ]
    for rf in review_files:
        subset = rf.stem
        for idx, line in enumerate(rf.read_text(encoding="utf-8").splitlines()):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            item_id = str(obj.get("index", obj.get("id", f"{subset}_{idx}")))
            if len(review_files) > 1:
                item_id = f"{subset}:{item_id}"
            passed = _extract_bool_score(obj)
            if passed is not None:
                verdicts[item_id] = passed
                samples[item_id] = obj
    return verdicts, samples


def _extract_bool_score(obj: Dict[str, Any]) -> Optional[bool]:
    # EvalScope v1.x review format: sample_score.score.value (dict or float/bool) or choices[0].review_result
    ss = obj.get("sample_score")
    if isinstance(ss, dict):
        sc = ss.get("score", ss)
        if isinstance(sc, dict):
            val = sc.get("value")
            if isinstance(val, bool):
                return val
            if isinstance(val, (int, float)):
                return float(val) >= 0.999
            if isinstance(val, dict):
                # Prefer prompt_level_strict_accuracy for IFEval, pass@1 for HumanEval, acc/exact_match otherwise
                for pref in ("prompt_level_strict", "prompt_level_strict_accuracy", "pass@1", "acc", "accuracy", "exact_match", "math_acc"):
                    if pref in val:
                        v = val[pref]
                        return bool(v) if isinstance(v, bool) else float(v) >= 0.999
                # Fallback first numeric value
                for v in val.values():
                    if isinstance(v, bool):
                        return v
                    if isinstance(v, (int, float)):
                        return float(v) >= 0.999
    # Legacy format
    choices = obj.get("choices")
    if isinstance(choices, list) and choices:
        rr = choices[0].get("review_result")
        if isinstance(rr, bool):
            return rr
        if isinstance(rr, (int, float)):
            return float(rr) >= 0.999
        if isinstance(rr, dict):
            for pref in ("prompt_level_strict_accuracy", "pass@1", "acc"):
                if pref in rr:
                    v = rr[pref]
                    return bool(v) if isinstance(v, bool) else float(v) >= 0.999
    for k in ("passed", "correct", "score", "acc"):
        if k in obj:
            v = obj[k]
            if isinstance(v, bool):
                return v
            if isinstance(v, (int, float)):
                return float(v) >= 0.999
    return None


def run_double_blind_judge(
    oc_a: Dict[str, Any],
    oc_b: Dict[str, Any],
    judge_model: str,
    out_dir: Path,
) -> Dict[str, Any]:
    """Use OpenCode + external strong model to perform randomized double-blind review of coding diffs."""
    rng = random.Random(20261208)
    res_a = {r["id"]: r for r in oc_a.get("results", [])}
    res_b = {r["id"]: r for r in oc_b.get("results", [])}
    blind_packets = []
    mapping = {}
    for tid in sorted(set(res_a.keys()) & set(res_b.keys())):
        ra, rb = res_a[tid], res_b[tid]
        swap = rng.choice([False, True])
        if not swap:
            x, y = ra, rb
            mapping[tid] = {"X": "w8a8", "Y": "moe4_dense8"}
        else:
            x, y = rb, ra
            mapping[tid] = {"X": "moe4_dense8", "Y": "w8a8"}
        blind_packets.append({
            "task_id": tid,
            "title": ra["title"],
            "System_X": {
                "hidden_test_passed": x["passed"],
                "elapsed_s": x["elapsed_s"],
                "tool_events": x["telemetry"]["tool_events"],
                "tool_errors": x["telemetry"]["tool_errors"],
                "git_diff": x["git_diff"][:3000],
            },
            "System_Y": {
                "hidden_test_passed": y["passed"],
                "elapsed_s": y["elapsed_s"],
                "tool_events": y["telemetry"]["tool_events"],
                "tool_errors": y["telemetry"]["tool_errors"],
                "git_diff": y["git_diff"][:3000],
            },
        })

    packet_file = out_dir / "double_blind_packets.json"
    packet_file.write_text(json.dumps(blind_packets, indent=2, ensure_ascii=False), encoding="utf-8")

    prompt = (
        f"You are an impartial senior systems engineer performing a STRICT DOUBLE-BLIND code quality review.\n"
        f"Read the file `{packet_file}` which contains 8 coding tasks solved independently by anonymized `System_X` and `System_Y`.\n"
        f"For EACH task_id, evaluate correctness (hidden test pass), edge-case robustness, code cleanliness, and tool-use efficiency, "
        f"and pick a verdict: `X` (X clearly better), `Y` (Y clearly better), or `TIE` (equivalent quality).\n"
        f"Respond ONLY with a single valid JSON object (no markdown fences) matching:\n"
        f'{{"verdicts": [{{"task_id": "...", "winner": "X|Y|TIE", "reason": "concise 1-sentence reason"}}], "overall_note": "2-sentence blind synthesis"}}'
    )

    cmd = [
        OPENCODE_BIN,
        "run",
        "--standalone",
        "--auto",
        "--archived",
        "-m", judge_model,
        prompt,
    ]
    try:
        proc = subprocess.run(cmd, cwd=out_dir, capture_output=True, text=True, timeout=180)
        raw = proc.stdout.strip()
    except Exception as e:
        return {"error": str(e), "mapping": mapping}

    # Parse JSON from output
    import re
    m = re.search(r"\{.*\}", raw, re.S)
    parsed = None
    if m:
        try:
            parsed = json.loads(m.group(0))
        except Exception:
            parsed = None

    unblinded = []
    wins = {"w8a8": 0, "moe4_dense8": 0, "TIE": 0}
    if parsed and isinstance(parsed.get("verdicts"), list):
        for v in parsed["verdicts"]:
            tid = v.get("task_id")
            w = v.get("winner", "TIE")
            if tid in mapping:
                real = mapping[tid][w] if w in ("X", "Y") else "TIE"
                wins[real] = wins.get(real, 0) + 1
                unblinded.append({
                    "task_id": tid,
                    "blind_winner": w,
                    "real_winner": real,
                    "reason": v.get("reason", ""),
                })

    return {
        "judge_model": judge_model,
        "wins": wins,
        "unblinded_verdicts": unblinded,
        "overall_note": parsed.get("overall_note", "") if parsed else "",
        "raw_stdout_tail": raw[-1500:],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir-a", required=True, help="Directory for Model A (w8a8)")
    ap.add_argument("--dir-b", required=True, help="Directory for Model B (moe4_dense8)")
    ap.add_argument("--kl-json", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--judge-model", default="input-claude/claude-sonnet-5-5")
    ap.add_argument("--skip-judge", action="store_true")
    args = ap.parse_args()

    da, db, out_dir = Path(args.dir_a), Path(args.dir_b), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    report: Dict[str, Any] = {"kl_ppl": json.loads(Path(args.kl_json).read_text())}

    # EvalScope benchmarks
    eval_stats: Dict[str, Any] = {}
    all_a: Dict[str, bool] = {}
    all_b: Dict[str, bool] = {}
    for ds in ["humaneval", "ifeval", "math_500", "ceval"]:
        va, _ = extract_evalscope_verdicts(da / "evalscope", ds)
        vb, _ = extract_evalscope_verdicts(db / "evalscope", ds)
        if va and vb:
            eval_stats[ds] = mcnemar_stats(va, vb)
            for k, v in va.items():
                all_a[f"{ds}:{k}"] = v
            for k, v in vb.items():
                all_b[f"{ds}:{k}"] = v
    report["evalscope"] = eval_stats

    # Long-context 128K/256K
    lca = json.loads((da / "longctx.json").read_text())
    lcb = json.loads((db / "longctx.json").read_text())
    lva = {r["id"]: bool(r["passed"]) for r in lca["results"]}
    lvb = {r["id"]: bool(r["passed"]) for r in lcb["results"]}
    report["longctx"] = {
        "mcnemar": mcnemar_stats(lva, lvb),
        "avg_recall_a": lca["avg_recall"],
        "avg_recall_b": lcb["avg_recall"],
        "details_a": lca["results"],
        "details_b": lcb["results"],
    }
    for k, v in lva.items():
        all_a[f"longctx:{k}"] = v
    for k, v in lvb.items():
        all_b[f"longctx:{k}"] = v

    # OpenCode 8-task Agent Suite
    oca = json.loads((da / "opencode_agent.json").read_text())
    ocb = json.loads((db / "opencode_agent.json").read_text())
    ova = {r["id"]: bool(r["passed"]) for r in oca["results"]}
    ovb = {r["id"]: bool(r["passed"]) for r in ocb["results"]}
    report["opencode_agent"] = {
        "mcnemar": mcnemar_stats(ova, ovb),
        "elapsed_a_s": oca["total_elapsed_s"],
        "elapsed_b_s": ocb["total_elapsed_s"],
        "tool_errors_a": sum(r["telemetry"]["tool_errors"] for r in oca["results"]),
        "tool_errors_b": sum(r["telemetry"]["tool_errors"] for r in ocb["results"]),
    }
    for k, v in ova.items():
        all_a[f"opencode:{k}"] = v
    for k, v in ovb.items():
        all_b[f"opencode:{k}"] = v

    # Aggregate across ALL binary items
    report["aggregate_all_items"] = mcnemar_stats(all_a, all_b)

    # OpenCode Double-Blind Judge
    if not args.skip_judge:
        report["double_blind_judge"] = run_double_blind_judge(oca, ocb, args.judge_model, out_dir)

    out_json = out_dir / "ab_final_summary.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "kl_overall": report["kl_ppl"]["overall"],
        "evalscope": {k: {kk: vv for kk, vv in v.items() if kk not in ("lost_ids", "gained_ids")} for k, v in eval_stats.items()},
        "longctx": {k: v for k, v in report["longctx"]["mcnemar"].items() if k not in ("lost_ids", "gained_ids")},
        "opencode_agent": {k: v for k, v in report["opencode_agent"]["mcnemar"].items() if k not in ("lost_ids", "gained_ids")},
        "aggregate_all_items": {k: v for k, v in report["aggregate_all_items"].items() if k not in ("lost_ids", "gained_ids")},
        "double_blind_judge_wins": report.get("double_blind_judge", {}).get("wins"),
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
