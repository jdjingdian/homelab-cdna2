#!/usr/bin/env python3
"""Aggregate GPU kernel time from a PyTorch/Kineto chrome trace.

Usage: python3 analyze_torch_trace.py <trace.json.gz> [top_n]
"""

import collections
import gzip
import json
import sys

PATTERNS = [
    ("qsa_sparse", ("_qsa_sparse_paged_gqa_splitk_kernel",)),
    ("qsa_union", ("_union_attn_kernel",)),
    ("qsa_index", (
        "_qsa_mqa_paged_kernel", "_qsa_prepare_kernel",
        "_expand_qsa_indices_kernel", "_qsa_select",
    )),
    ("moe", ("fused_moe_kernel", "moe_")),
    ("gemm", ("Cijk_", "gemm", "GEMM")),
    ("gdn", ("gdn", "GDN", "chunk_", "delta", "mamba", "ssm", "conv1d")),
    ("hc", ("_hc_",)),
    ("norm", ("rms_norm", "layer_norm", "layernorm")),
    ("int8", ("scaled_mm", "int8", "quant")),
    ("sort_topk", ("sort", "topk", "radix", "select")),
]


def group(name: str) -> str:
    low = name.lower()
    for label, needles in PATTERNS:
        for n in needles:
            if n.lower() in low:
                return label
    return "other"


def main() -> None:
    path = sys.argv[1]
    top_n = int(sys.argv[2]) if len(sys.argv) > 2 else 45
    with gzip.open(path, "rt") as f:
        trace = json.load(f)

    kernels = collections.Counter()
    counts = collections.Counter()
    groups = collections.Counter()
    gcounts = collections.Counter()
    tmin = None
    tmax = None
    for e in trace.get("traceEvents", []):
        if e.get("ph") != "X":
            continue
        if e.get("cat") not in ("kernel", "gpu_memcpy", "gpu_memset"):
            continue
        dur = e.get("dur", 0) or 0
        name = e.get("name", "?")
        kernels[name] += dur
        counts[name] += 1
        groups[group(name)] += dur
        gcounts[group(name)] += 1
        ts = e.get("ts", 0) or 0
        tmin = ts if tmin is None else min(tmin, ts)
        tmax = ts + dur if tmax is None else max(tmax, ts + dur)

    total = sum(kernels.values())
    if not total:
        print("no kernel events")
        return
    span_ms = (tmax - tmin) / 1000.0
    print(f"window {span_ms:.1f} ms | gpu busy {total/1000.0:.1f} ms "
          f"| kernels {sum(counts.values())}")
    print("\n== by group ==")
    for label, dur in groups.most_common():
        print(f"{dur/1000.0:9.2f} ms {100.0*dur/total:5.1f}% "
              f"{gcounts[label]:6d}  {label}")
    print("\n== by kernel ==")
    for name, dur in kernels.most_common(top_n):
        print(f"{dur/1000.0:9.2f} ms {100.0*dur/total:5.1f}% "
              f"{counts[name]:6d}  {name[:120]}")


if __name__ == "__main__":
    main()
