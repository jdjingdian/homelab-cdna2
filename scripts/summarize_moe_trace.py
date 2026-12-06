#!/usr/bin/env python3
"""Summarize fused_moe_kernel launches in a torch profiler trace (ROCm)."""
import collections
import gzip
import json
import sys


def main():
    p = sys.argv[1]
    with gzip.open(p, "rt") as f:
        d = json.load(f)
    ev = d.get("traceEvents", [])
    names = collections.Counter()
    tot = collections.defaultdict(float)
    for e in ev:
        if e.get("ph") == "X" and e.get("cat") in ("kernel", "Kernel", "gpu_op"):
            names[e["name"]] += 1
            tot[e["name"]] += e.get("dur", 0) / 1000.0
    print("events", len(ev))
    print("top kernels by total ms:")
    for n, ms in sorted(tot.items(), key=lambda x: -x[1])[:12]:
        print(f"  {ms:9.2f} ms  n={names[n]:5d}  {n[:70]}")
    moes = [e for e in ev if e.get("ph") == "X" and "fused_moe_kernel" in e.get("name", "")]
    print("fused_moe kernels:", len(moes))
    if not moes:
        return
    print("sample event keys:", sorted(moes[0].keys()))
    print("sample args:", json.dumps(moes[0].get("args", {}))[:300])
    clusters = collections.defaultdict(lambda: [0, 0.0])
    for e in moes:
        a = e.get("args", {}) or {}
        g = a.get("grid")
        key = tuple(g) if isinstance(g, list) else (str(a.get("grid")),)
        clusters[key][0] += 1
        clusters[key][1] += e.get("dur", 0)
    print("clusters (grid -> n, total_ms, avg_us):")
    for k, v in sorted(clusters.items(), key=lambda x: -x[1][1]):
        print(f"  grid={k}  n={v[0]:4d}  total={v[1]/1000:8.2f} ms  avg={v[1]/v[0]:7.1f} us")
    # duration histogram (us) to spot config families
    durs = sorted(e.get("dur", 0) for e in moes)
    print("dur min/med/max us:", durs[0], durs[len(durs) // 2], durs[-1])
    print("moe total ms:", round(sum(durs) / 1000.0, 2))


if __name__ == "__main__":
    main()
