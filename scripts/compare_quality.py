#!/usr/bin/env python3
"""Compare greedy outputs between the optimized and baseline services."""

import json

for tag in ("a", "b", "256"):
    cur = json.load(open(f"/tmp/qa_current_{tag}.json"))
    base = json.load(open(f"/tmp/qa_base_{tag}.json"))
    equal = cur["text"] == base["text"]
    print(f"{tag}: prompt_tokens {cur['prompt_tokens']}/{base['prompt_tokens']} "
          f"text_equal={equal}")
    if not equal:
        for i, (x, y) in enumerate(zip(cur["text"], base["text"])):
            if x != y:
                print(f"  first diff at char {i}:")
                print("  cur :", repr(cur["text"][max(0, i - 20):i + 60]))
                print("  base:", repr(base["text"][max(0, i - 20):i + 60]))
                break
        else:
            print("  length differs:", len(cur["text"]), len(base["text"]))
