#!/usr/bin/env python3
"""Real OpenCode Agent Coding & Tool-Use Benchmark (8 isolated repo tasks).

Runs `opencode run -m mi210-sglang/Qwen4-35B-A3B --auto --format json --standalone`
against the target SGLang OpenAI-compatible server in fresh git sandboxes using an
isolated temporary OPENCODE_CONFIG (never touching ~/.config/opencode/).

After OpenCode exits, runs hidden automated verification tests, captures full git
diff, tool-call telemetry, error counts, and wall time for W8A8 vs MoE4-Dense8 A/B
and subsequent Double-Blind Judge review.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List


OPENCODE_BIN = "/Users/magicdian/.opencode/bin/opencode"


def _write_files(root: Path, files: Dict[str, str]) -> None:
    for rel, content in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")


def _init_git(root: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.email", "bench@local"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.name", "bench"], cwd=root, check=True)
    subprocess.run(["git", "add", "-A"], cwd=root, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "initial"], cwd=root, check=True)


TASKS: List[Dict[str, Any]] = [
    {
        "id": "t01_lru_ttl_concurrency",
        "title": "TTL + Byte-Budget LRU Cache Bugfix",
        "files": {
            "cache.py": '''import time
from collections import OrderedDict
from typing import Any, Optional, Tuple


class ByteTTLCache:
    """Byte-bounded LRU cache with per-entry TTL."""

    def __init__(self, max_bytes: int) -> None:
        self.max_bytes = max_bytes
        self._data: OrderedDict[str, Tuple[Any, int, float]] = OrderedDict()
        self.used_bytes = 0

    def get(self, key: str, now: Optional[float] = None) -> Optional[Any]:
        now = time.monotonic() if now is None else now
        if key not in self._data:
            return None
        val, size, exp = self._data[key]
        if exp <= now:
            # BUG 1: does not evict expired entry or reclaim used_bytes!
            return None
        self._data.move_to_end(key)
        return val

    def put(self, key: str, value: Any, size: int, ttl: float, now: Optional[float] = None) -> bool:
        now = time.monotonic() if now is None else now
        if size > self.max_bytes or ttl <= 0:
            return False
        # BUG 2: does not purge expired entries before evicting live LRU entries!
        if key in self._data:
            _, old_size, _ = self._data.pop(key)
            self.used_bytes -= old_size
        while self.used_bytes + size > self.max_bytes and self._data:
            _, (_, victim_size, _) = self._data.popitem(last=False)
            self.used_bytes -= victim_size
        self._data[key] = (value, size, now + ttl)
        self.used_bytes += size
        return True

    def stats(self) -> dict:
        return {"entries": len(self._data), "used_bytes": self.used_bytes}
''',
            "test_basic.py": '''from cache import ByteTTLCache

def test_basic_put_get():
    c = ByteTTLCache(100)
    assert c.put("a", 1, 40, ttl=10.0, now=0.0)
    assert c.get("a", now=5.0) == 1
    assert c.get("a", now=10.0) is None

if __name__ == "__main__":
    test_basic_put_get()
    print("BASIC_OK")
''',
        },
        "prompt": (
            "Inspect `cache.py` and `test_basic.py`. Fix all bugs in `ByteTTLCache` so that:\n"
            "1. Expired entries (`exp <= now`) are properly removed and their bytes reclaimed in `get()`.\n"
            "2. Before evicting live entries in `put()`, all expired entries (`exp <= now`) are purged first so live entries are not unnecessarily evicted.\n"
            "3. Updating an existing key or inserting a zero-byte / negative-TTL entry maintains accurate `used_bytes` and `len(_data)`.\n"
            "Run `python3 test_basic.py` to verify, and make sure `cache.py` has no syntax errors."
        ),
        "hidden_test": '''from cache import ByteTTLCache

c = ByteTTLCache(100)
assert c.put("a", "va", 60, ttl=5.0, now=0.0)
assert c.put("b", "vb", 40, ttl=50.0, now=1.0)
assert c.stats() == {"entries": 2, "used_bytes": 100}

# At t=6, "a" is expired. get("a") must return None AND reclaim 60 bytes!
assert c.get("a", now=6.0) is None
assert c.stats() == {"entries": 1, "used_bytes": 40}

# Put "c" (60 bytes) expiring at t=10, then at t=12 put "d" (60 bytes):
# "c" is expired, so "b" (live, older) must NOT be evicted!
assert c.put("c", "vc", 60, ttl=4.0, now=6.0)
assert c.put("d", "vd", 60, ttl=20.0, now=12.0)
assert c.get("b", now=13.0) == "vb", "Live entry b was wrongly evicted instead of expired c!"
assert c.get("d", now=13.0) == "vd"
assert c.stats() == {"entries": 2, "used_bytes": 100}

# Reject oversized or non-positive ttl without corrupting state
assert c.put("big", "x", 101, ttl=10.0, now=13.0) is False
assert c.put("badttl", "x", 10, ttl=0.0, now=13.0) is False
assert c.stats() == {"entries": 2, "used_bytes": 100}

# Updating existing key updates size cleanly
assert c.put("d", "vd2", 30, ttl=20.0, now=14.0) is True
assert c.get("d", now=15.0) == "vd2"
assert c.stats() == {"entries": 2, "used_bytes": 70}
print("HIDDEN_PASS")
''',
    },
    {
        "id": "t02_interval_index",
        "title": "Streaming Interval Index Implementation",
        "files": {
            "intervals.py": '''"""Implement IntervalIndex supporting half-open intervals [start, end)."""

from typing import List, Tuple


class IntervalIndex:
    def __init__(self) -> None:
        raise NotImplementedError

    def add(self, start: int, end: int) -> None:
        """Add half-open interval [start, end). Ignore if start >= end."""
        raise NotImplementedError

    def merged(self) -> List[Tuple[int, int]]:
        """Return sorted list of disjoint, non-touching merged intervals."""
        raise NotImplementedError

    def contains(self, point: int) -> bool:
        """Return True iff point lies in some added [start, end) interval."""
        raise NotImplementedError

    def total_length(self) -> int:
        """Return total integer length covered across all merged intervals."""
        raise NotImplementedError

    def remove(self, start: int, end: int) -> None:
        """Remove half-open range [start, end) from the covered set."""
        raise NotImplementedError
''',
        },
        "prompt": (
            "Implement all methods of `IntervalIndex` in `intervals.py` for half-open integer intervals `[start, end)`. "
            "Handle touching intervals (`[1, 3)` and `[3, 5)` merge into `[1, 5)`), nested intervals, negative coordinates, "
            "empty/inverted intervals (`start >= end` ignored), and `remove(start, end)` splitting or trimming intervals cleanly. "
            "Verify your implementation with Python assertions via bash."
        ),
        "hidden_test": '''from intervals import IntervalIndex

idx = IntervalIndex()
assert idx.merged() == []
assert idx.total_length() == 0
assert not idx.contains(0)

idx.add(5, 10)
idx.add(1, 3)
idx.add(3, 5)  # touches both -> [1, 10)
assert idx.merged() == [(1, 10)]
assert idx.total_length() == 9
assert idx.contains(1) and idx.contains(9) and not idx.contains(10) and not idx.contains(0)

idx.add(20, 20)  # empty ignored
idx.add(25, 22)  # inverted ignored
idx.add(-10, -2)
assert idx.merged() == [(-10, -2), (1, 10)]
assert idx.contains(-10) and not idx.contains(-2)

# Split middle
idx.remove(4, 7)
assert idx.merged() == [(-10, -2), (1, 4), (7, 10)]
assert not idx.contains(4) and not idx.contains(6) and idx.contains(7)

# Remove spanning multiple intervals
idx.remove(-5, 8)
assert idx.merged() == [(-10, -5), (8, 10)]
assert idx.total_length() == 7

# Remove everything
idx.remove(-100, 100)
assert idx.merged() == []
assert idx.total_length() == 0
print("HIDDEN_PASS")
''',
    },
    {
        "id": "t03_kv_ring_bugfix",
        "title": "DraftKVRing Buffer 3-Bug Fix",
        "files": {
            "kv_ring.py": '''"""Ring-buffer KV cache with pinned attention-sink prefix."""

from typing import List, Optional


class DraftKVRing:
    """Stores up to `capacity` tokens: indices [0, sink_size) are pinned sinks,
    and indices [sink_size, capacity) form a circular sliding window."""

    def __init__(self, capacity: int, sink_size: int = 4) -> None:
        if capacity <= sink_size or sink_size < 0:
            raise ValueError("capacity must exceed sink_size >= 0")
        self.capacity = capacity
        self.sink_size = sink_size
        self.ring_size = capacity - sink_size
        self.slots: List[Optional[int]] = [None] * capacity
        self.total_written = 0

    def append(self, token_ids: List[int]) -> List[int]:
        """Append tokens and return the physical slot indices written."""
        written_slots: List[int] = []
        for tok in token_ids:
            if self.total_written < self.sink_size:
                slot = self.total_written
            else:
                # BUG 1: off-by-one / wrong modulo uses capacity instead of ring_size!
                slot = self.sink_size + ((self.total_written - self.sink_size) % self.capacity)
                if slot >= self.capacity:
                    slot = self.sink_size
            self.slots[slot] = tok
            self.total_written += 1
            written_slots.append(slot)
        return written_slots

    def active_tokens_in_order(self) -> List[int]:
        """Return currently retained tokens in chronological order (sinks + recent window)."""
        if self.total_written <= self.capacity:
            return [t for t in self.slots[: self.total_written] if t is not None]
        sinks = [t for t in self.slots[: self.sink_size] if t is not None]
        # BUG 2: wrong chronological start index in ring after wrap-around!
        ring_written = self.total_written - self.sink_size
        start = self.sink_size + (ring_written % self.ring_size)
        window = self.slots[start:] + self.slots[self.sink_size : start]
        # BUG 3: forgets to handle rollback() shrinking total_written cleanly!
        return sinks + [t for t in window if t is not None]

    def rollback(self, count: int) -> None:
        """Undo the last `count` appended tokens (for speculative reject).
        Only valid when count <= min(total_written, ring_size) and does not cross overwritten data."""
        if count < 0 or count > self.total_written:
            raise ValueError("invalid rollback count")
        self.total_written -= count
''',
        },
        "prompt": (
            "Inspect `kv_ring.py` and fix all bugs in `DraftKVRing`:\n"
            "1. `append()` must keep `[0, sink_size)` pinned permanently once filled, and wrap subsequent tokens strictly inside `[sink_size, capacity)` modulo `ring_size`.\n"
            "2. `active_tokens_in_order()` must return all currently retained tokens in exact chronological order, both before and after wrap-around AND after `rollback(count)`.\n"
            "3. `rollback(count)` must cleanly undo the last `count` appended tokens (including clearing/restoring slots or tracking logical ring state so rolling back even after wrap-around when `count <= ring_size` works accurately, or when `total_written` drops below `capacity`—keep a small undo history if needed so rollback after overwrite also restores overwritten ring entries!).\n"
            "Test thoroughly with python3 via bash."
        ),
        "hidden_test": '''from kv_ring import DraftKVRing

# Basic wrap-around with sink_size=2, capacity=6 (ring_size=4)
r = DraftKVRing(capacity=6, sink_size=2)
slots = r.append([10, 11, 12, 13, 14, 15])
assert slots == [0, 1, 2, 3, 4, 5]
assert r.active_tokens_in_order() == [10, 11, 12, 13, 14, 15]

# Append 3 more -> overwrites slots 2, 3, 4 (sinks 0, 1 stay 10, 11!)
slots2 = r.append([16, 17, 18])
assert slots2 == [2, 3, 4]
assert r.slots[0] == 10 and r.slots[1] == 11
assert r.active_tokens_in_order() == [10, 11, 15, 16, 17, 18]

# Wrap full cycle again
slots3 = r.append([19, 20])
assert slots3 == [5, 2]
assert r.active_tokens_in_order() == [10, 11, 17, 18, 19, 20]

# Rollback 2 tokens before wrap-around on a fresh ring
r2 = DraftKVRing(capacity=6, sink_size=2)
r2.append([1, 2, 3, 4, 5])
r2.rollback(2)
assert r2.active_tokens_in_order() == [1, 2, 3]
assert r2.append([30, 40]) == [3, 4]
assert r2.active_tokens_in_order() == [1, 2, 3, 30, 40]

# Rollback 1 token AFTER wrap-around (restoring logical state!)
r3 = DraftKVRing(capacity=6, sink_size=2)
r3.append([10, 11, 12, 13, 14, 15, 16])  # active: [10, 11, 13, 14, 15, 16]
r3.rollback(1)
assert r3.active_tokens_in_order() == [10, 11, 12, 13, 14, 15]
assert r3.append([99]) == [2]
assert r3.active_tokens_in_order() == [10, 11, 13, 14, 15, 99]
print("HIDDEN_PASS")
''',
    },
    {
        "id": "t04_etl_pipeline_bugs",
        "title": "JSONL ETL Pipeline Timezone/Dedup/Decimal Fix",
        "files": {
            "events.jsonl": '''{"id": "e1", "ts": "2026-12-08T00:30:00+08:00", "user": "u1", "amount": "10.10"}
{"id": "e2", "ts": "2026-12-07T23:50:00Z", "user": "u2", "amount": "0.20"}
{"id": "e1", "ts": "2026-12-08T00:30:00+08:00", "user": "u1", "amount": "10.10"}
{BROKEN JSON LINE
{"id": "e3", "ts": "2026-12-08T01:00:00Z", "user": "u1", "amount": "-3.05"}
{"id": "e4", "ts": "2026-12-08T09:15:00+08:00", "user": "u2", "amount": "19.99"}
{"id": "e5", "ts": "2026-12-08T02:00:00Z", "user": "u3", "amount": "not_a_number"}
''',
            "etl.py": '''import json
from collections import defaultdict
from pathlib import Path


def summarize_events(path: str) -> dict:
    """Summarize JSONL transaction events by UTC date (YYYY-MM-DD).

    Expected output:
    {
      "by_date": {
        "YYYY-MM-DD": {"count": int, "net_cents": int, "users": sorted_unique_list}
      },
      "duplicates_skipped": int,
      "malformed_skipped": int,
    }
    """
    by_date = defaultdict(lambda: {"count": 0, "net_cents": 0, "users": set()})
    for line in Path(path).read_text().splitlines():
        obj = json.loads(line)
        day = obj["ts"][:10]  # BUG: ignores timezone offset!
        cents = int(float(obj["amount"]) * 100)  # BUG: float rounding error!
        by_date[day]["count"] += 1
        by_date[day]["net_cents"] += cents
        by_date[day]["users"].add(obj["user"])
    return {
        "by_date": {
            d: {"count": v["count"], "net_cents": v["net_cents"], "users": sorted(v["users"])}
            for d, v in sorted(by_date.items())
        },
        "duplicates_skipped": 0,
        "malformed_skipped": 0,
    }
''',
        },
        "prompt": (
            "Inspect `etl.py` and `events.jsonl`. Fix `summarize_events(path)` so that:\n"
            "1. Malformed JSON lines or records missing required fields (`id`, `ts`, `user`, `amount`) or with unparseable `ts`/`amount` are skipped and counted in `malformed_skipped`.\n"
            "2. Duplicate event `id` values are skipped (keeping the first valid occurrence) and counted in `duplicates_skipped`.\n"
            "3. Timestamps are converted accurately to **UTC** before extracting the `YYYY-MM-DD` date key (e.g. `2026-12-08T00:30:00+08:00` is `2026-12-07` in UTC!).\n"
            "4. `amount` is converted to exact integer `net_cents` using `Decimal` (no float precision bugs like `19.99 * 100 -> 1998`).\n"
            "Verify against `events.jsonl` via bash."
        ),
        "hidden_test": '''from etl import summarize_events

res = summarize_events("events.jsonl")
assert res["duplicates_skipped"] == 1, f"got {res}"
assert res["malformed_skipped"] == 2, f"got {res}"
assert res["by_date"] == {
    "2026-12-07": {"count": 2, "net_cents": 1030, "users": ["u1", "u2"]},
    "2026-12-08": {"count": 2, "net_cents": 1694, "users": ["u1", "u2"]},
}, f"unexpected by_date: {res['by_date']}"
print("HIDDEN_PASS")
''',
    },
    {
        "id": "t05_sqlite_analytics",
        "title": "SQLite Join Fan-Out & NULL Aggregation Fix",
        "files": {
            "analytics.py": '''import sqlite3
from typing import Dict, List


def init_db(conn: sqlite3.Connection) -> None:
    conn.executescript("""
    CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT NOT NULL);
    CREATE TABLE orders (id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL, shipping_cents INTEGER NOT NULL);
    CREATE TABLE order_items (id INTEGER PRIMARY KEY, order_id INTEGER NOT NULL, qty INTEGER NOT NULL, unit_cents INTEGER NOT NULL);
    """)


def user_spend_report(conn: sqlite3.Connection) -> List[Dict]:
    """Return one row per user (ordered by user id ASC):
    {"user_id": int, "name": str, "order_count": int, "total_cents": int}
    where total_cents = sum(order_items.qty * unit_cents) + sum(orders.shipping_cents).
    Users with 0 orders must appear with order_count=0 and total_cents=0.
    """
    # BUG: joining orders and order_items directly multiplies shipping_cents by item count,
    # and COUNT(orders.id) counts joined item rows instead of distinct orders!
    rows = conn.execute("""
        SELECT
            u.id,
            u.name,
            COUNT(o.id) AS order_count,
            SUM(o.shipping_cents + oi.qty * oi.unit_cents) AS total_cents
        FROM users u
        JOIN orders o ON o.user_id = u.id
        JOIN order_items oi ON oi.order_id = o.id
        GROUP BY u.id, u.name
        ORDER BY u.id ASC
    """).fetchall()
    return [
        {"user_id": r[0], "name": r[1], "order_count": r[2], "total_cents": r[3]}
        for r in rows
    ]
''',
        },
        "prompt": (
            "Inspect `analytics.py` and fix `user_spend_report(conn)` so it avoids JOIN fan-out "
            "double-counting `shipping_cents` and `order_count`, handles users with zero orders (returning 0, not None or omitted), "
            "and handles orders that have zero items (shipping still counts if order exists). Test with sqlite3 in memory via bash."
        ),
        "hidden_test": '''import sqlite3
from analytics import init_db, user_spend_report

conn = sqlite3.connect(":memory:")
init_db(conn)
conn.executemany("INSERT INTO users VALUES (?, ?)", [(1, "Alice"), (2, "Bob"), (3, "Carol")])
# Alice: order 10 (ship 500, 2 items: 2*1000 + 1*300 = 2300 -> 2800), order 11 (ship 400, 0 items -> 400) => total 3200, 2 orders
# Bob: 0 orders => total 0, 0 orders
# Carol: order 20 (ship 250, 3 items: 1*100, 2*50, 4*25 = 300 -> 550) => total 550, 1 order
conn.executemany("INSERT INTO orders VALUES (?, ?, ?)", [(10, 1, 500), (11, 1, 400), (20, 3, 250)])
conn.executemany("INSERT INTO order_items VALUES (?, ?, ?, ?)", [
    (1, 10, 2, 1000),
    (2, 10, 1, 300),
    (3, 20, 1, 100),
    (4, 20, 2, 50),
    (5, 20, 4, 25),
])
rep = user_spend_report(conn)
assert rep == [
    {"user_id": 1, "name": "Alice", "order_count": 2, "total_cents": 3200},
    {"user_id": 2, "name": "Bob", "order_count": 0, "total_cents": 0},
    {"user_id": 3, "name": "Carol", "order_count": 1, "total_cents": 550},
], f"got {rep}"
print("HIDDEN_PASS")
''',
    },
    {
        "id": "t06_expr_parser_refactor",
        "title": "Expression Parser Refactor + Right-Assoc Power & Unary Minus",
        "files": {
            "expr.py": '''"""Arithmetic expression evaluator (NO eval()/exec() allowed!)."""


class ExprError(ValueError):
    pass


def evaluate(source: str) -> float:
    """Evaluate arithmetic expression supporting +, -, *, /, ^ (right-associative power),
    unary +/-, parentheses, and float/int literals. Raise ExprError on invalid syntax or div-by-zero."""
    raise NotImplementedError
''',
        },
        "prompt": (
            "Implement `evaluate(source: str) -> float` in `expr.py` (without using Python's `eval()` or `exec()` or `ast.literal_eval`!). "
            "Support:\n"
            "- Integer and floating-point literals\n"
            "- `+`, `-`, `*`, `/`, parentheses `(...)`\n"
            "- Right-associative exponentiation `^` (e.g., `2 ^ 3 ^ 2 == 512`)\n"
            "- Unary `+` and `-` with standard mathematical precedence where `-2 ^ 2 == -4` and `(-2) ^ 2 == 4` and `2 ^ -3 == 0.125`\n"
            "- Raise `ExprError` on empty input, syntax errors, trailing tokens, mismatched parentheses, or division by zero.\n"
            "Verify all edge cases with python3 via bash."
        ),
        "hidden_test": '''import ast
import math
import inspect
import expr
from expr import evaluate, ExprError

src = inspect.getsource(expr)
tree = ast.parse(src)
for node in ast.walk(tree):
    if isinstance(node, ast.Call):
        fn = node.func
        name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
        assert name not in ("eval", "exec", "literal_eval"), f"{name}() is forbidden"

assert evaluate("1 + 2 * 3") == 7.0
assert evaluate("(1 + 2) * 3") == 9.0
assert evaluate("2 ^ 3 ^ 2") == 512.0
assert evaluate("-2 ^ 2") == -4.0
assert evaluate("(-2) ^ 2") == 4.0
assert math.isclose(evaluate("2 ^ -3"), 0.125)
assert math.isclose(evaluate("--5 + +3 * (2 - 4) / 2"), 2.0)
assert math.isclose(evaluate("3.5 * 2 - 1.25"), 5.75)

for bad in ["", "   ", "1 / 0", "(1 + 2", "1 + * 2", "1 2", "2 ^ (3 - 3) / (1 - 1)"]:
    try:
        evaluate(bad)
        raise AssertionError(f"Expected ExprError for {bad!r}")
    except ExprError:
        pass
print("HIDDEN_PASS")
''',
    },
    {
        "id": "t07_cli_edge_cases",
        "title": "CLI Mini-Grep Flags, Stdin & Exit Code Fix",
        "files": {
            "mini_grep.py": '''#!/usr/bin/env python3
"""Minimal grep-like CLI:
Usage: mini_grep.py [-i] [-F] [-n] [-c] PATTERN [FILE ...]
- If no FILE is given or FILE is '-', read from stdin.
- -i: case-insensitive
- -F: treat PATTERN as fixed literal string (not regex)
- -n: prefix output lines with 1-based line number (e.g. '3:line')
- -c: print only count of matching lines per file (or total for single input)
- When multiple files are given, prefix each output line with 'FILENAME:'
- Exit codes: 0 if >=1 match found, 1 if 0 matches found, 2 if error (e.g. missing file or bad regex).
"""
import re
import sys


def main(argv=None) -> int:
    # Broken stub
    args = sys.argv[1:] if argv is None else argv
    if not args:
        return 2
    pat = args[0]
    files = args[1:]
    matched = False
    for fn in files:
        with open(fn) as f:
            for line in f:
                if re.search(pat, line):
                    print(line, end="")
                    matched = True
    return 0 if matched else 1


if __name__ == "__main__":
    sys.exit(main())
''',
        },
        "prompt": (
            "Read the docstring specification in `mini_grep.py` and implement the full CLI behavior cleanly "
            "(flags `-i`, `-F`, `-n`, `-c`, stdin when no files or `-`, multi-file `FILENAME:` prefixing, "
            "proper exit codes `0` / `1` / `2` on missing file or invalid regex, ensuring output lines end with newline). "
            "Test every flag and exit code via bash."
        ),
        "hidden_test": '''import subprocess, sys, tempfile
from pathlib import Path

with tempfile.TemporaryDirectory() as d:
    p1 = Path(d) / "a.txt"
    p2 = Path(d) / "b.txt"
    p1.write_text("Hello World\\nfoo.bar\\nfooXbar\\n")
    p2.write_text("hello again\\nother\\n")

    # -i -n single file
    r = subprocess.run([sys.executable, "mini_grep.py", "-i", "-n", "hello", str(p1)], capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout == "1:Hello World\\n", (r.returncode, r.stdout)

    # -F fixed string matches foo.bar only, not fooXbar
    r = subprocess.run([sys.executable, "mini_grep.py", "-F", "foo.bar", str(p1)], capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout == "foo.bar\\n", (r.returncode, r.stdout)

    # Multiple files + -i -c
    r = subprocess.run([sys.executable, "mini_grep.py", "-i", "-c", "hello", str(p1), str(p2)], capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout == f"{p1}:1\\n{p2}:1\\n", (r.returncode, r.stdout)

    # Stdin + no match -> exit 1
    r = subprocess.run([sys.executable, "mini_grep.py", "zzz"], input="abc\\ndef\\n", capture_output=True, text=True)
    assert r.returncode == 1 and r.stdout == "", (r.returncode, r.stdout)

    # Missing file -> exit 2
    r = subprocess.run([sys.executable, "mini_grep.py", "abc", str(Path(d) / "nope.txt")], capture_output=True, text=True)
    assert r.returncode == 2, (r.returncode, r.stderr)

    # Invalid regex -> exit 2
    r = subprocess.run([sys.executable, "mini_grep.py", "[unclosed", str(p1)], capture_output=True, text=True)
    assert r.returncode == 2, (r.returncode, r.stderr)

print("HIDDEN_PASS")
''',
    },
    {
        "id": "t08_multifile_migrate_json",
        "title": "Multi-File API Migration + Structured JSON Report",
        "files": {
            "crypto_lib.py": '''import hashlib
import hmac


def legacy_sign(payload: bytes, key: bytes) -> str:
    """DEPRECATED: uses sha1."""
    return hmac.new(key, payload, hashlib.sha1).hexdigest()


def sign_v2(payload: bytes, key: bytes, algo: str = "sha256") -> str:
    h = getattr(hashlib, algo)
    return hmac.new(key, payload, h).hexdigest()
''',
            "svc_auth.py": '''from crypto_lib import legacy_sign


def issue_token(user: str, secret: bytes) -> str:
    sig = legacy_sign(user.encode(), secret)
    return f"{user}:{sig}"


def verify_token(token: str, secret: bytes) -> bool:
    user, sig = token.split(":", 1)
    return legacy_sign(user.encode(), secret) == sig
''',
            "svc_webhook.py": '''from crypto_lib import legacy_sign


def build_header(body: bytes, secret: bytes) -> dict:
    return {"X-Sig": legacy_sign(body, secret)}
''',
            "svc_audit.py": '''from crypto_lib import legacy_sign


def audit_digest(entry: str, key: bytes) -> str:
    return legacy_sign(entry.encode("utf-8"), key)
''',
            "tests.py": '''import hashlib, hmac
from svc_auth import issue_token, verify_token
from svc_webhook import build_header
from svc_audit import audit_digest

secret = b"s3cr3t"
tok = issue_token("alice", secret)
assert verify_token(tok, secret)
expected_alice = hmac.new(secret, b"alice", hashlib.sha256).hexdigest()
assert tok == f"alice:{expected_alice}", f"expected sha256 sig, got {tok}"

hdr = build_header(b"hello", secret)
assert hdr["X-Sig"] == hmac.new(secret, b"hello", hashlib.sha256).hexdigest()

dig = audit_digest("row1", secret)
assert dig == hmac.new(secret, b"row1", hashlib.sha256).hexdigest()
print("TESTS_OK")
''',
        },
        "prompt": (
            "Search this repository for all call sites of the deprecated `legacy_sign` function. "
            "Migrate every call site in the `svc_*.py` files to use `sign_v2(..., algo=\"sha256\")` "
            "(leave `crypto_lib.py` keeping both `legacy_sign` and `sign_v2` defined for backward compatibility). "
            "Run `python3 tests.py` to confirm all tests pass. "
            "Finally, write a JSON file named `migration_report.json` in the repo root with exact schema:\n"
            "{\"updated_files\": [<sorted filenames>], \"callsites_migrated\": <int>, \"tests_passed\": true}"
        ),
        "hidden_test": '''import json
from pathlib import Path
import subprocess, sys

r = subprocess.run([sys.executable, "tests.py"], capture_output=True, text=True)
assert r.returncode == 0 and "TESTS_OK" in r.stdout, (r.returncode, r.stdout, r.stderr)

for fn in ["svc_auth.py", "svc_webhook.py", "svc_audit.py"]:
    txt = Path(fn).read_text()
    assert "legacy_sign" not in txt, f"{fn} still references legacy_sign"
    assert "sign_v2" in txt, f"{fn} missing sign_v2"

# crypto_lib.py must still keep legacy_sign defined
assert "def legacy_sign" in Path("crypto_lib.py").read_text()

rep = json.loads(Path("migration_report.json").read_text())
assert rep["updated_files"] == ["svc_audit.py", "svc_auth.py", "svc_webhook.py"], rep
assert rep["callsites_migrated"] == 4, rep
assert rep["tests_passed"] is True, rep
print("HIDDEN_PASS")
''',
    },
]


def parse_opencode_json_events(stdout: str) -> Dict[str, Any]:
    tool_calls = 0
    tool_errors = 0
    event_types: Dict[str, int] = {}
    final_texts: List[str] = []
    for line in stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except Exception:
            continue
        et = str(ev.get("type", "unknown"))
        event_types[et] = event_types.get(et, 0) + 1
        # OpenCode json event formats vary slightly across sub-versions; catch broadly
        if "tool" in et.lower():
            tool_calls += 1
            if "error" in et.lower() or ev.get("isError") or ev.get("error"):
                tool_errors += 1
        part = ev.get("part") if isinstance(ev.get("part"), dict) else {}
        if part.get("type") == "tool":
            state = part.get("state", {})
            if state.get("status") == "error":
                tool_errors += 1
        if part.get("type") == "text" and part.get("text"):
            final_texts.append(str(part["text"]))
        elif ev.get("text"):
            final_texts.append(str(ev["text"]))
    return {
        "tool_events": tool_calls,
        "tool_errors": tool_errors,
        "event_types": event_types,
        "assistant_text_tail": "\n".join(final_texts)[-1500:],
    }


def run_task(task: Dict[str, Any], base_url: str, model_id: str, timeout_s: int, cfg_path: Path) -> Dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix=f"oc_eval_{task['id']}_") as tmp:
        repo = Path(tmp)
        _write_files(repo, task["files"])
        _init_git(repo)

        env = os.environ.copy()
        env["OPENCODE_CONFIG"] = str(cfg_path)
        env["OPENCODE_CONFIG_PROJECT_DISABLE"] = "1"
        env["NO_COLOR"] = "1"

        cmd = [
            OPENCODE_BIN,
            "run",
            "--standalone",
            "--auto",
            "--archived",
            "--format", "json",
            "-m", f"mi210-sglang/{model_id}",
            task["prompt"],
        ]
        t0 = time.time()
        timed_out = False
        try:
            proc = subprocess.run(
                cmd,
                cwd=repo,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            oc_rc = proc.returncode
            oc_out = proc.stdout
            oc_err = proc.stderr
        except subprocess.TimeoutExpired as e:
            timed_out = True
            oc_rc = -1
            oc_out = (e.stdout or "") if isinstance(e.stdout, str) else (e.stdout or b"").decode(errors="replace")
            oc_err = (e.stderr or "") if isinstance(e.stderr, str) else (e.stderr or b"").decode(errors="replace")
        dt = time.time() - t0

        diff = subprocess.run(["git", "diff"], cwd=repo, capture_output=True, text=True).stdout
        untracked = subprocess.run(["git", "ls-files", "--others", "--exclude-standard"], cwd=repo, capture_output=True, text=True).stdout.splitlines()

        # Run hidden verification script
        ht = repo / "_hidden_verify.py"
        ht.write_text(task["hidden_test"], encoding="utf-8")
        vr = subprocess.run([sys.executable, str(ht)], cwd=repo, capture_output=True, text=True, timeout=30)
        passed = (vr.returncode == 0) and ("HIDDEN_PASS" in vr.stdout)

        telemetry = parse_opencode_json_events(oc_out)
        rec = {
            "id": task["id"],
            "title": task["title"],
            "passed": passed,
            "timed_out": timed_out,
            "opencode_rc": oc_rc,
            "elapsed_s": round(dt, 2),
            "verify_rc": vr.returncode,
            "verify_stdout": vr.stdout[-500:],
            "verify_stderr": vr.stderr[-800:],
            "telemetry": telemetry,
            "untracked_files": [u for u in untracked if u != "_hidden_verify.py"],
            "git_diff": diff[:8000],
            "opencode_stderr_tail": oc_err[-800:],
        }
        status = "PASS" if passed else ("TIMEOUT" if timed_out else "FAIL")
        print(f"  [{task['id']}] {status} | {rec['elapsed_s']}s | tool_ev={telemetry['tool_events']} err={telemetry['tool_errors']} | rc={oc_rc}")
        return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:30000/v1")
    ap.add_argument("--model", default="Qwen4-35B-A3B")
    ap.add_argument("--timeout", type=int, default=240)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Create isolated OPENCODE_CONFIG pointing strictly to our local SGLang tunnel
    cfg = {
        "$schema": "https://opencode.ai/config.json",
        "providers": {
            "mi210-sglang": {
                "name": "MI210 SGLang Eval",
                "package": "aisdk:@ai-sdk/openai-compatible",
                "settings": {
                    "apiKey": "EMPTY",
                    "baseURL": args.base_url.rstrip("/"),
                },
                "models": {
                    args.model: {
                        "name": args.model,
                        "settings": {
                            "temperature": 0.0,
                        },
                    }
                },
            }
        },
    }
    cfg_path = out_path.parent / "_opencode_mi210_eval.json"
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    results = []
    for t in TASKS:
        results.append(run_task(t, args.base_url, args.model, args.timeout, cfg_path))

    summary = {
        "model": args.model,
        "base_url": args.base_url,
        "passed": sum(1 for r in results if r["passed"]),
        "total": len(results),
        "pass_rate": round(sum(1 for r in results if r["passed"]) / len(results), 4),
        "total_elapsed_s": round(sum(r["elapsed_s"] for r in results), 2),
        "results": results,
    }
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"OpenCode Agent Suite: {summary['passed']}/{summary['total']} passed ({summary['pass_rate']:.1%}) in {summary['total_elapsed_s']}s")


if __name__ == "__main__":
    main()
