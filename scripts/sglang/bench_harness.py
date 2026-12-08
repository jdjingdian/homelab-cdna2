#!/usr/bin/env python3
"""Standardized SGLang benchmark + 1Hz rocm-smi telemetry harness (160W MI210)."""
import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from transformers import AutoTokenizer

TOKENIZER_PATH = "/mnt/qnap/llm-models/Qwen4-35B-A3B/local-Qwen4-35B-A3B-W8A8-INT8"
BASE_UNIT = (
    "SR-IOV is a PCIe standard for hardware virtualization. "
    "It allows one physical device to present multiple virtual functions, "
    "each with its own configuration space and BARs. "
) * 20


class TelemetrySampler:
    def __init__(self, interval=1.0):
        self.interval = interval
        self.stop_evt = threading.Event()
        self.samples = []
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _sample_once(self):
        out = subprocess.check_output(
            [
                "rocm-smi",
                "--showpower",
                "--showmaxpower",
                "--showclocks",
                "--showmeminfo",
                "vram",
                "--showuse",
                "--showtemp",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        s = {"ts": time.time()}
        m = re.search(r"Average Graphics Package Power \(W\):\s*([0-9.]+)", out)
        if m:
            s["power_w"] = float(m.group(1))
        m = re.search(r"Max Graphics Package Power \(W\):\s*([0-9.]+)", out)
        if m:
            s["power_cap_w"] = float(m.group(1))
        m = re.search(r"sclk clock level:\s*\d+:\s*\((\d+)Mhz\)", out)
        if m:
            s["sclk_mhz"] = int(m.group(1))
        m = re.search(r"mclk clock level:\s*\d+:\s*\((\d+)Mhz\)", out)
        if m:
            s["mclk_mhz"] = int(m.group(1))
        m = re.search(r"VRAM Total Used Memory \(B\):\s*(\d+)", out)
        if m:
            s["vram_used_gib"] = int(m.group(1)) / (1024**3)
        m = re.search(r"GPU use \(%\):\s*(\d+)", out)
        if m:
            s["gpu_use_pct"] = int(m.group(1))
        m = re.search(r"Temperature \(Sensor junction\) \(C\):\s*([0-9.]+)", out)
        if m:
            s["temp_junc_c"] = float(m.group(1))
        # Host RAM used
        try:
            with open("/proc/meminfo") as f:
                mi = {}
                for line in f:
                    k, v = line.split(":", 1)
                    mi[k.strip()] = int(v.strip().split()[0])
                s["ram_used_gib"] = (mi["MemTotal"] - mi["MemAvailable"]) / (1024**2)
        except Exception:
            pass
        return s

    def _run(self):
        while not self.stop_evt.is_set():
            try:
                self.samples.append(self._sample_once())
            except Exception:
                pass
            self.stop_evt.wait(self.interval)

    def start(self):
        self.samples = []
        self.stop_evt.clear()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def stop(self, split_ts=None):
        self.stop_evt.set()
        self.thread.join(timeout=3.0)
        out = self.summarize(self.samples)
        if split_ts is not None:
            pre = [x for x in self.samples if x["ts"] < split_ts]
            dec = [x for x in self.samples if x["ts"] >= split_ts]
            if pre:
                out["prefill_phase"] = self.summarize(pre)
            if dec:
                out["decode_phase"] = self.summarize(dec)
        return out

    def summarize(self, samples=None):
        samples = self.samples if samples is None else samples
        if not samples:
            return {}
        def med(key):
            vals = [x[key] for x in samples if key in x]
            return round(statistics.median(vals), 2) if vals else None
        def avg(key):
            vals = [x[key] for x in samples if key in x]
            return round(statistics.mean(vals), 2) if vals else None
        def mx(key):
            vals = [x[key] for x in samples if key in x]
            return round(max(vals), 2) if vals else None
        return {
            "n_samples": len(self.samples),
            "power_cap_w": med("power_cap_w"),
            "avg_power_w": avg("power_w"),
            "max_power_w": mx("power_w"),
            "med_sclk_mhz": med("sclk_mhz"),
            "med_mclk_mhz": med("mclk_mhz"),
            "peak_vram_gib": mx("vram_used_gib"),
            "peak_ram_gib": mx("ram_used_gib"),
            "max_junc_c": mx("temp_junc_c"),
        }


def build_exact_prompt_ids(tok, target_tokens, run_tag):
    prefix_ids = tok.encode(f"Run-{run_tag}: ", add_special_tokens=False)
    unit_ids = tok.encode(BASE_UNIT, add_special_tokens=False)
    need = target_tokens - len(prefix_ids)
    reps = (need // len(unit_ids)) + 1
    ids = prefix_ids + (unit_ids * reps)[:need]
    assert len(ids) == target_tokens, f"{len(ids)} != {target_tokens}"
    return ids


def send_one(url, model, prompt_ids, max_tokens, timeout=3600):
    body = {
        "model": model,
        "prompt": prompt_ids,
        "max_tokens": max_tokens,
        "temperature": 0,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        f"{url}/v1/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    first = None
    first_wall = None
    last_tok_t = None
    usage = None
    chunks = 0
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for line in r:
            if line.startswith(b"data: "):
                s = line[6:].strip()
                if s == b"[DONE]":
                    break
                d = json.loads(s)
                if d.get("choices") and d["choices"][0].get("text") is not None:
                    now = time.perf_counter()
                    if first is None:
                        first = now
                        first_wall = time.time()
                    last_tok_t = now
                    chunks += 1
                if d.get("usage"):
                    usage = d["usage"]
    t1 = time.perf_counter()
    pt = usage["prompt_tokens"] if usage else len(prompt_ids)
    ct = usage["completion_tokens"] if usage else chunks
    ttft = (first - t0) if first else (t1 - t0)
    decode_span = (last_tok_t - first) if (first and last_tok_t and last_tok_t > first) else (t1 - first if first and t1 > first else 0.0)
    prefill_tps = pt / ttft if ttft > 0 else 0.0
    decode_tps_itl = ((ct - 1) / decode_span) if (ct > 1 and decode_span > 0) else 0.0
    decode_tps_all = (ct / decode_span) if (ct > 0 and decode_span > 0) else 0.0
    itl_ms = (decode_span / (ct - 1) * 1000.0) if (ct > 1 and decode_span > 0) else 0.0
    return {
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "ttft_s": round(ttft, 4),
        "total_s": round(t1 - t0, 4),
        "decode_span_s": round(decode_span, 4),
        "prefill_tok_s": round(prefill_tps, 1),
        "decode_tok_s": round(decode_tps_itl, 2),
        "decode_tok_s_vllm_formula": round(decode_tps_all, 2),
        "itl_ms": round(itl_ms, 3),
        "first_wall": first_wall,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:30000")
    ap.add_argument("--model", default="Qwen4-35B-A3B")
    ap.add_argument("--prompt-tokens", type=int, default=262144)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(TOKENIZER_PATH, trust_remote_code=True)
    # Warmup
    for w in range(args.warmup):
        pids = build_exact_prompt_ids(tok, min(args.prompt_tokens, 32768) if args.prompt_tokens > 65536 else args.prompt_tokens, f"warmup-{w}-{time.time_ns()}")
        r = send_one(args.url, args.model, pids, min(args.max_tokens, 8))
        print(f"[warmup {w+1}] pt={r['prompt_tokens']} ct={r['completion_tokens']} ttft={r['ttft_s']}s prefill={r['prefill_tok_s']} decode={r['decode_tok_s']}", flush=True)

    results = []
    for run in range(1, args.runs + 1):
        sampler = TelemetrySampler(interval=0.5)
        sampler.start()
        t_batch0 = time.perf_counter()
        if args.concurrency == 1:
            pids = build_exact_prompt_ids(tok, args.prompt_tokens, f"run{run}-{time.time_ns()}")
            res = send_one(args.url, args.model, pids, args.max_tokens)
            per_req = [res]
        else:
            prompts = [
                build_exact_prompt_ids(tok, args.prompt_tokens, f"run{run}-c{c}-{time.time_ns()}")
                for c in range(args.concurrency)
            ]
            with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
                futs = [ex.submit(send_one, args.url, args.model, p, args.max_tokens) for p in prompts]
                per_req = [f.result() for f in futs]
        t_batch1 = time.perf_counter()
        split_ts = per_req[0].get("first_wall") if args.concurrency == 1 else None
        telem = sampler.stop(split_ts=split_ts)

        wall_s = t_batch1 - t_batch0
        pre_pwr = (telem.get("prefill_phase") or {}).get("avg_power_w") or telem.get("avg_power_w") or 160.0
        dec_pwr = (telem.get("decode_phase") or {}).get("avg_power_w") or telem.get("avg_power_w") or 160.0
        if args.concurrency == 1:
            r0 = per_req[0]
            prefill_tok_j = round(r0["prefill_tok_s"] / pre_pwr, 2) if pre_pwr > 0 else None
            decode_tok_j = round(r0["decode_tok_s"] / dec_pwr, 3) if dec_pwr > 0 else None
            rec = {
                "run": run,
                **r0,
                "prefill_tok_j": prefill_tok_j,
                "decode_tok_j": decode_tok_j,
                "telemetry": telem,
            }
            print(
                f"[run {run}] pt={r0['prompt_tokens']} ct={r0['completion_tokens']} "
                f"ttft={r0['ttft_s']}s prefill={r0['prefill_tok_s']} tok/s ({prefill_tok_j} tok/J) "
                f"decode={r0['decode_tok_s']} tok/s (itl={r0['itl_ms']}ms, {decode_tok_j} tok/J) "
                f"pwr={telem.get('avg_power_w')}W/{telem.get('power_cap_w')}W "
                f"sclk={telem.get('med_sclk_mhz')}MHz mclk={telem.get('med_mclk_mhz')}MHz "
                f"vram={telem.get('peak_vram_gib')}GiB ram={telem.get('peak_ram_gib')}GiB",
                flush=True,
            )
        else:
            sum_dec = sum(x["decode_tok_s"] for x in per_req)
            med_itl = statistics.median(x["itl_ms"] for x in per_req)
            med_ttft = statistics.median(x["ttft_s"] for x in per_req)
            tot_pt = sum(x["prompt_tokens"] for x in per_req)
            tot_ct = sum(x["completion_tokens"] for x in per_req)
            rec = {
                "run": run,
                "concurrency": args.concurrency,
                "wall_s": round(wall_s, 3),
                "total_prompt_tokens": tot_pt,
                "total_completion_tokens": tot_ct,
                "agg_decode_tok_s": round(sum_dec, 2),
                "med_tpot_ms": round(med_itl, 3),
                "med_ttft_s": round(med_ttft, 3),
                "per_req": per_req,
                "telemetry": telem,
            }
            print(
                f"[run {run} c={args.concurrency}] wall={wall_s:.2f}s agg_decode={sum_dec:.2f} tok/s "
                f"med_tpot={med_itl:.2f}ms med_ttft={med_ttft:.2f}s "
                f"pwr={telem.get('avg_power_w')}W vram={telem.get('peak_vram_gib')}GiB",
                flush=True,
            )
        results.append(rec)

    summary = {"args": vars(args), "runs": results}
    if args.concurrency == 1:
        ps = [r["prefill_tok_s"] for r in results]
        ds = [r["decode_tok_s"] for r in results]
        ttfts = [r["ttft_s"] for r in results]
        itls = [r["itl_ms"] for r in results]
        pwrs = [r["telemetry"].get("avg_power_w", 0) for r in results]
        mp, md = statistics.median(ps), statistics.median(ds)
        summary["median"] = {
            "prefill_tok_s": round(mp, 1),
            "prefill_spread_pct": round((max(ps) - min(ps)) / mp * 100, 2) if mp else 0,
            "ttft_s": round(statistics.median(ttfts), 4),
            "decode_tok_s": round(md, 2),
            "decode_spread_pct": round((max(ds) - min(ds)) / md * 100, 2) if md else 0,
            "itl_ms": round(statistics.median(itls), 3),
            "avg_power_w": round(statistics.median(pwrs), 2),
            "prefill_tok_j": round(mp / statistics.median(pwrs), 2) if statistics.median(pwrs) else None,
            "decode_tok_j": round(md / statistics.median(pwrs), 3) if statistics.median(pwrs) else None,
            "peak_vram_gib": max(r["telemetry"].get("peak_vram_gib", 0) for r in results),
            "peak_ram_gib": max(r["telemetry"].get("peak_ram_gib", 0) for r in results),
        }
        print("=== SUMMARY ===", json.dumps(summary["median"], indent=2), flush=True)
    else:
        ad = [r["agg_decode_tok_s"] for r in results]
        summary["median"] = {
            "agg_decode_tok_s": round(statistics.median(ad), 2),
            "med_tpot_ms": round(statistics.median(r["med_tpot_ms"] for r in results), 3),
            "avg_power_w": round(statistics.median(r["telemetry"].get("avg_power_w", 0) for r in results), 2),
            "peak_vram_gib": max(r["telemetry"].get("peak_vram_gib", 0) for r in results),
        }
        print("=== SUMMARY ===", json.dumps(summary["median"], indent=2), flush=True)

    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
