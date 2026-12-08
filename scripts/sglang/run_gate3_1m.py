import json, re, statistics, subprocess, threading, time, urllib.request
from transformers import AutoTokenizer

MODEL_PATH = "/mnt/qnap/llm-models/Qwen4-35B-A3B/local-Qwen4-35B-A3B-W8A8-INT8"
URL = "http://127.0.0.1:30000/v1/completions"
TARGET_PROMPT_TOKENS = 1048000
MAX_TOKENS = 128

class Telemetry:
    def __init__(self):
        self.stop = threading.Event()
        self.samples = []
        self.t = threading.Thread(target=self._run, daemon=True)
    def _once(self):
        out = subprocess.check_output(
            ["rocm-smi", "--showpower", "--showmaxpower", "--showclocks", "--showmeminfo", "vram", "--showtemp"],
            text=True, stderr=subprocess.DEVNULL
        )
        s = {"ts": time.time()}
        m = re.search(r"Average Graphics Package Power \(W\):\s*([0-9.]+)", out)
        if m: s["power_w"] = float(m.group(1))
        m = re.search(r"Max Graphics Package Power \(W\):\s*([0-9.]+)", out)
        if m: s["power_cap_w"] = float(m.group(1))
        m = re.search(r"sclk clock level:\s*\d+:\s*\((\d+)Mhz\)", out)
        if m: s["sclk_mhz"] = int(m.group(1))
        m = re.search(r"mclk clock level:\s*\d+:\s*\((\d+)Mhz\)", out)
        if m: s["mclk_mhz"] = int(m.group(1))
        m = re.search(r"VRAM Total Used Memory \(B\):\s*(\d+)", out)
        if m: s["vram_gib"] = int(m.group(1)) / (1024**3)
        m = re.search(r"Temperature \(Sensor junction\) \(C\):\s*([0-9.]+)", out)
        if m: s["junc_c"] = float(m.group(1))
        mem = {}
        with open("/proc/meminfo") as f:
            for line in f:
                k, v = line.split(":", 1)
                mem[k] = int(v.strip().split()[0])
        s["ram_used_gib"] = (mem["MemTotal"] - mem["MemAvailable"]) / (1024**2)
        return s
    def _run(self):
        while not self.stop.is_set():
            try: self.samples.append(self._once())
            except Exception: pass
            self.stop.wait(1.0)
    def start(self): self.t.start()
    def finish(self, first_ts=None):
        self.stop.set()
        self.t.join(timeout=3)
        def summarize(xs):
            if not xs: return {}
            pwrs = [x["power_w"] for x in xs if "power_w" in x]
            sclks = [x["sclk_mhz"] for x in xs if "sclk_mhz" in x]
            mclks = [x["mclk_mhz"] for x in xs if "mclk_mhz" in x]
            vrams = [x["vram_gib"] for x in xs if "vram_gib" in x]
            rams = [x["ram_used_gib"] for x in xs if "ram_used_gib" in x]
            temps = [x["junc_c"] for x in xs if "junc_c" in x]
            return {
                "n_samples": len(xs),
                "avg_power_w": round(sum(pwrs)/len(pwrs), 2) if pwrs else None,
                "max_power_w": round(max(pwrs), 2) if pwrs else None,
                "med_sclk_mhz": statistics.median(sclks) if sclks else None,
                "med_mclk_mhz": statistics.median(mclks) if mclks else None,
                "peak_vram_gib": round(max(vrams), 2) if vrams else None,
                "peak_ram_gib": round(max(rams), 2) if rams else None,
                "max_junc_c": round(max(temps), 1) if temps else None,
            }
        res = summarize(self.samples)
        if first_ts is not None:
            res["prefill_phase"] = summarize([x for x in self.samples if x["ts"] <= first_ts])
            res["decode_phase"] = summarize([x for x in self.samples if x["ts"] > first_ts])
        return res

print("Building exact 1,048,000-token dual-needle NIAH prompt...", flush=True)
tok = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
unit = (
    "SR-IOV is a PCIe standard for hardware virtualization. "
    "It allows one physical device to present multiple virtual functions, "
    "each with its own configuration space and BARs. "
)
unit_ids = tok.encode(unit, add_special_tokens=False)
needle_a = "\n[RECORD-520K] The secret PASSCODE-ALPHA is Q4MI210-520K-7391. Remember this exact code.\n"
needle_b = "\n[RECORD-965K] The secret PASSCODE-OMEGA is Q4MI210-965K-8842. Remember this exact code.\n"
question = (
    "\n\nQuestion: From the records above, state the exact PASSCODE-ALPHA and PASSCODE-OMEGA "
    "on the first line as ALPHA=... OMEGA=..., then write a detailed technical "
    "paragraph explaining how PCIe SR-IOV virtual functions and BARs work.\nAnswer: "
)
na_ids = tok.encode(needle_a, add_special_tokens=False)
nb_ids = tok.encode(needle_b, add_special_tokens=False)
q_ids = tok.encode(question, add_special_tokens=False)

filler_budget = TARGET_PROMPT_TOKENS - len(na_ids) - len(nb_ids) - len(q_ids)
n_part1 = int(filler_budget * 0.50)
n_part2 = int(filler_budget * 0.42)
n_part3 = filler_budget - n_part1 - n_part2

def make_filler(n_toks):
    reps = n_toks // len(unit_ids) + 1
    return (unit_ids * reps)[:n_toks]

prompt_ids = make_filler(n_part1) + na_ids + make_filler(n_part2) + nb_ids + make_filler(n_part3) + q_ids
prompt_text = tok.decode(prompt_ids, skip_special_tokens=True)
actual_toks = len(tok.encode(prompt_text, add_special_tokens=False))
print(f"Prompt ready: target={TARGET_PROMPT_TOKENS}, actual_tokens={actual_toks}, chars={len(prompt_text)}", flush=True)

payload = json.dumps({
    "model": "Qwen4-35B-A3B",
    "prompt": prompt_text,
    "max_tokens": MAX_TOKENS,
    "temperature": 0.0,
    "stream": True,
    "stream_options": {"include_usage": True},
}).encode("utf-8")

telem = Telemetry()
telem.start()
t0 = time.perf_counter()
req = urllib.request.Request(URL, data=payload, headers={"Content-Type": "application/json"})
first_t = None
first_wall = None
last_t = None
chunks_text = []
usage = None
token_events = 0

with urllib.request.urlopen(req, timeout=900) as resp:
    for raw in resp:
        line = raw.decode("utf-8", errors="replace").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        obj = json.loads(data)
        if obj.get("usage"):
            usage = obj["usage"]
        choices = obj.get("choices") or []
        if choices:
            txt = choices[0].get("text") or ""
            if txt:
                now = time.perf_counter()
                if first_t is None:
                    first_t = now
                    first_wall = time.time()
                    print(f"[TTFT reached] ttft={first_t - t0:.2f}s", flush=True)
                last_t = now
                chunks_text.append(txt)
                token_events += 1

t_end = time.perf_counter()
telem_summary = telem.finish(first_wall)
output_text = "".join(chunks_text)

pt = usage["prompt_tokens"] if usage else actual_toks
ct = usage["completion_tokens"] if usage else token_events
ttft_s = (first_t - t0) if first_t else (t_end - t0)
decode_span_s = (last_t - first_t) if (first_t and last_t and last_t > first_t) else 0.0
prefill_tok_s = pt / ttft_s if ttft_s > 0 else 0.0
decode_tok_s = (ct - 1) / decode_span_s if (decode_span_s > 0 and ct > 1) else 0.0
itl_ms = (decode_span_s / (ct - 1) * 1000.0) if (decode_span_s > 0 and ct > 1) else 0.0

alpha_hit = "Q4MI210-520K-7391" in output_text
omega_hit = "Q4MI210-965K-8842" in output_text

pwr = telem_summary.get("avg_power_w") or 0
ppwr = (telem_summary.get("prefill_phase") or {}).get("avg_power_w") or pwr
dpwr = (telem_summary.get("decode_phase") or {}).get("avg_power_w") or pwr

result = {
    "prompt_tokens": pt,
    "completion_tokens": ct,
    "ttft_s": round(ttft_s, 3),
    "decode_span_s": round(decode_span_s, 3),
    "total_s": round(t_end - t0, 3),
    "prefill_tok_s": round(prefill_tok_s, 1),
    "decode_tok_s": round(decode_tok_s, 2),
    "itl_ms": round(itl_ms, 3),
    "prefill_tok_j": round(prefill_tok_s / ppwr, 2) if ppwr else None,
    "decode_tok_j": round(decode_tok_s / dpwr, 3) if dpwr else None,
    "niah_alpha_520k_hit": alpha_hit,
    "niah_omega_965k_hit": omega_hit,
    "niah_all_pass": bool(alpha_hit and omega_hit),
    "output_text": output_text,
    "telemetry": telem_summary,
}
out_path = "/mnt/qnap/llm-resources/mi210-sglang-work/gate3_1m_200w.json"
with open(out_path, "w") as f:
    json.dump(result, f, indent=2)
print("=== GATE 3 1M RESULT ===", flush=True)
print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
