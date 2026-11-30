#!/usr/bin/env python3
"""Streaming decode benchmark for an OpenAI-compatible vLLM endpoint.

Usage: bench_decode.py [--url http://127.0.0.1:8000] [--model NAME] [--reps 3] [--max-tokens 256]
Reports per rep: TTFT, decode tok/s after the first token (from server usage counts), wall tok/s.
Also reads vLLM /metrics spec-decode counters (acceptance) when present. Prints the median decode rate.
"""
import argparse, json, statistics, time, urllib.request

PROMPTS = [
    "Write a detailed explanation of how a refrigerator works, step by step.",
    "Write a Python function that parses a CSV file and returns per-column statistics, with docstrings.",
    "Tell a long story about a lighthouse keeper who finds a message in a bottle.",
    "Explain the causes of the French Revolution in depth.",
    "Describe how TCP congestion control works, including slow start and fast recovery.",
]

def metrics(url):
    try:
        txt = urllib.request.urlopen(url + "/metrics", timeout=5).read().decode()
    except Exception:
        return {}
    out = {}
    for line in txt.splitlines():
        if line.startswith("vllm:spec_decode_num_") and "_total{" in line:
            k, v = line.rsplit(" ", 1)
            k = k.split("{")[0].removesuffix("_total")
            out[k] = out.get(k, 0) + float(v)
    return out

def run(url, model, prompt, max_tokens):
    body = json.dumps({"model": model, "stream": True, "max_tokens": max_tokens, "temperature": 0,
                       "ignore_eos": True, "stream_options": {"include_usage": True},
                       "chat_template_kwargs": {"enable_thinking": False},
                       "messages": [{"role": "user", "content": prompt}]}).encode()
    req = urllib.request.Request(url + "/v1/chat/completions", body, {"Content-Type": "application/json"})
    t0 = time.time(); first = None; usage = None; text = []
    with urllib.request.urlopen(req, timeout=1800) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            d = json.loads(line[5:])
            if d.get("usage"):
                usage = d["usage"]
            for c in d.get("choices", []):
                delta = c.get("delta", {})
                piece = (delta.get("content") or "") + (delta.get("reasoning_content") or delta.get("reasoning") or "")
                if piece:
                    if first is None:
                        first = time.time()
                    text.append(piece)
    t1 = time.time()
    n = usage["completion_tokens"] if usage else None
    dec = (n - 1) / (t1 - first) if n and first and t1 > first else None
    return {"ttft_s": round(first - t0, 3) if first else None, "completion_tokens": n,
            "decode_tps": round(dec, 2) if dec else None, "wall_tps": round(n / (t1 - t0), 2) if n else None,
            "head": "".join(text)[:80]}

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:8000")
ap.add_argument("--model", default="looped-qwen38-27b-t4")
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--max-tokens", type=int, default=256)
a = ap.parse_args()
run(a.url, a.model, "Say hi.", 8)  # warmup
m0 = metrics(a.url); rates = []
for i in range(a.reps):
    res = run(a.url, a.model, PROMPTS[i % len(PROMPTS)], a.max_tokens)
    print(json.dumps(res), flush=True)
    if res["decode_tps"]:
        rates.append(res["decode_tps"])
m1 = metrics(a.url)
d = {k: m1[k] - m0.get(k, 0) for k in m1}
if d.get("vllm:spec_decode_num_drafts"):
    print(json.dumps({"accepted_per_draft": round(d.get("vllm:spec_decode_num_accepted_tokens", 0) / d["vllm:spec_decode_num_drafts"], 2)}))
print(json.dumps({"median_decode_tps": statistics.median(rates) if rates else None}))
