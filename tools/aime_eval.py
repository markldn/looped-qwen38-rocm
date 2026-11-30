#!/usr/bin/env python3
"""Run a boxed-integer maths set (e.g. AIME) against an OpenAI-compatible endpoint, resumable.

Usage: aime_eval.py --url http://127.0.0.1:8000 --model NAME --data aime25.json --out run.jsonl
       [--max-tokens 30000] [--temperature 0.6] [--top-p 0.95] [--top-k 20] [--seed 1234] [--limit N]
data: JSON list of {"q": question, "a": "integer answer"}.
Writes one JSON line per problem (skips problems already in --out), prints a running score.
Grade: last \\boxed{...} in the final content (falls back to reasoning text), integer compare.
"""
import argparse, json, os, re, time, urllib.request

SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."

def boxed(text):
    if not text:
        return None
    hits = []
    i = 0
    while True:
        j = text.find("\\boxed{", i)
        if j < 0:
            break
        k = j + 7; depth = 1
        while k < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[k], 0); k += 1
        hits.append(text[j + 7:k - 1]); i = k
    if not hits:
        return None
    s = re.sub(r"[^0-9\-]", "", hits[-1].replace("\\!", "").replace(",", ""))
    try:
        return int(s)
    except ValueError:
        return None

ap = argparse.ArgumentParser()
ap.add_argument("--url", required=True); ap.add_argument("--model", required=True)
ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--max-tokens", type=int, default=30000); ap.add_argument("--temperature", type=float, default=0.6)
ap.add_argument("--top-p", type=float, default=0.95); ap.add_argument("--top-k", type=int, default=20)
ap.add_argument("--seed", type=int, default=1234); ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()

data = json.load(open(a.data))
if a.limit:
    data = data[:a.limit]
done = {}
if os.path.exists(a.out):
    for line in open(a.out):
        r = json.loads(line); done[r["idx"]] = r
for idx, item in enumerate(data):
    if idx in done:
        continue
    body = {"model": a.model, "max_tokens": a.max_tokens, "temperature": a.temperature, "top_p": a.top_p,
            "top_k": a.top_k, "seed": a.seed + idx,
            "messages": [{"role": "user", "content": item["q"] + SUFFIX}]}
    req = urllib.request.Request(a.url + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.time()
    try:
        resp = json.load(urllib.request.urlopen(req, timeout=7200))
        msg = resp["choices"][0]["message"]; fin = resp["choices"][0]["finish_reason"]
        content = msg.get("content") or ""; reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        ntok = resp["usage"]["completion_tokens"]; err = None
    except Exception as e:  # keep going; record the failure
        content = reasoning = ""; fin = "error"; ntok = 0; err = repr(e)
    pred = boxed(content)
    if pred is None:
        pred = boxed(reasoning)
    ok = pred is not None and pred == int(item["a"])
    r = {"idx": idx, "answer": int(item["a"]), "pred": pred, "correct": ok, "finish": fin,
         "completion_tokens": ntok, "seconds": round(time.time() - t0, 1), "error": err,
         "content_tail": content[-400:]}
    with open(a.out, "a") as f:
        f.write(json.dumps(r) + "\n")
    done[idx] = r
    n = len(done); c = sum(x["correct"] for x in done.values())
    print(f"[{n}/{len(data)}] #{idx} pred={pred} ans={item['a']} {'OK ' if ok else 'BAD'} "
          f"{ntok} tok {r['seconds']}s  score {c}/{n}", flush=True)
c = sum(x["correct"] for x in done.values())
print(json.dumps({"score": c, "n": len(done), "tokens": sum(x["completion_tokens"] for x in done.values())}))
