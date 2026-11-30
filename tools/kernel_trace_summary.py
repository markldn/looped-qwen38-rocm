#!/usr/bin/env python3
"""Summarise a rocprofv3 kernel trace (CSV) per decode step.

Usage: kernel_trace_summary.py kt_kernel_trace.csv [--last-seconds 30] [--step-kernel NAME] [--top 30]

Takes kernels in the last --last-seconds of the trace (the benchmark request), counts decode steps
as the number of launches of --step-kernel (a kernel that runs exactly once per forward step; the
vLLM sampler's `_gumbel_sample_kernel` works), then prints per-step calls, time and share per kernel.
See docs/PERFORMANCE.md for how the trace is captured.
"""
import argparse
import collections
import csv

ap = argparse.ArgumentParser()
ap.add_argument("trace")
ap.add_argument("--last-seconds", type=float, default=30.0)
ap.add_argument("--step-kernel", default="_gumbel_sample_kernel")
ap.add_argument("--top", type=int, default=30)
a = ap.parse_args()

rows = [(int(r["Start_Timestamp"]), int(r["End_Timestamp"]), r["Kernel_Name"])
        for r in csv.DictReader(open(a.trace))]
rows.sort()
end = rows[-1][1]
win = [r for r in rows if r[0] > end - a.last_seconds * 1e9]
tot, cnt = collections.Counter(), collections.Counter()
for s, e, n in win:
    tot[n] += e - s
    cnt[n] += 1
steps = max(1, sum(c for n, c in cnt.items() if a.step_kernel in n))
busy = sum(tot.values())
print(f"{steps} steps, GPU kernel time {busy / 1e6 / steps:.2f} ms/step, {len(win) / steps:.0f} kernels/step")
for n, t in tot.most_common(a.top):
    print(f"{cnt[n] / steps:8.1f}/step {t / 1e6 / steps:8.3f} ms {100 * t / busy:5.1f}%  "
          f"avg {t / cnt[n] / 1e3:7.1f} us  {n[:90]}")
