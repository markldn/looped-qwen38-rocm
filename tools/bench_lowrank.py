#!/usr/bin/env python3
"""Correctness and CUDA-graph timing of looped_qwen38::lowrank_add vs plain torch matmuls.

Run inside the serving image (needs the GPU and Triton):
  docker run --rm --device=/dev/kfd --device=/dev/dri --group-add video --group-add render \
    -v "$PWD/plugin:/opt/p:ro" -v "$PWD/tools:/opt/t:ro" --entrypoint /opt/vllm/bin/python3 \
    ghcr.io/slybase/vllm-sly-radiance:1.15.3-rocm10.1 /opt/t/bench_lowrank.py
"""
import sys

import torch

sys.path.insert(0, "/opt/p")
from vllm_looped_qwen38.fastlora import _reference, lowrank  # noqa: E402


def gbench(fn, n=100):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(n):
            fn()
    g.replay()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record(); g.replay(); e1.record(); torch.cuda.synchronize()
    return e0.elapsed_time(e1) / n * 1000


torch.manual_seed(0)
dev = "cuda"
print(f"{'case':38s} {'torch us':>9s} {'triton us':>9s} {'max err':>9s}")
for M in (1, 8):
    for K, N in ((5120, 10240), (6144, 5120), (17408, 5120)):
        x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
        a = (torch.randn(K, 16, device=dev) * 0.02).bfloat16()
        b = (torch.randn(16, N, device=dev) * 0.02).bfloat16()
        src = torch.randn(M, N, device=dev, dtype=torch.bfloat16)
        err = (lowrank(x, a, b, src=src).float() - _reference(src, x, a, b).float()).abs().max().item()
        t_ref = gbench(lambda: _reference(src, x, a, b))
        t_new = gbench(lambda: lowrank(x, a, b, src=src))
        print(f"{f'LoRA bf16 r16 M={M} K={K} N={N}':38s} {t_ref:9.1f} {t_new:9.1f} {err:9.4f}")
    u = torch.randn(M, 5120, device=dev)
    A = torch.randn(5120, 128, device=dev) * 0.01
    B = torch.randn(128, 5120, device=dev) * 0.01
    err = (lowrank(u, A, B) - _reference(None, u, A, B)).abs().max().item()
    print(f"{f'mixer fp32 r128 M={M}':38s} {gbench(lambda: _reference(None, u, A, B)):9.1f} "
          f"{gbench(lambda: lowrank(u, A, B)):9.1f} {err:9.2e}")
