# Performance notes

How Looped Qwen3.8-27B T=4 went from ~5 to ~47 generated tokens/s on one Radeon AI PRO R9700,
and how to reproduce the measurements.

## Measurement protocol

All decode numbers below use `tools/bench_decode.py`: one stream, 16,384-token `--max-model-len`,
five short prompts (explanation, code, story, history, networking), 256 forced output tokens
(`ignore_eos`), temperature 0, thinking disabled. "Decode tok/s" is `(tokens - 1) / time after the
first token`; the reported figure is the median over the five prompts. GPU: R9700 32 GiB (gfx1201),
`power_dpm_force_performance_level=high`, no other GPU work.

| Configuration | Decode tok/s |
| --- | --- |
| Base model, no plugin, CUDA graphs, no speculative decoding | 31.9 |
| T=4, upstream plugin, eager | 4.6-5.0 |
| T=4, upstream plugin, CUDA graphs | 10.1 |
| T=4, CUDA graphs, fast low-rank op (this repo) | 16.8 |
| T=4, CUDA graphs, fast low-rank op, DFlash2 k=7 | **47.3** (37-79 by prompt; 2.4 accepted drafts/step) |

For scale: the plain Sly checkpoint with DFlash2 k=7 is documented at ~154 tok/s single-stream
(Sly's own benchmark suite, a different protocol).

## What a loop costs

T=4 does not cost 4x. The adapter re-runs only the 16-layer core (layers 24-39) three more
times, so a decode step reads about 64 + 3 x 16 = 112 layers of weights instead of 64: roughly
1.75x the base model's memory traffic. With the base at 31.3 ms/token that predicts ~55 ms
(~18 tok/s) for T=4 before speculative decoding. The fixed plugin measures 59.6 ms (16.8 tok/s);
the difference is the adapter's own work (mixers, workspace entries, LoRAs, LoopCD).

## Findings, in order of impact

### 1. GPU performance level (10x)

With `/sys/class/drm/card0/device/power_dpm_force_performance_level` set to `low`, the R9700 ran
the decode at 482 MHz core / 96 MHz memory / 35 W while reporting 100 % utilisation. The base
model then decodes at 3.2 tok/s instead of 31.9. Nothing errors; numbers just look plausibly
slow. `serve.sh` warns when the level is `low`. Check it before benchmarking anything.

### 2. CUDA graphs (2x)

The upstream launcher used `--enforce-eager`. A T=4 step launches ~7,600 kernels; in eager mode
the CPU launch cost dominates (4.6 tok/s eager vs 10.1 with `FULL_DECODE_ONLY` graphs). The
plugin's pre-folded adapter buffers were already graph-safe; graphs just had to be turned on.

### 3. Skinny adapter GEMMs (1.7x)

A `rocprofv3` kernel trace of one T=4 step (eager, 113 ms of GPU kernel time per step) showed:

| Kernel | Calls/step | ms/step | What |
| --- | --- | --- | --- |
| hipBLASLt bf16 `MT16x16x32` | 350 | 24.0 (68 us each) | rank-16 LoRA products in the extra passes and coda |
| hipBLASLt fp32 `MT64x64x16` | 102 | 18.7 (183 us each) | rank-128 cross-pass mixers (48 x 2) and workspace entries (3 x 2) |
| Radiance MXFP4 decode GEMMs | ~525 | 44 | the actual weight-streaming work |

hipBLASLt picks large-matrix tiles for `[1 x 5120] @ [5120 x 16]` and `[1 x 5120] @ [5120 x 128]`,
so a call that moves 160 KB-2.6 MB runs on a handful of workgroups at 2-15 GB/s. The ~43 ms/step
spent there is almost exactly the gap between the measured 99 ms and the ~55 ms the weights need.

`plugin/vllm_looped_qwen38/fastlora.py` replaces those products with a two-kernel split-K Triton
op (`looped_qwen38::lowrank_add`): stage 1 computes `x @ A` as K-chunk partials across ~20-70
programs, stage 2 reduces the partials, multiplies by `B` and adds into the destination. It is
registered as a torch custom op, so `torch.compile` and CUDA graphs see one opaque node.
CUDA-graph timings (`tools/bench_lowrank.py`, M=1):

| Product | torch | Triton |
| --- | --- | --- |
| LoRA bf16, rank 16 | 26-36 us | 6.5-7 us |
| Mixer fp32, rank 128 | 111 us | 10.8 us |

Errors are one bf16 ulp for the LoRA path (fp32 accumulation) and ~1e-7 for fp32. Greedy outputs
of the benchmark prompts were unchanged. Batches above 64 rows (prefill) fall back to torch.

### 4. DFlash2 speculative decoding (2.8x)

The plugin exposes the target hidden states DFlash needs (layers 6, 20, 34, 48, 62). With the
stock `syvai/Qwen3.8-27B-DFlash2-W4A16` drafter (trained on the plain model), T=4 accepts 2.4
drafted tokens per verify step on average (3.4 tokens per step including the bonus token). The
plain model does better with the same drafter: its 154 vs 32 tok/s implies roughly 4-5 tokens per step. Layer 34 sits
inside the looped core, so the plugin can hand the drafter either the last pass (default) or
pass 0, the unmodified model (`AUX_PASS0=1`). Measured: 47.3 vs 48.2 tok/s, 2.4 vs 2.3 accepted:
no difference, so the default stays.

A drafter trained on Looped T=4 outputs would be the next large step.

## Things that did not matter or did not work

- `RADIANCE_FUSED_NORM_QUANT=1` hands W4A8 GEMMs a `(q, scale)` tuple, which the LoRA wrapper
  cannot consume, so it stays off for this model. Its effect on the base path is a few percent.
- The torch profiler in this image records CPU events only (no GPU activity on ROCm here).
- `rocprofv3 --pid` attach fails inside the container (no ptrace capability).

## Capturing a kernel trace

Wrap the image entrypoint in `rocprofv3` and stop vLLM with SIGINT, not `docker stop`. A SIGTERM
reaches `rocprofv3` first; it finalises with no data while the engine process is killed.

```bash
# start: same as serve.sh, but eager and wrapped
docker run ... --entrypoint /bin/bash "$IMAGE" -c \
  'exec rocprofv3 --kernel-trace --output-format csv -d /prof -o kt -- /opt/radiance_entrypoint.sh "$@"' _ <vllm args> --enforce-eager
# run one request (e.g. tools/bench_decode.py --reps 1 --max-tokens 64), then:
docker exec <container> kill -INT 1      # vLLM shuts down cleanly and every process writes its trace
python3 tools/kernel_trace_summary.py prof/kt_kernel_trace.csv --last-seconds 30
```

## torch.compile cache pitfall

vLLM keys its compile cache on the model and vLLM config, not on plugin environment switches
(`VLLM_LOOPED_NUM_PASSES`, `VLLM_LOOPED_FASTLORA`, `VLLM_LOOPED_AUX_PASS0`). Changing one of them
against a warm cache silently reuses the graph compiled for the old value. `serve.sh` therefore
uses one cache directory per switch combination. When experimenting by hand, set
`VLLM_DISABLE_COMPILE_CACHE=1`.
