# Looped Qwen3.8-27B on AMD ROCm

Serve [Looped Qwen3.8-27B](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B) (a
recurrent-depth adapter that runs the model's middle 16 layers several times per token) with
vLLM on a single **AMD Radeon AI PRO R9700** (gfx1201, RDNA4, 32 GiB), at about **47 tokens/s**
single-stream with four loop passes.

The upstream vLLM plugin runs at ~5 tokens/s on this card. This repository contains a patched copy
of the plugin and a launcher that close the gap:

| T=4 decode, one stream | tok/s |
| --- | --- |
| Upstream plugin, eager | 4.6-5.0 |
| + CUDA graphs | 10.1 |
| + fast low-rank adapter op (this repo) | 16.8 |
| + DFlash2 speculative decoding, k=7 | **47.3** (37-79 depending on the prompt) |
| *Reference: base model, no loops, no speculative decoding* | *31.9* |

How each step was found and measured: [docs/PERFORMANCE.md](docs/PERFORMANCE.md).

## What is in here

| Path | Contents |
| --- | --- |
| `serve.sh` | Docker launcher (CUDA graphs, DFlash2, Radiance MXFP4 kernels), all settings as env overrides |
| `scripts/download-models.sh` | Downloads the pinned base checkpoint, adapter and drafter; verifies checksums |
| `plugin/` | The Looped vLLM plugin with this repo's changes (see [plugin/CHANGES.md](plugin/CHANGES.md)) |
| `assets/qwen-fixed.jinja` | Chat template from the Sly Radiance image |
| `tools/bench_decode.py` | Streaming decode benchmark (median tok/s, DFlash acceptance) |
| `tools/bench_lowrank.py` | Correctness and timing of the fast low-rank op vs torch |
| `tools/kernel_trace_summary.py` | Per-step summary of a `rocprofv3` kernel trace |
| `tools/aime_eval.py` | Resumable boxed-answer maths eval for T=4 vs T=1 comparisons |

No model weights are included.

## Pinned configuration

| Component | Value |
| --- | --- |
| GPU | AMD Radeon AI PRO R9700, 32 GiB |
| Container | `ghcr.io/slybase/vllm-sly-radiance:1.15.3-rocm10.1` (ROCm 10.1, vLLM 0.34.0, PyTorch 2.13) |
| Base checkpoint | [`slybase/Swift-1.5-Qwen3.8-27B-heretic-MXFP4-GPTQ`](https://huggingface.co/slybase/Swift-1.5-Qwen3.8-27B-heretic-MXFP4-GPTQ) @ `3bb379dc` |
| Looped adapter | [`sliderforthewin/Looped-Qwen3.8-27B`](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B) @ `12176840`, `v3.1/ckpt_200` |
| Drafter | [`syvai/Qwen3.8-27B-DFlash2-W4A16`](https://huggingface.co/syvai/Qwen3.8-27B-DFlash2-W4A16) @ `4d30ec73` |
| Plugin base | [`jasontitus/loopedqwen`](https://github.com/jasontitus/loopedqwen) `v3.1.2` (`556e3e6c`), package version 0.3.1 |
| Defaults | T=4, DFlash2 k=7, FP8 KV cache, one sequence, 147,456-token context |

Note the base mismatch: the adapter was trained on `Qwen/Qwen3.8-27B`; this setup applies it to the
Swift-1.5 Heretic fine-tune in MXFP4, because that checkpoint has the fastest kernels on this card.
The plugin loads it without complaint, but output quality relative to the adapter's own benchmarks
is not established. See [Quality](#quality).

## Quick start

Requirements: Linux, Docker, ROCm-capable kernel driver exposing `/dev/kfd` and `/dev/dri`, the
`hf` CLI (`pip install -U huggingface_hub`), and about 25 GB of disk for the weights. Accept the
model licences on Hugging Face first.

```bash
./scripts/download-models.sh
./serve.sh
```

The first start compiles the model (about 5 minutes); later starts reuse `cache/`. The server
listens on `127.0.0.1:8000`:

```bash
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "looped-qwen38-27b-t4",
  "messages": [{"role": "user", "content": "What is 17 * 23?"}],
  "max_tokens": 512}'
```

Measure your own speed:

```bash
python3 tools/bench_decode.py --url http://127.0.0.1:8000 --model looped-qwen38-27b-t4 --reps 5
```

## Configuration

`serve.sh` reads these environment variables:

| Variable | Default | Meaning |
| --- | --- | --- |
| `PASSES` | `4` | Loop passes. `1` runs the unmodified base model through the same plugin (useful as a control). |
| `DFLASH` | `1` | DFlash2 speculative decoding. `0` disables it and the drafter download is not needed. |
| `DRAFT_K` | `7` | Draft tokens per step. |
| `MAXLEN` | `147456` | Maximum context. Lower it to free memory for other GPU work. |
| `GPU_MEM` | `0.97` | vLLM `--gpu-memory-utilization`. |
| `GRAPHS` | `1` | `0` = eager mode (debugging; ~2-3x slower). |
| `FASTLORA` | `1` | `0` = upstream torch matmuls for the adapter (slower, for comparison). |
| `AUX_PASS0` | `0` | `1` = drafter reads the pass-0 hidden state of layer 34 instead of the last pass. No measured gain. |
| `MAXSEQS` | `1` | Concurrent sequences. |
| `VISION` | `0` | `1` = image input. The 0.86 GiB vision encoder stays in CPU RAM and streams to the GPU when an image is encoded, so context still fits 147,456 tokens. Images are capped at ~1 MP (1,024 visual tokens), 4 per request. |
| `PREFIX_CACHE` | `0` when `PASSES>1`, else `1` | vLLM prefix caching. **Keep it off for looped mode**: a prefix-cache hit corrupts the extra passes' state and the model emits garbage or stops (see Limitations). |
| `THINKING` | `medium` | Default reasoning effort (`low`, `medium`, `xhigh`). Requests can override it with `chat_template_kwargs`. |
| `HOST`, `PORT`, `GPU` | `127.0.0.1`, `8000`, `0` | Bind address, port, GPU index. |
| `BASE_DIR`, `ADAPTER_DIR`, `DRAFT_DIR`, `CACHE_DIR` | under the repo | Model and cache locations. |
| `IMAGE` | pinned tag above | Container image. |

Each `PASSES` / `FASTLORA` / `AUX_PASS0` combination gets its own compile cache directory: vLLM
does not include plugin switches in its cache key, and a shared cache reuses a graph compiled for a
different setting without any warning.

## Quality

Speed work changed no outputs: greedy generations of the benchmark prompts are identical with
and without the fast low-rank op. Whether four loop passes make *this* checkpoint better than the
same checkpoint at `PASSES=1` has not been measured here. `PASSES=1` runs the unmodified base
model through the same plugin, so an A/B is one variable: `tools/aime_eval.py` runs any
boxed-integer maths set (for example AIME) against each server.

## Limitations

- Tested on one card model (R9700, gfx1201) with one image tag. Other RDNA4 / CDNA cards, image
  versions or checkpoints are untested; the Radiance kernels are specific to this image.
- Vision (`VISION=1`) works with the looped backbone, but the adapter was trained on text only; image understanding is untested beyond simple checks.
- Prefix caching is off in looped mode because it breaks generation on cache hits (reproduced with a repeated 29k-token prompt: correct answer once, then 2 tokens and stop). Every request re-reads its whole prompt, about 20 s for 29k tokens. The root cause is not yet found; a suspect is that the extra-pass layers reuse the layer numbers 24-39, which some of vLLM's per-layer state bookkeeping keys on.
- One sequence at a time. More concurrent sequences fit only with a shorter context.
- `RADIANCE_FUSED_NORM_QUANT` is off: its fused `(q, scale)` activations are not compatible with the
  adapter's LoRA wrapper.
- The stock drafter was trained on the plain model; acceptance on T=4 (2.4 tokens/step) is lower
  than on the plain model. A drafter trained on Looped outputs would help most.
- W4A8 execution is Radiance's fast path and is not bit-identical to the checkpoint's reference
  precision.

## Credits and licence

- Looped Qwen adapter and recurrent-depth method: the
  [Looped-Qwen3.8-27B](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B) authors.
- vLLM plugin: [jasontitus/loopedqwen](https://github.com/jasontitus/loopedqwen), MIT
  (`plugin/LICENSE`). This repo's changes to it are listed in `plugin/CHANGES.md`.
- Base checkpoint, Radiance image and DFlash2 integration: slybase. Drafter: syvai.

The repository's own files (launcher, scripts, tools, docs, and the plugin changes) are MIT
licensed; see `LICENSE`. Model weights are not included and remain under their own licences.
