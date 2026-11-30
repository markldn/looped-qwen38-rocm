# Changes to the upstream plugin

Upstream: [jasontitus/loopedqwen](https://github.com/jasontitus/loopedqwen) tag `v3.1.2`
(commit `556e3e6c446a0323f672390d5ca05ad9ab2e3e84`), package `vllm_looped_qwen38` 0.3.1, MIT.
Everything not listed here is unchanged.

## New: `vllm_looped_qwen38/fastlora.py`

Split-K Triton implementation of `src + (x @ A) @ B` for decode-sized batches (up to 64 rows),
registered as the torch custom op `looped_qwen38::lowrank_add`. Accumulates in fp32; output dtype
follows `src`. Falls back to the torch expression for larger batches, non-power-of-two ranks, CPU
tensors, or when `VLLM_LOOPED_FASTLORA=0`. On gfx1201 it replaces 27-440 us hipBLASLt calls with
7-11 us kernels (see `docs/PERFORMANCE.md`).

## `vllm_looped_qwen38/layers.py`

- `SlicedLoRALinear.forward` (non-fp32 path): LoRA deltas go through `lowrank(...)` and are added
  into the base output in the same kernel.
- `PreFoldedCrossPassMixer`, `HCPreFoldedCrossPassMixer`, `PreFoldedWorkspaceEntry`,
  `HCPreFoldedWorkspaceEntry`: the low-rank delta `(u @ A) @ B` uses `lowrank(...)`.

The math is unchanged; the fp32 paths match to ~1e-7, the bf16 LoRA path to one bf16 ulp (it now
accumulates in fp32 instead of rounding `x @ A` to bf16 first).

## `vllm_looped_qwen38/modeling_looped_qwen3_5.py`

- `LoopedQwen3_5ForCausalLM.load_weights` routes tensors to `<proj>.base.*` once projections are
  wrapped in `SlicedLoRALinear`. The multimodal class loads the language model in several calls,
  and upstream failed on the second one (`no parameter named ...out_proj.weight_packed`).
- `LoopedQwen3_5Model.forward` returns `(hidden_states, aux_hidden_states)` when vLLM requests
  auxiliary layers, so EAGLE-3 / DFlash drafters work. Inside the recurrent core the most recent
  visit to a layer boundary is reported.
- `VLLM_LOOPED_AUX_PASS0=1` reports the pass-0 (unmodified model) state for core boundaries
  instead. Default off; no measured acceptance gain with the stock drafter.

These environment switches are read once at import. vLLM does not include them in its
torch.compile cache key: use a separate cache directory per setting (as `serve.sh` does) or
`VLLM_DISABLE_COMPILE_CACHE=1`.
