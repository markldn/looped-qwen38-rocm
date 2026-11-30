#!/usr/bin/env bash
# Serve Looped Qwen3.8-27B (T recurrent passes) on an AMD Radeon AI PRO R9700 (gfx1201)
# with the Sly Radiance vLLM image: MXFP4 W4A8 kernels, decode CUDA graphs, DFlash2 drafts,
# and this repo's patched plugin (fast low-rank adapter op).
#
# All settings are environment overrides; see README.md.
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="${BASE_DIR:-$ROOT/models/base}"
ADAPTER_DIR="${ADAPTER_DIR:-$ROOT/models/adapter}"
DRAFT_DIR="${DRAFT_DIR:-$ROOT/models/draft}"
CACHE_DIR="${CACHE_DIR:-$ROOT/cache}"
IMAGE="${IMAGE:-ghcr.io/slybase/vllm-sly-radiance:1.15.3-rocm10.1}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
MAXLEN="${MAXLEN:-147456}"
GPU_MEM="${GPU_MEM:-0.97}"
PASSES="${PASSES:-4}"            # 1 = plain base model through the plugin, 4 = adapter default
DFLASH="${DFLASH:-1}"            # 1 = DFlash2 speculative decoding (needs DRAFT_DIR)
DRAFT_K="${DRAFT_K:-7}"          # draft tokens per step
GRAPHS="${GRAPHS:-1}"            # 1 = FULL_DECODE_ONLY CUDA graphs, 0 = eager (debugging)
FASTLORA="${FASTLORA:-1}"        # 1 = Triton low-rank op, 0 = upstream torch matmuls
AUX_PASS0="${AUX_PASS0:-0}"      # 1 = drafter reads pass-0 core states (no measured gain)
MAXSEQS="${MAXSEQS:-1}"
PREFIX_CACHE="${PREFIX_CACHE:-$([[ "$PASSES" -gt 1 ]] && echo 0 || echo 1)}"  # prefix caching corrupts looped (T>1) state; see README
VISION="${VISION:-0}"            # 1 = image input; vision weights stay in CPU RAM (UVA), encoder runs on the GPU
THINKING="${THINKING:-medium}"    # default reasoning effort: low | medium | xhigh (requests can override)
SERVED_MODEL="${SERVED_MODEL:-looped-qwen38-27b-t${PASSES}}"
GPU="${GPU:-0}"

need=("$BASE_DIR/config.json")
if [[ "$PASSES" -gt 1 ]]; then need+=("$ADAPTER_DIR/v3.1/ckpt_200.safetensors" "$ADAPTER_DIR/v3.1/ckpt_200.json"); fi
if [[ "$DFLASH" == 1 ]]; then need+=("$DRAFT_DIR/config.json"); fi
for f in "${need[@]}"; do
  [[ -f "$f" ]] || { printf 'Required file not found: %s\nRun scripts/download-models.sh or set BASE_DIR / ADAPTER_DIR / DRAFT_DIR.\n' "$f" >&2; exit 2; }
done
mkdir -p "$ADAPTER_DIR" "$DRAFT_DIR"

perf="/sys/class/drm/card${GPU}/device/power_dpm_force_performance_level"
if [[ -r "$perf" ]] && [[ "$(cat "$perf")" == low ]]; then
  printf 'WARNING: %s is "low": decode will be ~10x slower. Set it to auto or high.\n' "$perf" >&2
fi

# vLLM keys its torch.compile cache on model and config, not on these plugin switches, so each
# switch combination gets its own compile cache. Sharing one silently reuses a graph built for another T.
TAG="t${PASSES}-fl${FASTLORA}-aux${AUX_PASS0}-v${VISION}"
mkdir -p "$CACHE_DIR/vllm-$TAG" "$CACHE_DIR"/{triton,aiter,tvm-ffi}

args=(--model /models/base --served-model-name "$SERVED_MODEL" --host "$HOST" --port "$PORT"
  --max-model-len "$MAXLEN" --gpu-memory-utilization "$GPU_MEM"
  --kv-cache-dtype fp8 --mamba-ssm-cache-dtype bfloat16 --attention-backend R4D_HYBRID
  --max-num-seqs "$MAXSEQS" --max-num-batched-tokens 2048
  $([[ "$PREFIX_CACHE" == 1 ]] && echo --enable-prefix-caching || echo --no-enable-prefix-caching)
  --enable-auto-tool-choice --tool-call-parser qwen3_xml --reasoning-parser qwen3
  --chat-template /opt/looped-assets/qwen-fixed.jinja
  --default-chat-template-kwargs "{\"reasoning_effort\":\"$THINKING\"}"
  --override-generation-config '{"temperature":1.0,"top_p":0.95,"top_k":20,"min_p":0.0,"presence_penalty":0.0}')
if [[ "$VISION" == 1 ]]; then
  # Images up to ~1 MP (1,024 visual tokens each); the 0.86 GiB vision tower lives in pinned host memory.
  args+=(--hf-overrides '{"architectures":["LoopedQwen3_5ForConditionalGeneration"]}'
    --limit-mm-per-prompt '{"image":{"count":4,"width":1024,"height":1024},"video":0}'
    --mm-processor-kwargs '{"size":{"longest_edge":1048576,"shortest_edge":65536}}'
    --cpu-offload-gb 1 --cpu-offload-params visual)
else
  args+=(--hf-overrides '{"architectures":["LoopedQwen3_5ForCausalLM"]}' --skip-mm-profiling
    --limit-mm-per-prompt.image 0 --limit-mm-per-prompt.video 0)
fi
if [[ "$GRAPHS" == 1 ]]; then args+=(--compilation-config.cudagraph_mode FULL_DECODE_ONLY); else args+=(--enforce-eager); fi
if [[ "$DFLASH" == 1 ]]; then
  args+=(--speculative-config.method dflash --speculative-config.model /models/draft
    --speculative-config.num_speculative_tokens "$DRAFT_K" --speculative-config.draft_sample_method greedy
    --speculative-config.attention_backend TRITON_ATTN)
fi

gid() { getent group "$1" | cut -d: -f3; }

exec docker run --rm --name "${CONTAINER_NAME:-looped-qwen38}" \
  --network host --ipc=host \
  --device=/dev/kfd --device=/dev/dri \
  --group-add "$(gid video)" --group-add "$(gid render)" \
  --security-opt seccomp=unconfined \
  -v "$BASE_DIR:/models/base:ro" \
  -v "$ADAPTER_DIR:/models/adapter:ro" \
  -v "$DRAFT_DIR:/models/draft:ro" \
  -v "$ROOT/plugin:/opt/looped-plugin-src:ro" \
  -v "$ROOT/assets:/opt/looped-assets:ro" \
  -v "$CACHE_DIR/vllm-$TAG:/root/.cache/vllm" \
  -v "$CACHE_DIR/triton:/root/.triton" \
  -v "$CACHE_DIR/aiter:/root/.aiter" \
  -v "$CACHE_DIR/aiter:/root/.cache/aiter" \
  -v "$CACHE_DIR/tvm-ffi:/root/.cache/tvm-ffi" \
  -e VLLM_PLUGINS=looped_qwen38 \
  -e VLLM_LOOPED_CKPT=/models/adapter/v3.1/ckpt_200.safetensors \
  -e VLLM_LOOPED_NUM_PASSES="$PASSES" \
  -e VLLM_LOOPED_FASTLORA="$FASTLORA" \
  -e VLLM_LOOPED_AUX_PASS0="$AUX_PASS0" \
  -e HIP_VISIBLE_DEVICES="$GPU" \
  -e GPU_MAX_HW_QUEUES=2 \
  -e RADIANCE_MXFP4=1 -e RADIANCE_MXFP4_W4A8=1 -e RADIANCE_MXFP4_W4A8_MIN_M=0 \
  -e RADIANCE_MXFP4_DECODE_MAX_M=128 -e RADIANCE_MXFP4_A_TILED_MIN_M=513 -e RADIANCE_MXFP4_WPERM=1 \
  -e RADIANCE_LMHEAD_INT4=1 -e RADIANCE_KV_GROUP_SIZE=8 \
  -e RADIANCE_EMBED_INT8=1 -e RADIANCE_EMBED_BITS=4 \
  -e RADIANCE_MXFP4_WIDE_MAX_M=192 -e RADIANCE_ADAPTIVE_WIDTH=perseq \
  --entrypoint /bin/bash "$IMAGE" -c '
    set -e
    cp -r /opt/looped-plugin-src /tmp/looped-plugin
    python -m pip install --quiet --no-deps --no-build-isolation /tmp/looped-plugin
    exec /opt/radiance_entrypoint.sh "$@"
  ' _ "${args[@]}"
