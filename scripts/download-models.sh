#!/usr/bin/env bash
# Download the pinned base checkpoint, Looped adapter and DFlash2 drafter, then verify checksums.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
BASE_DIR="${BASE_DIR:-$ROOT/models/base}"
ADAPTER_DIR="${ADAPTER_DIR:-$ROOT/models/adapter}"
DRAFT_DIR="${DRAFT_DIR:-$ROOT/models/draft}"

command -v hf >/dev/null || { echo 'Install huggingface_hub (pip install -U huggingface_hub) for the hf CLI first.' >&2; exit 2; }
mkdir -p "$BASE_DIR" "$ADAPTER_DIR" "$DRAFT_DIR"

hf download slybase/Swift-1.5-Qwen3.8-27B-heretic-MXFP4-GPTQ \
  --revision 3bb379dcbb1b5522ae28588df6292168f519df19 \
  --local-dir "$BASE_DIR"

hf download sliderforthewin/Looped-Qwen3.8-27B \
  v3.1/ckpt_200.safetensors v3.1/ckpt_200.json \
  --revision 121768407da1c98dc883dc5b2390cfaa06d234a3 \
  --local-dir "$ADAPTER_DIR"

if [[ "${SKIP_DRAFT:-0}" != 1 ]]; then
  hf download syvai/Qwen3.8-27B-DFlash2-W4A16 \
    --revision 4d30ec736ffc6b8688dc2ae2b502d9b48bdec279 \
    --local-dir "$DRAFT_DIR"
fi

# Checksums of the files the published numbers were measured with.
check() { [[ -f "$2" ]] || return 0; echo "$1  $2" | sha256sum -c -; }
check f2f8e31f596384ce7ce04aba43aac76d0215a3db48dd9e9393b0cf42fd1ec1f6 "$ADAPTER_DIR/v3.1/ckpt_200.safetensors"
check 01e3d0977358d94aa873de978c932cde40e03293b8e870198fc62dff068d61fb "$ADAPTER_DIR/v3.1/ckpt_200.json"
check ec26996e6a0745ab5edb857117220ce1e219ad524f71e6e149b703804947d8e7 "$DRAFT_DIR/model.safetensors"
