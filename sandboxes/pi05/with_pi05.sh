#!/usr/bin/env bash
set -euo pipefail
PI05_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export VIRTUAL_ENV="$PI05_ROOT/.venv"
export PATH="$VIRTUAL_ENV/bin:/opt/homebrew/opt/ffmpeg@8/bin:$PATH"
export DYLD_FALLBACK_LIBRARY_PATH="/opt/homebrew/opt/ffmpeg@8/lib${DYLD_FALLBACK_LIBRARY_PATH:+:$DYLD_FALLBACK_LIBRARY_PATH}"
export HF_HOME="$PI05_ROOT/.cache/huggingface"
export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONNOUSERSITE=1
unset PYTHONPATH
exec "$@"
