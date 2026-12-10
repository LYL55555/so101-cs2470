#!/usr/bin/env bash
# Scope the optional FFmpeg 8 runtime to VLA commands, without global linking.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export VIRTUAL_ENV="$ROOT/.venv-vla"
export PATH="$VIRTUAL_ENV/bin:/opt/homebrew/opt/ffmpeg@8/bin:$PATH"
export DYLD_FALLBACK_LIBRARY_PATH="/opt/homebrew/opt/ffmpeg@8/lib${DYLD_FALLBACK_LIBRARY_PATH:+:$DYLD_FALLBACK_LIBRARY_PATH}"
export HF_HOME="$ROOT/models/huggingface"
exec "$@"
