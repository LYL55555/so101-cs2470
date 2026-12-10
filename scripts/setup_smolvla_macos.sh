#!/usr/bin/env bash
# Separate from setup_macos.sh: never change the robot-control .venv or source checkout.
set -euo pipefail
if [[ $# -gt 1 || ( $# -eq 1 && "$1" != '--skip-model-download' ) ]]; then
    echo 'Usage: bash scripts/setup_smolvla_macos.sh [--skip-model-download]' >&2
    exit 2
fi
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
[[ "$(uname -s)" == Darwin && "$(uname -m)" == arm64 ]] || { echo 'Requires Apple Silicon macOS' >&2; exit 1; }
PIN="$(tr -d '[:space:]' < upstream_commit.txt)"
[[ "$(git -C hiwonder-SoArm-101 rev-parse HEAD)" == "$PIN" ]] || { echo 'Hiwonder checkout differs from upstream_commit.txt; inspect before proceeding' >&2; exit 1; }
[[ -z "$(git -C hiwonder-SoArm-101 status --porcelain)" ]] || { echo 'Hiwonder checkout has local changes; inspect before proceeding' >&2; exit 1; }
if [[ ! -d .venv-vla ]]; then
    python3.12 -m venv .venv-vla
fi
PYTHON="$ROOT/.venv-vla/bin/python"
"$PYTHON" -c 'import sys; assert sys.version_info[:2] == (3,12)'
export PIP_CACHE_DIR="${TMPDIR:-/private/tmp}/so101-pip-cache"
"$PYTHON" -m pip install -c requirements-smolvla-macos.lock -e './hiwonder-SoArm-101[hiwonder,smolvla]' \
    torch==2.10.0 torchvision==0.25.0 torchcodec==0.10.0 transformers==5.3.0
"$PYTHON" -m pip check
if [[ ! -f /opt/homebrew/opt/ffmpeg@8/lib/libavutil.60.dylib ]]; then
    HOMEBREW_NO_AUTO_UPDATE=1 HOMEBREW_NO_INSTALL_CLEANUP=1 brew install ffmpeg@8
fi
bash scripts/with_smolvla.sh python -c 'from torchcodec.decoders import VideoDecoder; print("TorchCodec + FFmpeg OK")'
"$PYTHON" -c 'import torch; from lerobot.motors.hiwonder import HiwonderMotorsBus; from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy; assert torch.backends.mps.is_available(); print("Hiwonder + SmolVLA + MPS OK")'
if [[ "${1:-}" != '--skip-model-download' ]]; then
    "$PYTHON" scripts/download_smolvla.py
    echo 'Run offline verification: .venv-vla/bin/python scripts/verify_smolvla_offline.py'
else
    echo 'Environment ready; model download skipped. Run scripts/download_smolvla.py when needed.'
fi
