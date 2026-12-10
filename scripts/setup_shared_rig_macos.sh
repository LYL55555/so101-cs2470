#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
RECORD_ONLY=false
DRY_RUN=false
for option in "$@"; do
  case "$option" in
    --record-only) RECORD_ONLY=true ;;
    --dry-run) DRY_RUN=true ;;
    *) echo 'Usage: bash scripts/setup_shared_rig_macos.sh [--record-only] [--dry-run]' >&2; exit 2 ;;
  esac
done
if $DRY_RUN; then
  echo 'Install missing Homebrew python@3.12/ffmpeg@8, and uv for Pi0.5.'
  echo 'Missing .venv: bash scripts/setup_macos.sh'
  echo 'Missing .venv-vla: bash scripts/setup_smolvla_macos.sh --skip-model-download'
  if ! $RECORD_ONLY; then echo 'Missing Pi0.5 environment: bash sandboxes/pi05/setup.sh'; fi
  echo 'Verify Python/Hiwonder/MPS'
  echo 'No model download, motor writes, camera opening, recording, or training.'
  exit 0
fi
[[ "$(uname -s)" == Darwin && "$(uname -m)" == arm64 ]] || { echo 'Requires Apple Silicon macOS' >&2; exit 1; }
command -v brew >/dev/null || { echo 'Install Homebrew first, then rerun this script.' >&2; exit 1; }
if ! command -v python3.12 >/dev/null; then brew install python@3.12; fi
if [[ ! -x .venv/bin/python ]]; then
  bash scripts/setup_macos.sh
else
  echo 'Reusing existing .venv.'
fi
PIN="$(tr -d '[:space:]' < upstream_commit.txt)"
[[ "$(git -C hiwonder-SoArm-101 rev-parse HEAD)" == "$PIN" ]] || { echo 'Hiwonder source pin mismatch; inspect the existing environment.' >&2; exit 1; }
[[ -z "$(git -C hiwonder-SoArm-101 status --porcelain)" ]] || { echo 'Hiwonder source has local edits; inspect before proceeding.' >&2; exit 1; }
if [[ ! -f /opt/homebrew/opt/ffmpeg@8/lib/libavutil.60.dylib ]]; then brew install ffmpeg@8; fi
if [[ ! -x .venv-vla/bin/python ]]; then
  bash scripts/setup_smolvla_macos.sh --skip-model-download
else
  echo 'Reusing existing .venv-vla.'
fi
if ! $RECORD_ONLY; then
  if [[ ! -x sandboxes/pi05/.venv/bin/python ]]; then
    if ! command -v uv >/dev/null; then brew install uv; fi
    bash sandboxes/pi05/setup.sh
  else
    echo 'Reusing existing Pi0.5 environment.'
  fi
fi
verify_environment() {
  "$1" - "$ROOT" "$2" <<'PY'
from pathlib import Path
import sys
import lerobot
from lerobot.motors.hiwonder import HiwonderMotorsBus
root, role = Path(sys.argv[1]), sys.argv[2]
assert sys.version_info[:2] == (3, 12), 'Expected Python3.12'
expected = root / ('sandboxes/pi05/vendor/hiwonder-SoArm-101' if role == 'pi05' else 'hiwonder-SoArm-101')
assert Path(lerobot.__file__).resolve().is_relative_to(expected.resolve()), 'Expected the local Hiwonder fork'
if role != 'control':
    import torch, transformers
    assert torch.__version__.split('+')[0] == '2.10.0'
    assert transformers.__version__ == '5.3.0'
    assert torch.backends.mps.is_available(), 'MPS unavailable'
    if role == 'pi05':
        from lerobot.policies.pi05 import PI05Policy
    else:
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
print(f'{role}: Python/Hiwonder imports' + ('/MPS PASS' if role != 'control' else ' PASS'))
PY
}
verify_environment .venv/bin/python control
verify_environment .venv-vla/bin/python smolvla
if ! $RECORD_ONLY; then verify_environment sandboxes/pi05/.venv/bin/python pi05; fi
echo 'SO-101 environments ready. See docs/TEAM_SETUP.md for assets and operator-run read-only checks.'
