#!/usr/bin/env bash
# Only writes below sandboxes/pi05; does not reinstall either existing environment.
set -euo pipefail
PI05_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PI05_REPO="$(cd "$PI05_ROOT/../.." && pwd)"
PI05_FORK_COMMIT=a24998f7ba3c77ea445b48c92ad15c14a50e492a
test "$(git -C "$PI05_REPO/hiwonder-SoArm-101" rev-parse HEAD)" = "$PI05_FORK_COMMIT"
test -z "$(git -C "$PI05_REPO/hiwonder-SoArm-101" status --porcelain)"
if [[ ! -d "$PI05_ROOT/vendor/hiwonder-SoArm-101" ]]; then
  mkdir -p "$PI05_ROOT/vendor"
  # Export tracked source without touching the original fork's build metadata.
  git -C "$PI05_REPO/hiwonder-SoArm-101" archive "$PI05_FORK_COMMIT" > "$PI05_ROOT/vendor/hiwonder.tar"
  mkdir "$PI05_ROOT/vendor/hiwonder-SoArm-101"
  tar -xf "$PI05_ROOT/vendor/hiwonder.tar" -C "$PI05_ROOT/vendor/hiwonder-SoArm-101"
  rm "$PI05_ROOT/vendor/hiwonder.tar"
fi
if [[ ! -x "$PI05_ROOT/.venv/bin/python" ]]; then
  /opt/homebrew/bin/python3.12 -m venv "$PI05_ROOT/.venv"
fi
export UV_CACHE_DIR="$PI05_ROOT/.cache/uv"
uv pip install --python "$PI05_ROOT/.venv/bin/python" --link-mode copy \
  -r "$PI05_ROOT/requirements.lock" -e "$PI05_ROOT/vendor/hiwonder-SoArm-101[hiwonder,pi]"
uv pip check --python "$PI05_ROOT/.venv/bin/python"
