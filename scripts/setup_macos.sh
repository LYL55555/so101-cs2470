#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UPSTREAM="$ROOT/hiwonder-SoArm-101"
PIN="$(tr -d '[:space:]' < "$ROOT/upstream_commit.txt")"

if command -v python3.12 >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python3.12)"
elif command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python3)"
else
    echo "Python 3.12 is required. Install it with: brew install python@3.12" >&2
    exit 1
fi

if ! "$PYTHON_BIN" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))'; then
    echo "Python 3.12 is required. Install it with: brew install python@3.12" >&2
    exit 1
fi

echo "Using $PYTHON_BIN ($("$PYTHON_BIN" --version))"

PYTHON="$ROOT/.venv/bin/python"
if [ -d "$ROOT/.venv" ] && ! "$PYTHON" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))'; then
    echo "The existing .venv does not use Python 3.12. Move it aside and rerun setup." >&2
    exit 1
fi

if [ ! -d "$UPSTREAM" ]; then
    git clone https://github.com/Hiwonder-official/hiwonder-SoArm-101.git "$UPSTREAM"
fi

if [ -n "$(git -C "$UPSTREAM" status --porcelain)" ]; then
    echo "Upstream directory has local changes. Check them before setup."
    exit 1
fi

git -C "$UPSTREAM" checkout --detach "$PIN"

if [ ! -d "$ROOT/.venv" ]; then
    "$PYTHON_BIN" -m venv "$ROOT/.venv"
fi

"$PYTHON" -m pip install --upgrade pip

(
    cd "$UPSTREAM"
    "$PYTHON" -m pip install -e ".[hiwonder]"
)

"$PYTHON" -c "import lerobot; from lerobot.motors.hiwonder import HiwonderMotorsBus; print('LeRobot + Hiwonder driver OK')"

echo "Setup complete."
echo "Activate with: source .venv/bin/activate"

"$PYTHON" -m pip check
