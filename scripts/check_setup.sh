#!/usr/bin/env bash
# Passive readiness check; never enables torque or starts following.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
exec bash scripts/with_smolvla.sh python scripts/check_setup.py "$@"
