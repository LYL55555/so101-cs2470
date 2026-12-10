#!/usr/bin/env bash
# Canonical task: pick up the toy and place it in the basket.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export SO101_DEMO_PREFIX=so101_toy_basket
export SO101_DEMO_TASK='Pick up the toy and place it in the basket.'
exec bash "$ROOT/scripts/record_eraser.sh" "$@"
