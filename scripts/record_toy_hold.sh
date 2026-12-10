#!/usr/bin/env bash
# Compatibility alias: the project task is now toy-to-basket.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec bash "$ROOT/scripts/record_toy_basket.sh" "$@"
