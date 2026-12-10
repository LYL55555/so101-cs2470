#!/usr/bin/env bash
set -euo pipefail
PI05_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "$PI05_ROOT/.venv/bin/python" "$PI05_ROOT/control.py" "$@"
