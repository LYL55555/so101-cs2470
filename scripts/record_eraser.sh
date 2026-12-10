#!/usr/bin/env bash
# Local eraser demonstrations; follows the Leader until explicitly finished.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
if [[ $# -gt 1 || ( $# -eq 1 && "${1:-}" != '--dry-run' ) ]]; then
  echo 'Usage: bash scripts/record_eraser.sh [--dry-run]' >&2
  exit 2
fi
find_port() {
  "${SO101_RECORD_PYTHON:-$ROOT/.venv-vla/bin/python}" - "$1" <<'PY'
import sys
from serial.tools import list_ports
ports = [p.device for p in list_ports.comports() if p.serial_number == sys.argv[1]]
if len(ports) != 1:
    raise SystemExit(f'Expected one USB serial {sys.argv[1]}, found {ports}')
print(ports[0])
PY
}
if [[ "${SO101_LEADER_SERIAL:?Set the leader USB serial}" == "${SO101_FOLLOWER_SERIAL:?Set the follower USB serial}" ]]; then
  echo 'Leader and follower must use different USB serial numbers' >&2
  exit 1
fi
SO101_FOLLOWER_PORT="$(find_port "$SO101_FOLLOWER_SERIAL")"
SO101_LEADER_PORT="$(find_port "$SO101_LEADER_SERIAL")"
SO101_RUN_TAG="$(TZ=America/New_York date +%Y%m%d_%H%M%S)_$$"
SO101_DATASET_NAME="${SO101_DEMO_PREFIX:-so101_eraser_pick_hold}_${SO101_RUN_TAG}"
SO101_TASK="${SO101_DEMO_TASK:-Pick up the eraser, hold it for five seconds, then put it back down.}"
SO101_COMMAND=(bash "$ROOT/scripts/with_smolvla.sh" python -u "$ROOT/scripts/record_so101.py"
  --robot.type=so101_follower "--robot.port=$SO101_FOLLOWER_PORT" --robot.id=follower
  --teleop.type=so101_leader "--teleop.port=$SO101_LEADER_PORT" --teleop.id=leader
  "--dataset.repo_id=local/$SO101_DATASET_NAME" "--dataset.root=$ROOT/datasets/$SO101_DATASET_NAME"
  "--dataset.single_task=$SO101_TASK"
  --dataset.fps=15 --dataset.num_episodes=1 --dataset.vcodec=h264 --dataset.push_to_hub=false
  --camera_preview=true --display_data=false --play_sounds=false
  --auto_start_recording=false --manual_episode_end=true --save_failed_episodes=false)
printf 'Dataset: %s\n' "$ROOT/datasets/$SO101_DATASET_NAME"
printf 'Command: '
printf '%q ' "${SO101_COMMAND[@]}"
printf '\n'
printf 'Launch enables Leader/Follower following and previews; no frames until manual start.\n'
printf 'Start:   bash scripts/control_recording.sh start\n'
printf 'Save:    bash scripts/control_recording.sh finish\n'
printf 'Discard: bash scripts/control_recording.sh discard\n'
if [[ "${1:-}" == '--dry-run' ]]; then
  exit 0
fi
exec "${SO101_COMMAND[@]}"
