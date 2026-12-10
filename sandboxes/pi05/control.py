"""Signal exactly one live executing policy session; never touch old runs."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parent


def active_sessions():
    matches = []
    for path in (ROOT / 'outputs/policy-tests').glob('*/report.json'):
        try:
            report = json.loads(path.read_text())
            if not report.get('execute') or report['status'] not in (
                'WAITING_FOR_ARM_TORQUE_OFF', 'ARMED_HOLDING_POSE', 'PAUSED_HOLDING_POSE', 'RUNNING_EXECUTE',
                'ACTION_BUDGET_COMPLETE_HOLDING_TARGET'):
                continue
            command = subprocess.run(['ps', '-p', str(int(report['pid'])), '-o', 'command='],
                                     capture_output=True, text=True).stdout
            started = subprocess.run(['ps', '-p', str(int(report['pid'])), '-o', 'lstart='],
                                     capture_output=True, text=True).stdout.strip()
            if started == report.get('process_start') and 'run_follower.py' in command and '--execute' in command:
                matches.append((path, report))
        except (OSError, ValueError, KeyError):
            continue
    return matches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('signal', choices=('arm', 'start', 'pause', 'stop', 'finish', 'task', 'gripper'))
    parser.add_argument('instruction', nargs='?', help='New language instruction for task signal')
    args = parser.parse_args()
    matches = active_sessions()
    if len(matches) != 1:
        raise SystemExit(f'Expected one active executing policy, found {len(matches)}; no marker written')
    path, report = matches[0]
    if report['status'] == 'ACTION_BUDGET_COMPLETE_HOLDING_TARGET' and args.signal not in ('stop', 'finish'):
        raise SystemExit('Action test is complete and target is held; support Follower and use stop/finish before a new run')
    if args.signal == 'gripper':
        if args.instruction not in ('open', 'policy'):
            raise SystemExit('Usage: sandboxes/pi05/control.sh gripper open|policy')
        temporary = path.parent / '.gripper-request.tmp'
        temporary.write_text(json.dumps({'state': args.instruction}) + '\n')
        temporary.replace(path.parent / 'gripper.json')
        print(f'Gripper control sent to PID {report["pid"]}: {args.instruction}', flush=True)
        return
    if args.signal == 'task':
        if not args.instruction or len(args.instruction) > 512:
            raise SystemExit('Usage: sandboxes/pi05/control.sh task "New instruction"')
        temporary = path.parent / '.task-request.tmp'
        temporary.write_text(json.dumps({'task': args.instruction, 'requested_utc': datetime.now(timezone.utc).isoformat()}) + '\n')
        temporary.replace(path.parent / 'task.json')
        print(f'Instruction sent to PID {report["pid"]}: {args.instruction}', flush=True)
        return
    if args.signal == 'arm' and report['status'] != 'WAITING_FOR_ARM_TORQUE_OFF':
        raise SystemExit('Hold is already enabled or policy is running; no re-arm performed')
    if args.signal == 'start' and report['status'] not in ('ARMED_HOLDING_POSE', 'PAUSED_HOLDING_POSE'):
        raise SystemExit('Start requires a stable holding stage first: run sandboxes/pi05/control.sh arm while supporting the Follower')
    if args.signal == 'pause' and report['status'] != 'RUNNING_EXECUTE':
        raise SystemExit('Pause requires a running model; current session is already holding or not armed')
    marker = path.parent / args.signal
    temporary = marker.with_name(f'.{args.signal}-request.tmp')
    temporary.write_text(json.dumps({'source': 'pi05/control.py', 'signal': args.signal,
        'pid': report['pid'], 'requested_utc': datetime.now(timezone.utc).isoformat()}) + '\n')
    temporary.replace(marker)
    print(f'{args.signal.upper()} sent to PID {report["pid"]}: {marker}', flush=True)
    if args.signal == 'start':
        return
    if args.signal in ('arm', 'pause'):
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            current = json.loads(path.read_text())
            expected = 'ARMED_HOLDING_POSE' if args.signal == 'arm' else 'PAUSED_HOLDING_POSE'
            if current['status'] == expected:
                print(json.dumps({'status': current['status'], 'model_running': False,
                    'hold_targets_raw': current.get('pause_targets_raw' if args.signal == 'pause' else 'hold_targets_raw'),
                    'hold_readback_raw': current.get('pause_readback_raw' if args.signal == 'pause' else 'hold_readback_raw'), 'report': str(path)}, indent=2))
                return
            if 'finished_utc' in current:
                raise SystemExit(f'Hold failed: {current["status"]}; inspect {path}')
            time.sleep(.1)
        raise SystemExit('Hold request sent but not yet confirmed; keep supporting Follower and inspect original terminal')
    # Wait for verified cleanup. Never claim that creating a marker stopped capture.
    deadline = time.monotonic() + 45
    while time.monotonic() < deadline:
        current = json.loads(path.read_text())
        if 'finished_utc' in current:
            print(json.dumps({'status': current['status'], 'torque_off': current.get('torque_off'),
                              'report': str(path)}, indent=2))
            torque = current.get('torque_off', {})
            if current['status'] == 'CANCELLED_BEFORE_TORQUE':
                return
            if len(torque) != 6 or not all(row.get('verified_off') for row in torque.values()):
                raise SystemExit('Follower torque off was not verified; keep the arm supported')
            if current['status'] not in ('FINISHED', 'INTERRUPTED', 'STOPPED_WHILE_HOLDING'):
                raise SystemExit(f'Policy stopped with {current["status"]}; torque is off, inspect the report before restarting')
            return
        time.sleep(.2)
    raise SystemExit('Stop requested but cleanup not confirmed within 45 seconds; keep Follower supported and inspect original terminal')


if __name__ == '__main__':
    main()
