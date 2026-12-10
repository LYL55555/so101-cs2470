#!/usr/bin/env python3
"""Finish the live recorder matched by PID and dataset path; never opens motors."""
import argparse
import json
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]


def process_command(pid):
    result = subprocess.run(['ps', '-p', str(int(pid)), '-o', 'command='], capture_output=True, text=True)
    if 'not permitted' in result.stderr.lower():
        raise RuntimeError(result.stderr.strip())
    return result.stdout.strip() if result.returncode == 0 else ''


def matches(session):
    command = process_command(session['pid'])
    matched = bool(session.get('dataset_root') and 'record_so101.py' in command
                   and session['dataset_root'] in command)
    if matched and session.get('process_start'):
        matched = process_start(session['pid']) == session['process_start']
    return matched


def process_start(pid):
    result = subprocess.run(['ps', '-p', str(int(pid)), '-o', 'lstart='], capture_output=True, text=True)
    if 'not permitted' in result.stderr.lower():
        raise RuntimeError(result.stderr.strip())
    return result.stdout.strip() if result.returncode == 0 else ''


def request_finish(base, dry_run=False):
    active = []
    for path in Path(base).glob('*/session.json'):
        try:
            session = json.loads(path.read_text())
            if matches(session):
                active.append({**session, 'control_dir': str(path.parent.resolve())})
        except (ValueError, KeyError, TypeError, FileNotFoundError):
            continue
    if not active:
        return None
    if len(active) != 1:
        raise RuntimeError('Multiple live recorders found; refusing to stop the wrong session.')
    session = active[0]
    if not dry_run:
        # Check identity again before signaling; never select the newest folder alone.
        if not matches(session):
            raise RuntimeError('Recorder changed or exited; no signal sent.')
        (Path(session['control_dir']) / 'finish').touch()
    return session


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    session = request_finish(ROOT / 'outputs/recording-events', args.dry_run)
    if session is None:
        print('No active recorder found. No marker was written.')
        return
    print(json.dumps(session, indent=2), flush=True)
    if args.dry_run:
        return
    print('Save requested. Keep Follower supported while encoding finishes.', flush=True)
    while matches(session):
        time.sleep(.25)
    control = Path(session['control_dir'])
    rows = [json.loads(line) for line in (control / 'events.jsonl').read_text().splitlines()]
    off = [r for r in rows if r['event'] == 'follower_torque_off_verified']
    verified = bool(off and all(v['verified_off'] for v in off[-1]['registers'].values()))
    info_path = Path(session['dataset_root']) / 'meta/info.json'
    info = json.loads(info_path.read_text()) if info_path.exists() else {}
    fault = any(r['event'] == 'recording_end_or_fault' for r in rows)
    print(json.dumps({'recorder_exited': True, 'follower_torque_off_verified': verified,
        'saved_episodes': info.get('total_episodes', 0), 'saved_frames': info.get('total_frames', 0),
        'fault_reported': fault, 'dataset_root': session['dataset_root']}, indent=2), flush=True)
    if fault or not verified or not info.get('total_episodes', 0):
        raise SystemExit('Recorder exited, but clean saving/shutdown was not confirmed. Check the run logs.')
    print('SAVED AND STOPPED. Follower torque-off verified.', flush=True)


if __name__ == '__main__':
    main()
