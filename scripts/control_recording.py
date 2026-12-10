#!/usr/bin/env python3
"""Manual recording controls. Identifies the live recorder; never opens robot/camera devices."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import time

from finish_recording import ROOT, matches, request_finish


def write_state(directory, status, **details):
    path = Path(directory) / 'state.json'
    value = {'status': status, 'updated_utc': datetime.now(timezone.utc).isoformat(), **details}
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)
    return value


def read_state(session):
    path = Path(session['control_dir']) / 'state.json'
    return json.loads(path.read_text()) if path.exists() else {'status': 'INITIALIZING'}


def request(session, action):
    if not matches(session):
        raise RuntimeError('Recorder exited or process identity changed; nothing sent.')
    control = Path(session['control_dir'])
    state = read_state(session)
    status = state['status']
    if action == 'start':
        if status == 'RECORDING':
            return state
        if status != 'FOLLOWING_NOT_RECORDING':
            raise RuntimeError(f'Start requires FOLLOWING_NOT_RECORDING, found {status}.')
        (control / 'start').touch()
    elif action == 'finish':
        if status != 'RECORDING':
            raise RuntimeError(f'Nothing to save in {status}; use discard to stop without saving.')
        (control / 'finish').touch()
    elif action == 'discard':
        if status in ('SAVING', 'SAVED'):
            raise RuntimeError('Saving is already in progress; wait for shutdown and review the saved episode.')
        if not matches(session):
            raise RuntimeError('Recorder changed before discard; nothing sent.')
        # Also reject any partial episode if interruption happens during a transition.
        root = Path(session['dataset_root']).resolve()
        root.relative_to((ROOT / 'datasets').resolve())
        if root.exists():
            (root / 'REJECTED_CAPTURE_DO_NOT_TRAIN.json').write_text(json.dumps({
                'reason': 'operator_discard', 'pid': session['pid'],
                'requested_utc': datetime.now(timezone.utc).isoformat()}) + '\n')
        (control / 'discard').touch()
        os.kill(session['pid'], signal.SIGINT)
    else:
        raise ValueError(action)
    return state


def wait_for_result(session, action, timeout=60):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        state = read_state(session)
        live = matches(session)
        if action == 'start':
            if live and state['status'] == 'RECORDING':
                return state
            if not live or state['status'] in ('FAULT', 'DISCARDED', 'SAVED'):
                raise RuntimeError(f'Recording did not start: {state}')
        elif not live:
            off = state.get('torque_off', {})
            verified = len(off) == 6 and all(row.get('verified_off') for row in off.values())
            if state.get('torque_was_enabled') and not verified:
                raise RuntimeError(f'Recorder exited; torque off not verified. Keep Follower supported: {state}')
            if not state.get('resources_released'):
                raise RuntimeError(f'Camera/serial cleanup not confirmed: {state}')
            expected = 'SAVED' if action == 'finish' else 'DISCARDED'
            if state['status'] != expected:
                raise RuntimeError(f'Expected {expected}, found {state}')
            info_path = Path(session['dataset_root']) / 'meta/info.json'
            info = json.loads(info_path.read_text()) if info_path.exists() else {}
            if action == 'finish' and (not verified or not info.get('total_frames') or info.get('total_episodes') != 1):
                raise RuntimeError(f'Clean single-episode save not confirmed: {info}')
            if action == 'discard' and info.get('total_episodes', 0):
                raise RuntimeError('Discarded run unexpectedly contains saved episodes; rejected marker prevents training.')
            return {**state, 'saved_episodes': info.get('total_episodes', 0),
                    'saved_frames': info.get('total_frames', 0)}
        time.sleep(.1)
    raise RuntimeError('Request sent but not confirmed before timeout. Inspect the original terminal; do not restart blindly.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('start', 'finish', 'discard', 'status'))
    args = parser.parse_args()
    session = request_finish(ROOT / 'outputs/recording-events', dry_run=True)
    if session is None:
        print('No active recorder. No command sent.')
        return
    if args.action == 'status':
        print(json.dumps({**session, **read_state(session)}, indent=2))
        return
    request(session, args.action)
    print(f'{args.action.upper()} requested for PID {session["pid"]}.', flush=True)
    state = wait_for_result(session, args.action, timeout=10 if args.action == 'start' else 60)
    print(json.dumps({**state, 'dataset_root': session['dataset_root']}, indent=2), flush=True)


if __name__ == '__main__':
    main()
