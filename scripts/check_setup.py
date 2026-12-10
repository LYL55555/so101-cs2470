#!/usr/bin/env python3
"""Fresh, torque-off SO-101 readiness checks. No motor writes or policy rollout."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
JOINTS = ('shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper')


def validate_camera_config(config):
    cameras = config['cameras']
    if set(cameras) != {'camera1', 'camera2'}:
        raise ValueError('Expected exactly camera1 (fixed) and camera2 (wrist)')
    if cameras['camera1']['role'] != 'fixed' or cameras['camera2']['role'] != 'wrist':
        raise ValueError('Camera roles must be camera1=fixed, camera2=wrist')
    ids = [camera['unique_id'] for camera in cameras.values()]
    if not all(ids) or len(set(ids)) != 2:
        raise ValueError('Fixed and Wrist must have distinct, nonempty hardware UIDs')


def validate_motors(report):
    if set(report['arms']) != {'leader', 'follower'}:
        raise ValueError('Both arms must be present')
    for role, rows in report['arms'].items():
        if set(rows) != set(JOINTS):
            raise ValueError(f'{role}: expected all six joints')
        for expected_id, joint in enumerate(JOINTS, 1):
            row = rows[joint]
            label = f'{role} {joint} (ID {expected_id})'
            if row['id'] != expected_id:
                raise ValueError(f'{label}: unexpected motor ID')
            for field, value in row.items():
                if isinstance(value, dict) and (value['communication_result'] != 0 or value['servo_status_bits'] != 0):
                    raise ValueError(f'{label}: {field}: {value}')
            if row['Torque_Enable']['raw_value'] != 0:
                raise ValueError(f'{label}: torque is enabled; stop control safely first')
            if row['Operating_Mode']['raw_value'] != 0:
                raise ValueError(f'{label}: unexpected operating mode')


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    os.chdir(ROOT)
    base = ROOT / 'outputs/readiness'
    base.mkdir(parents=True, exist_ok=True)
    lock = (base / '.check.lock').open('w')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit('Another setup check is running; wait for it to finish.')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + f'-{os.getpid()}'
    out = base / stamp
    out.mkdir()
    report = {'status': 'IN_PROGRESS', 'started_utc': datetime.now(timezone.utc).isoformat(),
              'motor_writes_allowed': False, 'physical_teleop': 'NOT_RUN',
              'live_policy_control': 'NOT_TESTED', 'stages': [], 'output_dir': str(out)}

    def interrupted(signum, frame):
        raise KeyboardInterrupt(f'Received signal {signum}')

    signal.signal(signal.SIGTERM, interrupted)

    def save():
        (out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
        pointer = base / f'.latest-{os.getpid()}.tmp'
        pointer.write_text(json.dumps({'report': str(out / 'report.json'), 'status': report['status']}, indent=2) + '\n')
        pointer.replace(base / 'latest.json')

    def run(name, command, timeout=180):
        stage = {'name': name, 'command': shlex.join(command), 'status': 'IN_PROGRESS'}
        report['stages'].append(stage)
        save()
        print(f'[{name}] $ {stage["command"]}', flush=True)
        start = time.monotonic()
        with (out / f'{name}.log').open('w') as log:
            child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                code = child.wait(timeout=timeout)
                if code:
                    raise RuntimeError(f'{name} exited {code}; see {out / (name + ".log")}')
            except BaseException:
                if child.poll() is None:
                    os.killpg(child.pid, signal.SIGTERM)
                    try:
                        child.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid, signal.SIGKILL)
                        child.wait()
                stage['status'] = 'FAIL'
                raise
        stage.update(status='PASS', seconds=round(time.monotonic() - start, 3))
        save()

    save()
    try:
        processes = subprocess.check_output(['ps', '-axo', 'pid=,command='], text=True)
        busy = [line for line in processes.splitlines() if any(token in line for token in (
            'record_so101.py', 'inspect_so101_grip_hold.py', 'so101-camera-preview',
            'run_smolvla.py', 'test_smolvla_live.py',
            'verify_so101_dataset.py', 'verify_so101_cameras.py',
            'lerobot-record ', 'lerobot-teleoperate ', 'lerobot-replay '))
            or ('verify_so101_teleop.py' in line and '--run' in line)]
        if busy:
            raise RuntimeError('Close active camera/control processes safely first:\n' + '\n'.join(busy))
        camera_config = json.loads(Path(os.environ.get('SO101_CAMERA_CONFIG', ROOT / 'configs/so101_cameras_macos.json')).read_text())
        validate_camera_config(camera_config)
        report['camera_config'] = camera_config
        run('environment', [sys.executable, str(ROOT / 'scripts/check_setup_environment.py')])
        run('pip-check', [sys.executable, '-m', 'pip', 'check'])
        run('motors', [sys.executable, 'scripts/inspect_so101_status.py', '--output', str(out / 'motors.json'), '--summary'], 90)
        validate_motors(json.loads((out / 'motors.json').read_text()))
        run('cameras-dataset-model', [sys.executable, 'scripts/verify_so101_dataset.py', '--model-check', '--output-dir', str(out / 'capture')], 300)
        capture = json.loads((out / 'capture/results.json').read_text())
        if capture['status'] != 'PASS' or capture['calibration_matches_hardware'] != {'leader': True, 'follower': True}:
            raise RuntimeError('Calibration/capture validation did not pass')
        report['capture'] = capture['capture']
        report['calibration_matches_hardware'] = capture['calibration_matches_hardware']
        report['resolved_devices'] = capture['resolved_devices']
        run('offline-cpu-mps', [sys.executable, 'scripts/verify_smolvla_offline.py', '--output', str(out / 'offline.json')], 300)
        offline = json.loads((out / 'offline.json').read_text())
        if offline['status'] != 'PASS':
            raise RuntimeError('Offline inference did not pass')
        report['timing_summary'] = offline['timing_summary']
        report['git_commit'] = offline['git_commit']
        report['hiwonder_commit'] = offline['hiwonder_commit']
        report['status'] = 'PASS'
    except BaseException as exc:
        report['status'] = 'INTERRUPTED' if isinstance(exc, KeyboardInterrupt) else 'FAIL'
        report['error'] = f'{type(exc).__name__}: {exc}'
    finally:
        report['finished_utc'] = datetime.now(timezone.utc).isoformat()
        save()
        print(f'{report["status"]}: {out / "report.json"}', flush=True)
        if 'error' in report:
            print(report['error'], flush=True)
    return 0 if report['status'] == 'PASS' else 1


if __name__ == '__main__':
    sys.exit(main())
