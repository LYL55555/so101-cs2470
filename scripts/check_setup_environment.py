"""Validate local pinned software without opening hardware."""
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys
import torch
import lerobot
from lerobot.motors.hiwonder.hiwonder import HiwonderMotorsBus
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

ROOT = Path(__file__).resolve().parents[1]
assert sys.platform == 'darwin' and platform.machine() == 'arm64'
assert sys.version_info[:2] == (3, 12)
assert Path(sys.prefix).resolve() == (ROOT / '.venv-vla').resolve()
assert Path(lerobot.__file__).resolve().is_relative_to(ROOT / 'hiwonder-SoArm-101')
versions = {name: importlib.metadata.version(name) for name in ('lerobot', 'torch', 'transformers')}
assert versions == {'lerobot': '0.5.1', 'torch': '2.10.0', 'transformers': '5.3.0'}, versions
assert torch.backends.mps.is_available()
commit = subprocess.check_output(['git', '-C', str(ROOT / 'hiwonder-SoArm-101'), 'rev-parse', 'HEAD'], text=True).strip()
assert commit == (ROOT / 'upstream_commit.txt').read_text().strip()
print(json.dumps({'versions': versions, 'python': platform.python_version(), 'hiwonder_commit': commit,
                  'mps_available': True, 'lerobot_source': lerobot.__file__}, indent=2))
