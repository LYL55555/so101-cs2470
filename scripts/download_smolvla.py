#!/usr/bin/env python3
"""Download pinned official assets into the project; does not access robot hardware."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ['HF_HOME'] = str(ROOT / 'models/huggingface')

from huggingface_hub import snapshot_download

CHECKPOINT = 'lerobot/smolvla_base'
REVISION = '5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6'
BACKBONE = 'HuggingFaceTB/SmolVLM2-500M-Video-Instruct'
BACKBONE_REVISION = '7b375e1b73b11138ff12fe22c8f2822d8fe03467'


def main():
    target = ROOT / 'models/smolvla_base'
    snapshot_download(CHECKPOINT, revision=REVISION, local_dir=target,
                      allow_patterns=['*.json', '*.safetensors', 'README.md'])
    # The policy uses the repository ID internally without a revision argument.
    # Populate its project-local cache and pin the offline `main` ref explicitly.
    backbone = Path(snapshot_download(
        BACKBONE, revision=BACKBONE_REVISION,
        allow_patterns=['*.json', '*.txt', '*.safetensors', 'README.md'],
        ignore_patterns=['onnx/*'],
    ))
    refs = backbone.parent.parent / 'refs'
    refs.mkdir(exist_ok=True)
    (refs / 'main').write_text(BACKBONE_REVISION)
    files = {}
    for base in (target, backbone):
        for path in sorted(base.iterdir()):
            if path.is_file():
                with path.open('rb') as stream:
                    files[str(path.relative_to(ROOT))] = hashlib.file_digest(stream, 'sha256').hexdigest()
    manifest = dict(checkpoint=CHECKPOINT, revision=REVISION, backbone=BACKBONE,
                    backbone_revision=BACKBONE_REVISION, sha256=files)
    (ROOT / 'models/smolvla_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'Pinned checkpoint and backbone ready; {len(files)} files hashed.', flush=True)


if __name__ == '__main__':
    main()
