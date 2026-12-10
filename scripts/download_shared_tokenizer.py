#!/usr/bin/env python3
"""Download only the licensed, pinned tokenizer; no model weights or hardware I/O."""
import json
from pathlib import Path
import shutil

from shared_rig import ROOT, digest, inside


def main():
    manifest_path = ROOT / 'configs/rigs/so101-shared/paligemma-tokenizer-manifest.json'
    if digest(manifest_path) != '6069ef0350e08524bfff3f7ddf315730c430c2888d5ff177ad18d3fd755c9b0d':
        raise ValueError('Tokenizer manifest checksum failed')
    manifest = json.loads(manifest_path.read_text())
    target = ROOT / 'sandboxes/pi05/models/paligemma-tokenizer'
    runtime_manifest = target.parent / 'paligemma-tokenizer-manifest.json'
    for name, expected in manifest['sha256'].items():
        dest = inside(target, name)
        if dest.exists() and digest(dest) != expected:
            raise ValueError(f'Existing tokenizer differs; nothing overwritten: {dest}')
    if runtime_manifest.exists() and json.loads(runtime_manifest.read_text()) != manifest:
        raise ValueError('Existing tokenizer manifest differs; nothing overwritten')
    missing = [name for name in manifest['sha256'] if not inside(target, name).exists()]
    if missing:
        from huggingface_hub import snapshot_download
        cache = Path(snapshot_download(manifest['repo_id'], revision=manifest['revision'], allow_patterns=missing))
        for name in missing:
            if digest(inside(cache, name)) != manifest['sha256'][name]:
                raise ValueError(f'Downloaded tokenizer checksum failed: {name}')
        target.mkdir(parents=True, exist_ok=True)
        for name in missing:
            with inside(cache, name).open('rb') as source, inside(target, name).open('xb') as dest:
                shutil.copyfileobj(source, dest)
    if not runtime_manifest.exists():
        runtime_manifest.parent.mkdir(parents=True, exist_ok=True)
        with runtime_manifest.open('x') as dest:
            dest.write(json.dumps(manifest, indent=2) + '\n')
    print('Pinned tokenizer PASS; no weights downloaded, no hardware opened.')


if __name__ == '__main__':
    main()
