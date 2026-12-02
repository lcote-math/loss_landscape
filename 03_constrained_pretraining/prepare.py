#!/usr/bin/env python3
"""Restore original-script paths for files stored only once in this bundle.

New packaging helper, 2026-12-02. It performs no training or network access.
Existing files are verified and never silently replaced.
"""
from pathlib import Path
import hashlib
import json
import shutil

ROOT = Path(__file__).resolve().parent


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def main():
    manifest = json.loads((ROOT / 'source_files.json').read_text())
    identities = {item['path']: item for item in manifest['files']}
    for alias in manifest['aliases']:
        source = ROOT / alias['source']
        destination = ROOT / alias['path']
        expected = identities[alias['path']]['sha256']
        if sha(source) != expected:
            raise RuntimeError(f'Source hash mismatch: {source}')
        if destination.exists():
            if sha(destination) != expected:
                raise RuntimeError(f'Existing file differs: {destination}')
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
        print(f'Verified {alias["path"]}')


if __name__ == '__main__':
    main()
