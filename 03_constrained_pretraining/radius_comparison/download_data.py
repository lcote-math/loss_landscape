"""Download or verify the exact public WikiText-2 bytes in dataset.json.

No text decoding, whitespace normalization, or tokenizer processing is applied.
Existing files are verified rather than overwritten. New downloads are validated
before an atomic move into the requested data directory.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import urllib.request

ROOT = Path(__file__).resolve().parent
SPLITS = ('train', 'valid', 'test')


def verify(path, expected):
    digest = hashlib.sha256()
    size = 0
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
            size += len(chunk)
    actual = digest.hexdigest()
    if size != expected['bytes'] or actual != expected['sha256']:
        raise ValueError(
            f'{path}: expected {expected["bytes"]} bytes and SHA256 '
            f'{expected["sha256"]}; got {size} bytes and {actual}. '
            'The existing file has not been replaced.'
        )
    return {'path': str(path), 'bytes': size, 'sha256': actual}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--manifest', type=Path,
                        help='Defaults to DATA_DIR/../dataset.json, matching the training loader.')
    parser.add_argument('--splits', nargs='+', choices=SPLITS, default=list(SPLITS))
    parser.add_argument('--verify-only', action='store_true',
                        help='Check existing files; never download missing inputs.')
    args = parser.parse_args()
    manifest_path = args.manifest or args.data_dir.parent / 'dataset.json'
    manifest = json.loads(manifest_path.read_text())
    if manifest_path.resolve() != (args.data_dir.parent / 'dataset.json').resolve():
        raise ValueError('Place the authoritative dataset.json beside the data directory; '
                         'the training loader resolves it from that location.')
    resources = manifest['resources']
    args.data_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for split in args.splits:
        expected = resources[split]
        # The manifest fixes the filenames used by the training and evaluation loader.
        if expected['path'] != f'{split}.txt':
            raise ValueError(f'Unexpected filename in manifest for {split}')
        path = args.data_dir / expected['path']
        downloaded = False
        if not path.exists():
            if args.verify_only:
                raise FileNotFoundError(f'{path}: missing; omit --verify-only to download it')
            temporary = path.with_name(path.name + f'.partial.{os.getpid()}')
            try:
                request = urllib.request.Request(expected['url'],
                                                 headers={'User-Agent': 'ball-pretraining-reproduction/1.0'})
                print(f'Downloading {split} from the pinned public revision', flush=True)
                with urllib.request.urlopen(request, timeout=60) as response, temporary.open('wb') as stream:
                    while True:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        stream.write(chunk)
                verify(temporary, expected)
                temporary.replace(path)
                downloaded = True
            finally:
                if temporary.exists():
                    temporary.unlink()
        item = {'split': split, 'downloaded': downloaded, **verify(path, expected)}
        results.append(item)
        print(json.dumps(item), flush=True)
    print(json.dumps({'status': 'verified', 'manifest': str(manifest_path), 'files': len(results)}), flush=True)


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, KeyError) as error:
        print(f'Dataset preparation failed: {error}', file=sys.stderr)
        raise SystemExit(1)
