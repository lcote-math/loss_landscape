#!/usr/bin/env python3
"""Packaging helper: fetch or verify the exact public files in CHECKPOINTS.json.

This helper was added when assembling the blog package. It was not the downloader
used for the recorded experiment. It does not import ML libraries or run a model.
"""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def check(path, record):
    return (path.is_file() and path.stat().st_size == record["bytes"]
            and sha256(path) == record["sha256"])


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=root / "CHECKPOINTS.json")
    parser.add_argument("--destination-root", type=Path, default=root)
    parser.add_argument("--verify-only", action="store_true", help="No network; require every selected file to exist and match")
    parser.add_argument("--metadata-only", action="store_true", help="Skip the large model.safetensors files")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    destination = args.destination_root.resolve()
    for checkpoint in manifest["checkpoints"]:
        folder = destination / checkpoint["local_directory"]
        if not folder.resolve().is_relative_to(destination):
            raise ValueError("Checkpoint path escapes destination")
        for record in checkpoint["files"]:
            if args.metadata_only and record["file"].endswith(".safetensors"):
                continue
            path = folder / record["file"]
            if not path.resolve().is_relative_to(destination):
                raise ValueError("File path escapes destination")
            if check(path, record):
                print("Verified", path, flush=True)
                continue
            if path.exists():
                raise RuntimeError(f"Checksum mismatch: {path}. Preserve or remove this file before retrying.")
            if args.verify_only:
                raise FileNotFoundError(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = path.with_name(path.name + ".download-partial")
            request = urllib.request.Request(record["source_url"], headers={"User-Agent": "blog-experiment-reproduction/1.0"})
            print("Downloading", checkpoint["repository"], record["file"], flush=True)
            try:
                with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as stream:
                    while chunk := response.read(8 * 1024 * 1024):
                        stream.write(chunk)
                if not check(partial, record):
                    raise RuntimeError(f"Downloaded file failed recorded byte-count/SHA-256 check: {partial}")
                partial.replace(path)
            finally:
                if partial.exists():
                    partial.unlink()
            print("Downloaded and verified", path, flush=True)


if __name__ == "__main__":
    main()
