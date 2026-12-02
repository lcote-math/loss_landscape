"""Relocate the saved experiment protocol and rerun it in a fresh directory.

Install requirements.txt, then run: python reproduce.py --mode all
The original measured files and protocol are never overwritten by this helper.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["prepare", "verify", "train", "analyze", "report", "all"], default="prepare")
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--destination", type=Path, default=None)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    original = root / "protocol.json"
    destination = (args.destination or root / "reproduction").resolve()
    if destination == root:
        raise ValueError("Reproduction must use a separate output directory")
    destination.mkdir(parents=True, exist_ok=True)
    protocol = json.loads(original.read_text())
    for key, old in list(protocol["data"].items()):
        path = root / "data" / Path(old).name
        if not path.is_file():
            raise FileNotFoundError(path)
        protocol["data"][key] = str(path)
    protocol["output_dir"] = str(destination / "results")
    protocol["checkpoint_dir"] = str(destination / "checkpoints")
    protocol["data_manifest"] = str(root / "data_manifest.json")
    protocol["reproduction_of_protocol_sha256"] = hashlib.sha256(original.read_bytes()).hexdigest()
    protocol["status"] = "reproduction"
    if args.threads is not None:
        if args.threads < 1:
            raise ValueError("threads must be positive")
        protocol["threads"] = args.threads
        protocol["runtime_selection"] = "Reproduction CPU thread count selected with --threads; consult the original protocol and benchmark for the measured experiment's runtime selection."
    protocol_path = destination / "protocol.json"
    content = json.dumps(protocol, indent=2) + "\n"
    if protocol_path.exists() and protocol_path.read_text() != content:
        raise RuntimeError("Existing reproduction protocol differs. Choose a fresh --destination.")
    protocol_path.write_text(content)
    print(f"Prepared {protocol_path}", flush=True)
    if args.mode == "prepare":
        return
    modes = ["verify", "train", "analyze", "report"] if args.mode == "all" else [args.mode]
    for mode in modes:
        if mode in {"verify", "train"}:
            command = [sys.executable, str(root / "train.py"), "--protocol", str(protocol_path), "--mode", mode]
            if mode == "verify":
                command += ["--summary-output", str(destination / "same_seed_control.json")]
        elif mode == "analyze":
            command = [sys.executable, str(root / "analyze.py"), "--protocol", str(protocol_path), "--output", str(destination / "analysis.json"), "--threads", str(protocol["threads"])]
        else:
            command = [sys.executable, str(root / "report.py"), "--root", str(destination)]
        print("Running:", " ".join(command), flush=True)
        subprocess.run(command, cwd=root, check=True)


if __name__ == "__main__":
    main()
