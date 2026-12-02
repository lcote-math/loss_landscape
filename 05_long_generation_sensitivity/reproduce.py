#!/usr/bin/env python3
"""Packaging adapter: prepare a clean run directory, then run the original sources.

Recorded data are never overwritten. This adapter was not used for the original
measurements. --prepare-only does not download weights or perform inference.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys


def main():
    source = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True, help="New directory; must not already exist")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--run", action="store_true", help="Download pinned model and perform the full original experiment")
    parser.add_argument("--maximum", type=int, choices=[128, 512], default=512)
    args = parser.parse_args()
    work = args.work_dir.resolve()
    if work == source or work.is_relative_to(source / "perturbation_sensitivity"):
        parser.error("Choose a separate directory outside the recorded experiment sources")
    work.mkdir(parents=True, exist_ok=False)
    for filename in ["fetch_models.py", "CHECKPOINTS.json", "requirements.txt"]:
        shutil.copy2(source / filename, work / filename)
    original = source / "perturbation_sensitivity"
    target = work / "perturbation_sensitivity"
    target.mkdir()
    for path in original.glob("*.py"):
        shutil.copy2(path, target / path.name)
    for filename in ["experiment_protocol.json", "experiment_protocol512.json", "base_model_manifest.json"]:
        shutil.copy2(original / filename, target / filename)
    for run in ["run", "run512"]:
        (target / run).mkdir()
        shutil.copy2(original / run / "experiment.py", target / run / "experiment.py")
    # Included tokenizer/config assets are reused, but the omitted public weights
    # are fetched and checksum-verified by the first command below.
    shutil.copytree(source / "models", work / "models")
    scripts = ["inspect_base.py", "run/experiment.py", "analyze_results.py", "plot_results.py", "build_report.py"]
    if args.maximum == 512:
        scripts += ["run512/experiment.py", "analyze_results512.py", "plot_results512.py", "build_report512.py"]
    commands = [[sys.executable, str(work / "fetch_models.py")]]
    commands += [[sys.executable, str(target / script)] for script in scripts]
    plan = {"status": "prepared", "original_measurements_copied": False,
            "manual_semantic_reviews_copied": False,
            "commands": commands,
            "notes": ["Use the requirements file and Python 3.12 reference environment.",
                      "The 512-token extension follows a newly regenerated 128-token run.",
                      "Original semantic reviews remain in the delivered evidence folder and must not be assigned to fresh trajectories automatically."]}
    (work / "REPRODUCTION_PLAN.json").write_text(json.dumps(plan, indent=2) + "\n")
    print(json.dumps(plan, indent=2), flush=True)
    if args.prepare_only:
        return
    for command in commands:
        subprocess.run(command, cwd=work, check=True)
    print("Completed fresh reproduction in", work, flush=True)


if __name__ == "__main__":
    main()
