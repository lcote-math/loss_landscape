"""Package the completed, audited seed experiment with exact data/checkpoints."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import zipfile


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    root = Path(__file__).resolve().parent
    protocol = json.loads((root / "protocol.json").read_text())
    complete = json.loads((root / "results" / "all_runs.json").read_text())
    analysis = json.loads((root / "analysis.json").read_text())
    expected = len(protocol["seeds"]) * len(protocol["models"])
    if not complete["completed"] or len(complete["runs"]) != expected:
        raise RuntimeError("Not all prescribed training runs have completed")
    if not all(analysis["provenance"]["checks"].values()):
        raise RuntimeError("Analysis audit incomplete")
    # Give the standalone user-facing JSON a recognizable name while retaining
    # analysis.json as the reproducible scripts' canonical input/output.
    (root / "initialization_study_results.json").write_bytes((root / "analysis.json").read_bytes())
    root_names = [
        "model.py", "train.py", "analyze.py", "report.py", "reproduce.py",
        "prepare_data.py", "package_experiment.py", "requirements.txt", "README.txt",
        "protocol.json", "data_manifest.json", "benchmark.json", "same_seed_control.json",
        "causality_audit.json", "final_independent_audit.json", "analysis.json", "initialization_study_results.json", "initialization_study_report.html",
        "initialization_study.png", "initialization_study.svg", "production.log",
    ]
    files = [root / name for name in root_names]
    files += sorted((root / "data").glob("*.npy"))
    files += sorted(p for p in (root / "results").rglob("*") if p.is_file() and p.suffix in {".json", ".jsonl", ".npz"})
    files += sorted((root / "checkpoints").rglob("*.pt"))
    missing = [str(p) for p in files if not p.is_file()]
    if missing:
        raise FileNotFoundError(missing)
    manifest = {
        "experiment_id": protocol["experiment_id"],
        "completed_training_runs": expected,
        "contents": [{"path": str(p.relative_to(root)), "bytes": p.stat().st_size, "sha256": sha256(p)} for p in files],
        "omitted_duplicate_files": "Initial/final .unique_parameters.npz copies are omitted because exactly the same unique tensors are present in their .pt checkpoints.",
        "reproduction": "Unpack; install requirements.txt; run python reproduce.py --mode all. All exact dataset arrays and selections are included.",
    }
    manifest_path = root / "experiment_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    archive_path = root / "initialization_study_experiment.zip"
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in files + [manifest_path]:
            archive.write(path, arcname=str(Path("initialization_study") / path.relative_to(root)))
    with zipfile.ZipFile(archive_path) as archive:
        bad = archive.testzip()
        if bad is not None:
            raise RuntimeError(f"Archive CRC failure: {bad}")
    receipt = {"archive": str(archive_path), "bytes": archive_path.stat().st_size, "sha256": sha256(archive_path), "files": len(files) + 1, "uncompressed_bytes": sum(p.stat().st_size for p in files) + manifest_path.stat().st_size}
    (root / "package_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
