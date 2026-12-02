# Reproduction entry point

Follow the commands in [README.md](README.md). That guide covers the exact continuous 1% run, its unrestricted reference, the separate matched 1%-versus-10% comparison, and verification from saved checkpoints without training.

Use `python prepare.py` to recreate the omitted duplicate data paths. Use `python verify_bundle.py` to check the original records and norms, or `python verify_bundle.py --forward` to rescore the two final checkpoints. Fresh training writes to separate `rerun` directories.

This file is a packaging addition; the original experiment code and measured outputs are unchanged.
