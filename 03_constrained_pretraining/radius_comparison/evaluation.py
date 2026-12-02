"""Deterministic byte-LM evaluation windows and training-only count baselines.

This module intentionally has no PyTorch dependency.  Every window supplies
``context_length`` next-byte predictions and is evaluated with fresh context.
The train/valid/test text bytes are never normalized or decoded and re-encoded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Mapping

import numpy as np


SPLITS = ("train", "valid", "test")
DEFAULT_COUNTS = {"train": 64, "valid": 64, "test": 256}
DEFAULT_CONTEXT_LENGTH = 128
VOCAB_SIZE = 256


def load_splits(data_dir: str | Path, verify: bool = True) -> dict[str, np.ndarray]:
    """Load exact source bytes as read-only uint8 arrays, verifying known hashes.

    The dataset manifest, when present, is ``data_dir.parent / dataset.json``.
    ``verify=True`` requires that manifest, rather than silently accepting a new
    dataset when a supposedly reproducible input has gone missing.
    """
    data_dir = Path(data_dir)
    manifest_path = data_dir.parent / "dataset.json"
    manifest = json.loads(manifest_path.read_text()) if verify else None
    result = {}
    for split in SPLITS:
        path = data_dir / f"{split}.txt"
        content = path.read_bytes()
        if manifest is not None:
            expected = manifest["resources"][split]
            digest = hashlib.sha256(content).hexdigest()
            if digest != expected["sha256"]:
                raise ValueError(f"SHA256 mismatch for {path}: {digest}")
            if len(content) != expected["bytes"]:
                raise ValueError(f"Byte count mismatch for {path}")
        result[split] = np.frombuffer(content, dtype=np.uint8)
    return result


def make_windows(
    raw: np.ndarray | bytes,
    context_length: int = DEFAULT_CONTEXT_LENGTH,
    count: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return int64 ``(inputs, labels, starts)`` at fixed evenly spaced offsets.

    Each input row is ``raw[start:start+C]`` and its label row is
    ``raw[start+1:start+C+1]``.  Complete C+1-byte spans must not overlap.  No
    labels are skipped, so a C-byte context supplies C scored next-byte labels.
    """
    if isinstance(raw, bytes):
        raw = np.frombuffer(raw, dtype=np.uint8)
    raw = np.asarray(raw)
    if raw.ndim != 1 or context_length < 1 or count < 1:
        raise ValueError("Expected one-dimensional bytes and positive length/count")
    span = context_length + 1
    if len(raw) < count * span:
        raise ValueError("Text is too short for the requested non-overlapping windows")
    starts = np.linspace(0, len(raw) - span, count, dtype=np.int64)
    if len(np.unique(starts)) != count:
        raise AssertionError("Evaluation window starts are not unique")
    if count > 1 and np.any(np.diff(starts) < span):
        raise AssertionError("Complete input/label spans overlap")
    positions = starts[:, None] + np.arange(span, dtype=np.int64)[None, :]
    blocks = np.asarray(raw[positions], dtype=np.int64)
    return blocks[:, :-1], blocks[:, 1:], starts


def evaluation_windows(
    splits: Mapping[str, np.ndarray],
    context_length: int = DEFAULT_CONTEXT_LENGTH,
    counts: Mapping[str, int] | None = None,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    counts = dict(DEFAULT_COUNTS if counts is None else counts)
    return {
        split: make_windows(splits[split], context_length, counts[split])
        for split in SPLITS
    }


def evaluation_protocol(
    splits: Mapping[str, np.ndarray],
    context_length: int = DEFAULT_CONTEXT_LENGTH,
    counts: Mapping[str, int] | None = None,
) -> dict:
    windows = evaluation_windows(splits, context_length, counts)
    return {
        "representation": "Unmodified UTF-8 bytes; IDs 0 through 255",
        "context_length": context_length,
        "start_rule": "np.linspace(0, len(raw) - context_length - 1, count, dtype=np.int64)",
        "context_reset": "Each window starts without any previous-window context",
        "scoring": "All context_length positions; label at start+j+1 for input position start+j",
        "selection": "Deterministic and independent of all model outputs",
        "roles": {
            "train": "Fixed training-loss diagnostic only",
            "valid": "Learning-rate/schedule selection and intermediate evaluation",
            "test": "Final frozen-protocol measurement; never choose hyperparameters from model test loss",
        },
        "splits": {
            split: {
                "source_bytes": int(len(splits[split])),
                "source_sha256": hashlib.sha256(splits[split].tobytes()).hexdigest(),
                "windows": int(len(starts)),
                "scored_bytes": int(len(starts) * context_length),
                "starts": starts.tolist(),
                "minimum_start_separation": int(np.diff(starts).min()) if len(starts) > 1 else None,
                "complete_spans_nonoverlapping": True,
            }
            for split, (_, _, starts) in windows.items()
        },
    }


def fit_count_baselines(
    train: np.ndarray,
    unigram_alpha: float = 1.0,
    bigram_alpha: float = 0.1,
) -> dict[str, np.ndarray]:
    """Fit smoothed unigram and bigram probabilities using training bytes only."""
    if unigram_alpha <= 0 or bigram_alpha <= 0:
        raise ValueError("Smoothing constants must be positive")
    unigram_counts = np.bincount(train, minlength=VOCAB_SIZE).astype(np.int64)
    bigram_counts = np.zeros(VOCAB_SIZE * VOCAB_SIZE, dtype=np.int64)
    chunk = 1_000_000
    for start in range(0, len(train) - 1, chunk):
        end = min(start + chunk, len(train) - 1)
        current = train[start:end].astype(np.int32)
        following = train[start + 1:end + 1].astype(np.int32)
        codes = current * VOCAB_SIZE + following
        bigram_counts += np.bincount(codes, minlength=VOCAB_SIZE * VOCAB_SIZE)
    bigram_counts = bigram_counts.reshape(VOCAB_SIZE, VOCAB_SIZE)
    unigram = (unigram_counts.astype(np.float64) + unigram_alpha)
    unigram /= unigram.sum()
    bigram = bigram_counts.astype(np.float64) + bigram_alpha
    bigram /= bigram.sum(axis=1, keepdims=True)
    if not np.isclose(unigram.sum(), 1.0) or not np.allclose(bigram.sum(1), 1.0):
        raise AssertionError("Count baseline probabilities are not normalized")
    return {"unigram": unigram, "bigram": bigram,
            "unigram_counts": unigram_counts, "bigram_counts": bigram_counts}


def baseline_metrics(
    splits: Mapping[str, np.ndarray],
    context_length: int = DEFAULT_CONTEXT_LENGTH,
    counts: Mapping[str, int] | None = None,
    unigram_alpha: float = 1.0,
    bigram_alpha: float = 0.1,
) -> dict:
    """Return scalar metrics and per-context losses at the model's exact positions.

    Per-context NLL arrays support paired context bootstrap comparisons later.
    The bigram baseline conditions on the input byte at each predicted position.
    """
    fitted = fit_count_baselines(splits["train"], unigram_alpha, bigram_alpha)
    windows = evaluation_windows(splits, context_length, counts)
    result = {
        "fit_split": "train",
        "unigram_laplace_alpha": unigram_alpha,
        "bigram_additive_alpha": bigram_alpha,
        "uniform_nats_per_byte": float(np.log(VOCAB_SIZE)),
        "train_byte_count": int(len(splits["train"])),
        "train_adjacent_pair_count": int(len(splits["train"]) - 1),
        "metrics": {},
        "context_losses": {},
    }
    for split, (x, y, _) in windows.items():
        result["metrics"][split] = {}
        result["context_losses"][split] = {}
        losses = {
            "unigram": -np.log(fitted["unigram"][y]),
            "bigram": -np.log(fitted["bigram"][x, y]),
        }
        predictions = {
            "unigram": np.full(y.shape, int(fitted["unigram"].argmax())),
            "bigram": fitted["bigram"].argmax(axis=1)[x],
        }
        for name, loss in losses.items():
            context_loss = loss.mean(axis=1)
            nll = float(context_loss.mean())
            result["metrics"][split][name] = {
                "nats_per_byte": nll,
                "bits_per_byte": nll / float(np.log(2.0)),
                "perplexity": float(np.exp(nll)),
                "next_byte_accuracy": float(np.mean(predictions[name] == y)),
                "windows": int(loss.shape[0]),
                "scored_bytes": int(loss.size),
            }
            result["context_losses"][split][name] = context_loss.tolist()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).parent / "data")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    splits = load_splits(args.data_dir)
    protocol = evaluation_protocol(splits)
    baselines = baseline_metrics(splits)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "evaluation_protocol.json").write_text(json.dumps(protocol, indent=2))
    (args.output_dir / "baselines.json").write_text(json.dumps(baselines, indent=2))
    arrays = {}
    for split in SPLITS:
        arrays[f"{split}_starts"] = np.asarray(protocol["splits"][split]["starts"], dtype=np.int64)
        for name in ("unigram", "bigram"):
            arrays[f"{split}_{name}"] = np.asarray(baselines["context_losses"][split][name])
    np.savez(args.output_dir / "baseline_context_losses.npz", **arrays)
    print(json.dumps({"protocol": {k: {"windows": v["windows"], "scored_bytes": v["scored_bytes"]}
                                  for k, v in protocol["splits"].items()},
                      "metrics": baselines["metrics"]}, indent=2))


if __name__ == "__main__":
    main()
