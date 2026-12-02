"""Prepare the fixed-data, initialization-only WikiText-2 experiment."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", required=True)
    p.add_argument("--validation", required=True)
    p.add_argument("--test", required=True)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    a = p.parse_args()
    root = a.root.resolve()
    data = root / "data"
    data.mkdir(parents=True, exist_ok=True)
    context, steps, batch_size = 128, 2000, 16
    paths, arrays, manifest = {}, {}, {}
    ids = {"train": "libfile_08981bc709ac81919315a6326104d77f", "validation": "libfile_5b697635d9a08191a9ce2c061a9023a8", "test": "libfile_c5dd4cedd9288191b73042db8526d174"}
    for split in ("train", "validation", "test"):
        source = Path(getattr(a, split))
        arrays[split] = np.frombuffer(source.read_bytes(), dtype=np.uint8).copy()
        destination = data / (split + ".npy")
        np.save(destination, arrays[split], allow_pickle=False)
        paths[split] = str(destination)
        manifest[split] = {"original_name": source.name, "bytes": source.stat().st_size, "raw_sha256": sha256(source), "array_sha256": sha256(destination), "library_file_id": ids[split]}

    def save(name, value):
        path = data / (name + ".npy")
        np.save(path, np.asarray(value, dtype=np.int64), allow_pickle=False)
        paths[name] = str(path)
        manifest[name] = {"shape": list(np.shape(value)), "sha256": sha256(path)}

    rng = np.random.default_rng(18001)
    save("batch_starts", rng.integers(0, len(arrays["train"]) - context, size=(steps, batch_size)))
    rng = np.random.default_rng(18002)
    save("train_eval_starts", rng.integers(0, len(arrays["train"]) - context, size=256))
    validation_full = np.arange(0, len(arrays["validation"]) - context, context)
    test_full = np.arange(0, len(arrays["test"]) - context, context)
    save("validation_final_starts", validation_full)
    save("test_eval_starts", test_full)
    save("validation_eval_starts", validation_full[np.linspace(0, len(validation_full) - 1, 512, dtype=int)])
    save("function_probe_starts", validation_full[np.linspace(0, len(validation_full) - 1, 64, dtype=int)])
    manifest["evaluation"] = {"context_length": context, "curve_validation_target_bytes": 512 * context, "final_validation_target_bytes": len(validation_full) * context, "final_test_target_bytes": len(test_full) * context, "function_probe_target_positions": 64 * context, "full_split_evaluation": "Nonoverlapping blocks of 128 target bytes, each with its immediately preceding input byte. Model context resets per block; a final incomplete target block is omitted."}
    (root / "data_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    protocol = {
        "experiment_id": "wikitext2_initialization_only_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "provisional_runtime_benchmark_only",
        "question": "At fixed architecture, training examples/order, and optimizer settings, do independent standard random initializations yield similar held-out loss but different parameter vectors after the same update budget?",
        "output_dir": str(root / "results"),
        "checkpoint_dir": str(root / "checkpoints"),
        "data": paths,
        "data_manifest": str(root / "data_manifest.json"),
        "models": [
            {"name": "small", "d_model": 96, "n_layers": 2, "n_heads": 4, "context_length": context},
            {"name": "large", "d_model": 128, "n_layers": 4, "n_heads": 4, "context_length": context},
        ],
        "seeds": [101, 202, 303, 404, 505],
        "steps": steps,
        "milestones": [0, 50, 100, 250, 500, 1000, 2000],
        "batch_size": batch_size,
        "eval_batch_size": 32,
        "threads": 4,
        "optimizer": {"learning_rate": 0.001, "betas": [0.9, 0.95], "eps": 1e-8, "weight_decay": 0.01, "grad_clip": 1.0, "warmup_steps": 100, "min_lr_ratio": 0.1},
        "dtype": "float32",
        "tokenizer": "UTF-8 raw bytes, vocabulary 0..255, no fitted tokenizer, no added special tokens",
        "randomness_control": {"varied": "Gaussian matrix initialization seed only; norm scales are all initially 1 and biases 0", "training_batch_seed": 18001, "train_eval_seed": 18002, "dropout": 0, "deterministic_algorithms": True, "same_data_between_sizes": True},
        "primary_loss": "Mean held-out next-byte cross entropy in natural logarithms (nats/byte); final full validation split is primary, untouched test split corroborates.",
        "descriptive_tolerance": {"max_minus_min_loss_nats_per_byte": 0.02, "interpretation": "Chosen before production as a descriptive, practical tolerance, approximately 2.02% max/min byte perplexity ratio. It is not a statistical test or a universal standard; report actual spread even if it exceeds this tolerance."},
        "parameter_norm": "Global flattened Euclidean norm across unique learned parameters including all biases/norm scales, tied token/output matrix counted once. Own-initialization movement uses own initial norm; endpoint pairwise directional distances use the explicitly named reference endpoint norm.",
        "function_metrics": "At the same 8,192 fixed held-out byte prefixes, compare complete 256-byte conditional distributions using symmetric KL, Jensen-Shannon divergence, total variation, and argmax agreement. These are conditional one-step metrics, not free-generation trajectory KL.",
        "limitations": ["Tiny byte language models on one dataset, not a billion-parameter LLM experiment.", "Five seeds per architecture; descriptive sample evidence does not establish exact independence or uniformity over initializations.", "All seeds are draws from one initialization distribution; changing initialization scale or architecture is a different question.", "Weight distances are in the original coordinates without symmetry alignment.", "Fixed finite training budget; no assertion of optimization to a global optimum."],
    }
    (root / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    print(json.dumps({"root": str(root), "manifest": manifest, "planned_tokens_per_run": steps * batch_size * context}, indent=2))


if __name__ == "__main__":
    main()
