"""Independent endpoint, learning-curve, and function analysis for the seed study.

Run only after every prescribed training run has completed::

    python analyze.py --root . --threads 4

The protocol and all input/checkpoint identities are checked before analysis.
Parameter distances include every unique learned tensor and count the tied
embedding/output matrix once. All functional comparisons use exactly the same
held-out prefixes and sum over all 256 possible next bytes.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import time
from typing import Any

import numpy as np
import torch

from model import ByteTransformer, ModelConfig


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def save_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def resolve_path(root: Path, value: str, fallback: Path | None = None) -> Path:
    """Use recorded paths, or their portable equivalents after unpacking."""
    candidate = Path(value)
    if not candidate.is_absolute():
        candidate = root / candidate
    if candidate.exists():
        return candidate
    if fallback is not None and fallback.exists():
        return fallback
    raise FileNotFoundError(candidate)


def stats(values: list[float]) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or len(array) == 0 or not np.isfinite(array).all():
        raise ValueError("Statistics require a finite, nonempty vector")
    return {
        "mean": float(array.mean()),
        "std": float(array.std(ddof=1)) if len(array) > 1 else 0.0,
        "min": float(array.min()),
        "max": float(array.max()),
        "range": float(np.ptp(array)),
        "count": len(array),
        "values": array.tolist(),
    }


def assert_close(actual: float, expected: float, label: str, atol: float = 1e-9) -> None:
    if not math.isclose(actual, expected, rel_tol=1e-10, abs_tol=atol):
        raise AssertionError(f"{label}: {actual} != {expected}")


def target_counts(corpus: np.ndarray, starts: np.ndarray, length: int) -> np.ndarray:
    counts = np.zeros(256, dtype=np.int64)
    offsets = np.arange(1, length + 1, dtype=np.int64)
    for begin in range(0, len(starts), 256):
        indices = np.asarray(starts[begin:begin + 256], dtype=np.int64)[:, None] + offsets
        counts += np.bincount(np.asarray(corpus[indices]).ravel(), minlength=256)
    return counts


def load_and_validate_data(root: Path, protocol: dict[str, Any]) -> tuple[dict[str, np.ndarray], dict[str, Any], dict[str, Any]]:
    manifest_path = resolve_path(root, protocol["data_manifest"], root / "data_manifest.json")
    manifest = read_json(manifest_path)
    data: dict[str, np.ndarray] = {}
    hashes: dict[str, str] = {}
    context_lengths = {entry.get("context_length", 128) for entry in protocol["models"]}
    if len(context_lengths) != 1:
        raise AssertionError("This analysis requires a common context length")
    length = next(iter(context_lengths))
    for name, value in protocol["data"].items():
        path = resolve_path(root, value, root / "data" / Path(value).name)
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        digest = sha256(path)
        expected = manifest[name].get("array_sha256", manifest[name].get("sha256"))
        if digest != expected:
            raise AssertionError(f"Data hash mismatch: {name}")
        if name in ("train", "validation", "test"):
            if array.ndim != 1 or array.dtype != np.uint8 or len(array) != manifest[name]["bytes"]:
                raise AssertionError(f"Invalid byte corpus: {name}")
            if hashlib.sha256(np.asarray(array).tobytes()).hexdigest() != manifest[name]["raw_sha256"]:
                raise AssertionError(f"Raw bytes do not match attached source: {name}")
        elif list(array.shape) != manifest[name]["shape"]:
            raise AssertionError(f"Data shape mismatch: {name}")
        data[name] = array
        hashes[name] = digest
    if data["batch_starts"].shape != (protocol["steps"], protocol["batch_size"]):
        raise AssertionError("Batch index schedule shape mismatch")
    index_to_corpus = {
        "batch_starts": "train", "train_eval_starts": "train",
        "validation_eval_starts": "validation", "validation_final_starts": "validation",
        "test_eval_starts": "test", "function_probe_starts": "validation",
    }
    for key, split in index_to_corpus.items():
        starts = data[key]
        if not np.issubdtype(starts.dtype, np.integer) or not starts.size:
            raise AssertionError(f"Invalid starts: {key}")
        if int(starts.min()) < 0 or int(starts.max()) + length >= len(data[split]):
            raise AssertionError(f"Window outside corpus: {key}")
    for key in ("validation_final_starts", "test_eval_starts"):
        if not np.array_equal(data[key], np.arange(len(data[key]), dtype=np.int64) * length):
            raise AssertionError(f"Final evaluation does not use consecutive nonoverlapping blocks: {key}")
    return data, manifest, {"data_sha256": hashes, "data_manifest_sha256": sha256(manifest_path)}


def baseline_results(data: dict[str, np.ndarray], length: int) -> dict[str, Any]:
    training_counts = np.bincount(np.asarray(data["train"]), minlength=256)
    probabilities = (training_counts + 1.0) / (training_counts.sum() + 256.0)
    losses = -np.log(probabilities)
    mapping = {
        "train_probe": ("train", "train_eval_starts"),
        "validation_curve": ("validation", "validation_eval_starts"),
        "validation_full": ("validation", "validation_final_starts"),
        "test": ("test", "test_eval_starts"),
        "function_probe": ("validation", "function_probe_starts"),
    }
    result: dict[str, Any] = {
        "uniform_nats_per_byte": math.log(256.0),
        "unigram_definition": "All training-split byte counts, add-one smoothing; one fixed next-byte distribution independent of the prefix. Counts use the whole training corpus, whereas neural models see the prescribed sampled windows.",
        "training_byte_counts": training_counts.tolist(),
        "unigram_probabilities": probabilities.tolist(),
        "unigram": {},
    }
    for label, (split, start_key) in mapping.items():
        counts = target_counts(data[split], data[start_key], length)
        loss = float(np.dot(counts, losses) / counts.sum())
        result["unigram"][label] = {
            "nats_per_byte": loss, "perplexity_per_byte": math.exp(loss),
            "target_bytes": int(counts.sum()), "windows": len(data[start_key]),
        }
    return result


def validate_loss_arrays(root: Path, run_dir: Path, metric: dict[str, Any], starts: np.ndarray, length: int) -> None:
    path = resolve_path(root, metric["loss_arrays_path"], run_dir / Path(metric["loss_arrays_path"]).name)
    with np.load(path, allow_pickle=False) as archive:
        losses = archive["token_nll"]
        if losses.shape != (len(starts), length) or not np.isfinite(losses).all():
            raise AssertionError(f"Invalid token loss array: {path}")
        if not np.array_equal(archive["starts"], starts):
            raise AssertionError(f"Different evaluation histories: {path}")
        assert_close(float(losses.mean(dtype=np.float64)), metric["nats_per_byte"], f"Recorded loss {path}")
        if not np.array_equal(archive["window_mean_nll"], losses.mean(axis=1, dtype=np.float64)):
            raise AssertionError(f"Window means mismatch: {path}")
        if int(metric["target_bytes"]) != losses.size or int(metric["windows"]) != len(starts):
            raise AssertionError(f"Evaluation denominator mismatch: {path}")
    assert_close(math.exp(metric["nats_per_byte"]), metric["perplexity_per_byte"], "Perplexity")


def validate_training_log(path: Path, steps: int, expected_milestones: list[int]) -> dict[str, Any]:
    update_numbers = []
    milestone_numbers = []
    rates = []
    with path.open() as handle:
        for line in handle:
            record = json.loads(line)
            if record["event"] == "update":
                update_numbers.append(record["step"])
                rates.append(record["learning_rate"])
                if not all(math.isfinite(record[key]) for key in ("loss", "learning_rate", "unclipped_gradient_norm")):
                    raise AssertionError(f"Non-finite training log: {path}")
            elif record["event"] == "milestone":
                milestone_numbers.append(record["step"])
    if update_numbers != list(range(1, steps + 1)):
        raise AssertionError(f"Missing, repeated or out-of-order optimizer updates: {path}")
    if milestone_numbers != expected_milestones:
        raise AssertionError(f"Wrong milestone sequence: {path}")
    return {
        "updates_checked": len(update_numbers),
        "milestones_checked": len(milestone_numbers),
        "learning_rate_schedule_sha256": hashlib.sha256(np.asarray(rates, dtype="<f8").tobytes()).hexdigest(),
        "training_log_sha256": sha256(path),
    }


def flatten_checkpoint(
    path: Path, config: dict[str, Any], names_shapes: list[tuple[str, tuple[int, ...]]],
    seed: int, step: int, protocol_hash: str,
) -> tuple[torch.Tensor, dict[str, Any]]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["seed"] != seed or checkpoint["step"] != step:
        raise AssertionError(f"Checkpoint identity mismatch: {path}")
    if checkpoint["protocol_sha256"] != protocol_hash or checkpoint["model_config"] != config:
        raise AssertionError(f"Checkpoint protocol/config mismatch: {path}")
    state = checkpoint["state_dict"]
    names = [entry[0] for entry in names_shapes]
    if set(state) != set(names):
        raise AssertionError(f"Checkpoint does not contain exactly the expected unique parameters: {path}")
    tensors = []
    digest = hashlib.sha256()
    for name, shape in names_shapes:
        tensor = state[name].detach().cpu().contiguous()
        if tuple(tensor.shape) != shape or tensor.dtype != torch.float32 or not torch.isfinite(tensor).all():
            raise AssertionError(f"Invalid parameter {name}: {path}")
        digest.update(name.encode("utf-8") + b"\x00")
        digest.update(str(shape).encode("ascii") + b"\x00")
        digest.update(tensor.numpy().tobytes())
        tensors.append(tensor.double().view(-1))
    vector = torch.cat(tensors)
    return vector, {"checkpoint_sha256": sha256(path), "parameter_sha256": digest.hexdigest()}


def pair_metrics(a: torch.Tensor, b: torch.Tensor) -> dict[str, float]:
    norm_a = float(a.norm())
    norm_b = float(b.norm())
    distance = float((a - b).norm())
    return {
        "absolute_l2": distance,
        "relative_to_a": distance / norm_a,
        "relative_to_b": distance / norm_b,
        "cosine_similarity": float(torch.dot(a, b)) / (norm_a * norm_b),
    }


@torch.no_grad()
def function_comparisons(
    config: dict[str, Any], checkpoint_paths: dict[int, Path], seeds: list[int],
    data: dict[str, np.ndarray], batch_size: int,
) -> dict[str, Any]:
    starts = data["function_probe_starts"]
    corpus = data["validation"]
    length = config["context_length"]
    offset = np.arange(length + 1, dtype=np.int64)
    all_log_probs = []
    per_seed = []
    labels = []
    for seed in seeds:
        model = ByteTransformer(ModelConfig(**config))
        checkpoint = torch.load(checkpoint_paths[seed], map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        model.eval()
        output = []
        seed_labels = []
        for begin in range(0, len(starts), batch_size):
            indices = np.asarray(starts[begin:begin + batch_size], dtype=np.int64)[:, None] + offset
            tokens = torch.from_numpy(np.asarray(corpus[indices], dtype=np.int64))
            logits = model(tokens[:, :-1])
            output.append(logits.double().log_softmax(dim=-1).reshape(-1, 256))
            seed_labels.append(tokens[:, 1:].reshape(-1))
        log_probs = torch.cat(output)
        y = torch.cat(seed_labels)
        if labels and not torch.equal(labels[0], y):
            raise AssertionError("Functional comparison used different target positions")
        labels.append(y)
        p = log_probs.exp()
        if not torch.allclose(p.sum(dim=-1), torch.ones(len(p), dtype=torch.float64), rtol=0.0, atol=1e-12):
            raise AssertionError("Conditional distributions are not normalized")
        nll = -log_probs.gather(1, y[:, None]).mean()
        entropy = -(p * log_probs).sum(dim=-1).mean()
        per_seed.append({
            "seed": seed, "nats_per_byte": float(nll), "entropy_nats": float(entropy),
            "byte_top1_accuracy": float((log_probs.argmax(dim=-1) == y).double().mean()),
        })
        all_log_probs.append(log_probs)
    pairs = []
    for i, seed_a in enumerate(seeds):
        for j in range(i + 1, len(seeds)):
            seed_b = seeds[j]
            lp, lq = all_log_probs[i], all_log_probs[j]
            p, q = lp.exp(), lq.exp()
            log_mix = torch.logaddexp(lp, lq) - math.log(2.0)
            kl_ab = (p * (lp - lq)).sum(dim=-1)
            kl_ba = (q * (lq - lp)).sum(dim=-1)
            js = 0.5 * ((p * (lp - log_mix)).sum(dim=-1) + (q * (lq - log_mix)).sum(dim=-1))
            tv = 0.5 * (p - q).abs().sum(dim=-1)
            if min(float(kl_ab.min()), float(kl_ba.min()), float(js.min()), float(tv.min())) < -1e-11:
                raise AssertionError("Negative conditional divergence beyond numerical tolerance")
            row = {
                "seed_a": seed_a, "seed_b": seed_b,
                "kl_a_to_b_nats": float(kl_ab.mean()), "kl_b_to_a_nats": float(kl_ba.mean()),
                "symmetric_kl_nats": float((0.5 * (kl_ab + kl_ba)).mean()),
                "js_nats": float(js.mean()), "tv": float(tv.mean()),
                "top1_agreement": float((lp.argmax(dim=-1) == lq.argmax(dim=-1)).double().mean()),
                "js_nats_prefix_quantiles": {str(qt): float(torch.quantile(js, qt)) for qt in (0.0, 0.5, 0.9, 0.99, 1.0)},
                "tv_prefix_quantiles": {str(qt): float(torch.quantile(tv, qt)) for qt in (0.0, 0.5, 0.9, 0.99, 1.0)},
            }
            pairs.append(row)
    fields = ["kl_a_to_b_nats", "kl_b_to_a_nats", "symmetric_kl_nats", "js_nats", "tv", "top1_agreement"]
    return {
        "windows": len(starts), "positions": len(starts) * length,
        "vocabulary_size": 256, "per_seed": per_seed, "pairs": pairs,
        "aggregates": {field: stats([row[field] for row in pairs]) for field in fields},
        "definition": "Every pair is evaluated on the same held-out text prefixes. Per-position distributions cover all 256 bytes. KL(a||b) is sum_v p_a(v) log[p_a(v)/p_b(v)]. Symmetric KL is half the sum of both KL orientations; JS is half KL(a||m)+half KL(b||m), with m=(p_a+p_b)/2. TV is half the L1 distance. All reported main metrics average over the fixed 8192 prefixes. These are one-step conditional metrics, not trajectory divergences.",
        "pair_dependence_note": "The ten model pairs share five models and are not ten independent experimental replicates.",
    }


def analyze_architecture(
    root: Path, protocol: dict[str, Any], protocol_hash: str,
    config_entry: dict[str, Any], data: dict[str, np.ndarray], skip_functions: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    config = asdict(ModelConfig(**config_entry))
    model = ByteTransformer(ModelConfig(**config))
    names_shapes = [(name, tuple(parameter.shape)) for name, parameter in model.named_parameters(remove_duplicate=True)]
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    del model
    seeds = protocol["seeds"]
    expected_steps = sorted(set([0, protocol["steps"]] + protocol["milestones"]))
    length = config["context_length"]
    tolerance = protocol["descriptive_tolerance"]["max_minus_min_loss_nats_per_byte"]
    records: dict[int, dict[str, Any]] = {}
    checkpoint_paths: dict[int, dict[int, Path]] = {}
    run_summaries = []
    audits = []
    for seed in seeds:
        recorded_dir = Path(protocol["output_dir"]) / config["name"] / f"seed_{seed}"
        run_dir = recorded_dir if recorded_dir.exists() else root / "results" / config["name"] / f"seed_{seed}"
        result_path = run_dir / "result.json"
        result = read_json(result_path)
        if not result["completed"] or result["protocol_sha256"] != protocol_hash:
            raise AssertionError(f"Incomplete run or protocol mismatch: {result_path}")
        if result["seed"] != seed or result["model_config"] != config or result["parameter_count"] != parameter_count:
            raise AssertionError(f"Run identity mismatch: {result_path}")
        rows = result["milestones"]
        if [row["step"] for row in rows] != expected_steps:
            raise AssertionError(f"Milestone mismatch: {result_path}")
        if result["training_target_bytes"] != protocol["steps"] * protocol["batch_size"] * length:
            raise AssertionError(f"Training exposure mismatch: {result_path}")
        curve = []
        paths = {}
        for row in rows:
            step = row["step"]
            validate_loss_arrays(root, run_dir, row["validation"], data["validation_eval_starts"], length)
            validate_loss_arrays(root, run_dir, row["train_probe"], data["train_eval_starts"], length)
            curve.append({"step": step, "validation_loss": row["validation"]["nats_per_byte"], "train_probe_loss": row["train_probe"]["nats_per_byte"]})
            fallback = root / "checkpoints" / config["name"] / f"seed_{seed}" / f"step_{step:06d}.pt"
            paths[step] = resolve_path(root, row["checkpoint_path"], fallback)
        validate_loss_arrays(root, run_dir, result["final_full_validation"], data["validation_final_starts"], length)
        validate_loss_arrays(root, run_dir, result["final_test"], data["test_eval_starts"], length)
        audit = validate_training_log(run_dir / "training_log.jsonl", protocol["steps"], expected_steps)
        audit.update({"model": config["name"], "seed": seed, "result_sha256": sha256(result_path)})
        audits.append(audit)
        records[seed] = result
        checkpoint_paths[seed] = paths
        run_summaries.append({
            "seed": seed, "curve": curve,
            "final": {
                "validation_full_loss": result["final_full_validation"]["nats_per_byte"],
                "test_loss": result["final_test"]["nats_per_byte"],
                "validation_curve_loss": curve[-1]["validation_loss"],
                "train_probe_loss": curve[-1]["train_probe_loss"],
                "validation_full_perplexity": result["final_full_validation"]["perplexity_per_byte"],
                "test_perplexity": result["final_test"]["perplexity_per_byte"],
            },
            "norm_history": [],
            "training_seconds": result["training_seconds"], "elapsed_seconds": result["elapsed_seconds"],
            "training_target_bytes": result["training_target_bytes"],
        })
    learning_curve = []
    initial_mean_loss = float(np.mean([records[s]["milestones"][0]["validation"]["nats_per_byte"] for s in seeds]))
    for index, step in enumerate(expected_steps):
        val = stats([records[s]["milestones"][index]["validation"]["nats_per_byte"] for s in seeds])
        training = stats([records[s]["milestones"][index]["train_probe"]["nats_per_byte"] for s in seeds])
        improvement = initial_mean_loss - val["mean"]
        learning_curve.append({
            "step": step, "validation_loss": val, "train_probe_loss": training,
            "mean_learning_gain": improvement,
            "spread_fraction_learning_gain": val["range"] / improvement if improvement > 0 else None,
            "within_descriptive_tolerance": val["range"] <= tolerance,
        })
    final_loss_summary = {}
    for label, key in [("validation_full", "validation_full_loss"), ("test", "test_loss"), ("validation_curve", "validation_curve_loss"), ("train_probe", "train_probe_loss")]:
        summary = stats([run["final"][key] for run in run_summaries])
        summary["within_descriptive_tolerance"] = summary["range"] <= tolerance
        summary["max_min_perplexity_ratio"] = math.exp(summary["range"])
        final_loss_summary[label] = summary
    initial_vectors: dict[int, torch.Tensor] = {}
    initial_pair_distances: dict[tuple[int, int], float] = {}
    weight_checkpoints = []
    checkpoint_audits = []
    for index, step in enumerate(expected_steps):
        vectors = {}
        for seed_index, seed in enumerate(seeds):
            vector, identity = flatten_checkpoint(checkpoint_paths[seed][step], config, names_shapes, seed, step, protocol_hash)
            vectors[seed] = vector
            row = records[seed]["milestones"][index]
            norm = float(vector.norm())
            if identity["parameter_sha256"] != row["parameters"]["parameter_sha256"]:
                raise AssertionError("Checkpoint parameter digest differs from training record")
            assert_close(norm, row["parameters"]["norm"], "Independently recomputed norm")
            if step == 0:
                initial_vectors[seed] = vector
            initial = initial_vectors[seed]
            distance = float((vector - initial).norm())
            initial_norm = float(initial.norm())
            relative = distance / initial_norm
            assert_close(relative, row["movement"]["relative_to_own_initial_norm"], "Independently recomputed displacement")
            run_summaries[seed_index]["norm_history"].append({
                "step": step, "norm": norm, "own_initial_absolute_displacement": distance,
                "own_initial_relative_displacement": relative,
            })
            checkpoint_audits.append({"model": config["name"], "seed": seed, "step": step, **identity})
        if len({entry["parameter_sha256"] for entry in checkpoint_audits if entry["step"] == step}) != len(seeds):
            raise AssertionError("Two supposedly different initialization runs have identical parameters")
        pairs = []
        for i, seed_a in enumerate(seeds):
            for seed_b in seeds[i + 1:]:
                metrics = pair_metrics(vectors[seed_a], vectors[seed_b])
                if step == 0:
                    initial_pair_distances[(seed_a, seed_b)] = metrics["absolute_l2"]
                initial_distance = initial_pair_distances[(seed_a, seed_b)]
                pairs.append({
                    "seed_a": seed_a, "seed_b": seed_b, **metrics,
                    "initial_absolute_l2": initial_distance,
                    "distance_ratio_to_initial": metrics["absolute_l2"] / initial_distance,
                })
        aggregate_fields = ["absolute_l2", "relative_to_a", "relative_to_b", "cosine_similarity", "distance_ratio_to_initial"]
        weight_checkpoints.append({
            "step": step, "pairs": pairs,
            "aggregates": {field: stats([pair[field] for pair in pairs]) for field in aggregate_fields},
        })
    final_vectors = vectors
    for run in run_summaries:
        run["initial_norm"] = run["norm_history"][0]["norm"]
        run["final_norm"] = run["norm_history"][-1]["norm"]
        run["own_initial_relative_displacement"] = run["norm_history"][-1]["own_initial_relative_displacement"]
    reference_seed = seeds[0]
    reference = final_vectors[reference_seed]
    final_distances_from_reference = []
    for seed in seeds:
        metrics = pair_metrics(reference, final_vectors[seed])
        final_distances_from_reference.append({
            "seed": seed, "absolute_l2": metrics["absolute_l2"],
            "relative_to_reference": metrics["relative_to_a"],
            "cosine_similarity": metrics["cosine_similarity"],
        })
    output = {
        "name": config["name"], "config": config, "parameter_count": parameter_count,
        "unique_tensor_count": len(names_shapes), "seeds": seeds,
        "runs": run_summaries, "learning_curve": learning_curve,
        "final_loss_summary": final_loss_summary,
        "weight_comparisons": {
            "per_checkpoint": weight_checkpoints,
            "reference_seed": reference_seed,
            "final_distances_from_reference": final_distances_from_reference,
            "norm_definition": "Euclidean norm of all unique learned parameters including biases and normalization gains; the token/output embedding is counted once. Pairwise relative_to_a uses the norm of seed_a at that checkpoint, and relative_to_b uses seed_b. No permutation or other symmetry alignment is applied.",
        },
        "checkpoint_audits": checkpoint_audits,
        "function_comparisons": None,
    }
    if not skip_functions:
        output["function_comparisons"] = function_comparisons(
            config, {seed: checkpoint_paths[seed][protocol["steps"]] for seed in seeds},
            seeds, data, protocol["eval_batch_size"],
        )
    return output, audits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--protocol", type=Path, default=None)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--skip-functions", action="store_true", help="Omit final-model inference; mark the functional section unavailable")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if args.root is not None:
        root = args.root.resolve()
    elif args.protocol is not None:
        root = args.protocol.resolve().parent
    else:
        root = Path(__file__).resolve().parent
    started = time.monotonic()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    protocol_path = args.protocol.resolve() if args.protocol else root / "protocol.json"
    protocol = read_json(protocol_path)
    protocol_hash = sha256(protocol_path)
    data, manifest, data_provenance = load_and_validate_data(root, protocol)
    runtime_path = resolve_path(root, str(Path(protocol["output_dir"]) / "runtime.json"), root / "results" / "runtime.json")
    runtime = read_json(runtime_path)
    if runtime["protocol_sha256"] != protocol_hash or not runtime["deterministic_algorithms"]:
        raise AssertionError("Training runtime protocol/determinism mismatch")
    if runtime.get("data_manifest_sha256") != data_provenance["data_manifest_sha256"]:
        raise AssertionError("Data manifest changed after production began")
    source_directory = Path(__file__).resolve().parent
    source_hashes = {name: sha256(source_directory / name) for name in ("model.py", "train.py", "analyze.py")}
    for name in ("model.py", "train.py"):
        if runtime.get("source_sha256", {}).get(name) != source_hashes[name]:
            raise AssertionError(f"Training source changed after runtime was recorded: {name}")
    control_records = {}
    same_seed_path = root / "same_seed_control.json"
    if same_seed_path.exists():
        controls = read_json(same_seed_path)
        if any(not entry["bitwise_identical_parameters"] or not entry["identical_training_losses"] or entry["maximum_absolute_parameter_difference"] != 0.0 for entry in controls["same_seed_controls"]):
            raise AssertionError("Recorded same-seed reproducibility control failed")
        control_records["same_seed"] = {"sha256": sha256(same_seed_path), "result": controls}
    causality_path = root / "causality_audit.json"
    if causality_path.exists():
        causality = json.loads(causality_path.read_text())
        if any(entry["causal_future_byte_invariance_max_logit_difference"] != 0.0 for entry in causality):
            raise AssertionError("Recorded future-byte invariance control failed")
        control_records["causality"] = {"sha256": sha256(causality_path), "result": causality}
    architectures = []
    all_run_audits = []
    for config in protocol["models"]:
        print(json.dumps({"event": "analysis_start", "architecture": config["name"]}), flush=True)
        result, audits = analyze_architecture(root, protocol, protocol_hash, config, data, args.skip_functions)
        architectures.append(result)
        all_run_audits.extend(audits)
        print(json.dumps({"event": "analysis_architecture_complete", "architecture": config["name"], "final_validation_mean": result["final_loss_summary"]["validation_full"]["mean"], "final_validation_range": result["final_loss_summary"]["validation_full"]["range"]}), flush=True)
    schedule_hashes = {entry["learning_rate_schedule_sha256"] for entry in all_run_audits}
    if len(schedule_hashes) != 1:
        raise AssertionError("Runs did not use an identical learning-rate sequence")
    length = protocol["models"][0]["context_length"]
    analysis = {
        "experiment_id": protocol["experiment_id"],
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": protocol, "data_manifest": manifest,
        "baselines": baseline_results(data, length), "architectures": architectures,
        "provenance": {
            "protocol_sha256": protocol_hash, **data_provenance,
            "source_sha256": source_hashes, "training_runtime": runtime,
            "preproduction_controls": control_records,
            "analysis_runtime": {"python": platform.python_version(), "torch": str(torch.__version__), "numpy": str(np.__version__), "threads": args.threads, "device": "cpu", "elapsed_seconds": time.monotonic() - started},
            "run_audits": all_run_audits,
            "checks": {
                "all_data_arrays_match_prepared_manifest": True,
                "all_checkpoints_match_protocol_and_model_identity": True,
                "all_validation_starts_identical_across_runs": True,
                "all_recorded_losses_recomputed_from_token_loss_arrays": True,
                "all_unique_parameter_norms_and_movements_recomputed": True,
                "every_update_index_present_once_in_order": True,
                "learning_rate_sequence_identical_across_runs": True,
                "training_source_hashes_match_runtime_record": True,
                "functional_metrics_computed": not args.skip_functions,
            },
        },
        "interpretation_notes": [
            "Five initializations per architecture provide descriptive evidence, not proof that loss is independent of every possible initialization.",
            "The .02-nats/byte threshold is a predeclared descriptive tolerance; no hypothesis test or formal population equivalence claim is made.",
            "Intermediate learning curves use the same fixed validation subset. Learning-gain ratios compare initial and final losses on that same subset; final full-validation and test statistics are reported separately.",
            "All models within an architecture receive exactly the same indexed training bytes in the same order. The common array manifest and sequential update logs audit this control; the optimizer does not sample batches internally.",
            "Ten pairwise comparisons share five models and are not ten independent seed replicates.",
            "Parameter distances use original coordinates and include possible hidden-unit permutation symmetries; conditional distribution comparisons measure functional differences separately.",
            "A byte-level model's nats/byte and byte perplexity are not word- or subword-token loss/perplexity.",
        ],
    }
    output = args.output.resolve() if args.output else root / "analysis.json"
    save_json(output, analysis)
    print(json.dumps({"event": "analysis_complete", "output": str(output), "elapsed_seconds": time.monotonic() - started}), flush=True)


if __name__ == "__main__":
    main()
