"""Deterministic CPU pretraining runs with only the initialization seed varied.

Usage:
  python train.py --protocol protocol.json --mode benchmark
  python train.py --protocol protocol.json --mode verify
  python train.py --protocol protocol.json --mode train

The protocol owns all data selections and hyperparameters. Corpus arrays contain
UTF-8 bytes (uint8); start arrays contain zero-based byte offsets. Each window
uses context_length+1 bytes to provide context_length next-byte targets.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import platform
import time
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from model import ByteTransformer, ModelConfig, parameter_summary, relative_displacement, snapshot


def dump_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def configure_runtime(threads: int) -> None:
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    torch.set_default_dtype(torch.float32)


def make_optimizer(model: ByteTransformer, protocol: dict[str, Any]) -> torch.optim.Optimizer:
    cfg = protocol["optimizer"]
    matrices = []
    vectors = []
    for parameter in model.parameters():
        (matrices if parameter.ndim >= 2 else vectors).append(parameter)
    return torch.optim.AdamW(
        [{"params": matrices, "weight_decay": cfg["weight_decay"]},
         {"params": vectors, "weight_decay": 0.0}],
        lr=cfg["learning_rate"],
        betas=tuple(cfg.get("betas", [0.9, 0.95])),
        eps=cfg.get("eps", 1e-8),
        foreach=False,
    )


def learning_rate(update_number: int, protocol: dict[str, Any]) -> float:
    cfg = protocol["optimizer"]
    peak = cfg["learning_rate"]
    warmup = cfg.get("warmup_steps", 0)
    horizon = protocol["steps"]
    minimum = cfg.get("min_lr_ratio", 0.1)
    if warmup and update_number <= warmup:
        return peak * update_number / warmup
    if horizon <= warmup:
        return peak
    fraction = min(1.0, max(0.0, (update_number - warmup) / (horizon - warmup)))
    return peak * (minimum + (1.0 - minimum) * 0.5 * (1.0 + math.cos(math.pi * fraction)))


def get_batch(corpus: np.ndarray, starts: np.ndarray, context_length: int) -> tuple[torch.Tensor, torch.Tensor]:
    offsets = np.asarray(starts, dtype=np.int64)[:, None] + np.arange(context_length + 1, dtype=np.int64)[None, :]
    values = np.asarray(corpus[offsets], dtype=np.int64)
    tokens = torch.from_numpy(values)
    return tokens[:, :-1], tokens[:, 1:]


def load_data(protocol: dict[str, Any]) -> dict[str, np.ndarray]:
    data = {key: np.load(value, mmap_mode="r", allow_pickle=False) for key, value in protocol["data"].items()}
    context_lengths = {entry.get("context_length", 128) for entry in protocol["models"]}
    if len(context_lengths) != 1:
        raise ValueError("This shared-data study requires equal context lengths")
    length = next(iter(context_lengths))
    for split in ["train", "validation", "test"]:
        if data[split].dtype != np.uint8 or data[split].ndim != 1:
            raise ValueError(f"{split} must be a one-dimensional uint8 byte array")
    starts = data["batch_starts"]
    if starts.shape != (protocol["steps"], protocol["batch_size"]):
        raise ValueError("batch_starts has the wrong shape")
    if int(starts.min()) < 0 or int(starts.max()) + length >= len(data["train"]):
        raise ValueError("Training window exceeds corpus bounds")
    mapping = {
        "train_eval_starts": "train", "validation_eval_starts": "validation",
        "test_eval_starts": "test", "validation_final_starts": "validation",
    }
    for key, split in mapping.items():
        if key in data:
            indices = data[key]
            if indices.ndim != 1 or not len(indices):
                raise ValueError(f"{key} must be a nonempty vector")
            if int(indices.min()) < 0 or int(indices.max()) + length >= len(data[split]):
                raise ValueError(f"{key} window exceeds {split} corpus bounds")
    return data


@torch.no_grad()
def evaluate(
    model: ByteTransformer,
    corpus: np.ndarray,
    starts: np.ndarray,
    batch_size: int,
    array_path: Path | None = None,
) -> dict[str, Any]:
    was_training = model.training
    model.eval()
    length = model.config.context_length
    losses = np.empty((len(starts), length), dtype=np.float32)
    correct = 0
    started = time.monotonic()
    for begin in range(0, len(starts), batch_size):
        end = min(begin + batch_size, len(starts))
        x, y = get_batch(corpus, starts[begin:end], length)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1), reduction="none").view(len(x), length)
        losses[begin:end] = loss.numpy()
        correct += int((logits.argmax(dim=-1) == y).sum())
    mean = float(losses.mean(dtype=np.float64))
    result = {
        "nats_per_byte": mean,
        "bits_per_byte": mean / math.log(2.0),
        "perplexity_per_byte": math.exp(mean),
        "byte_top1_accuracy": correct / losses.size,
        "windows": len(starts), "target_bytes": losses.size,
        "elapsed_seconds": time.monotonic() - started,
    }
    if array_path is not None:
        array_path.parent.mkdir(parents=True, exist_ok=True)
        with array_path.open("wb") as handle:
            np.savez_compressed(
                handle, token_nll=losses,
                window_mean_nll=losses.mean(axis=1, dtype=np.float64),
                starts=np.asarray(starts),
            )
        result["loss_arrays_path"] = str(array_path)
    model.train(was_training)
    return result


def save_checkpoint(
    model: ByteTransformer, destination: Path, seed: int, step: int,
    protocol_sha256: str, save_unique_arrays: bool,
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".pt.tmp")
    torch.save({
        "model_config": asdict(model.config), "seed": seed, "step": step,
        "protocol_sha256": protocol_sha256,
        "state_dict": {name: value.detach().cpu() for name, value in model.state_dict().items()},
    }, temporary)
    temporary.replace(destination)
    if save_unique_arrays:
        arrays = {name: value.detach().cpu().numpy() for name, value in model.named_parameters(remove_duplicate=True)}
        with destination.with_suffix(".unique_parameters.npz").open("wb") as handle:
            np.savez_compressed(handle, **arrays)


def run_seed(
    config: ModelConfig, seed: int, protocol: dict[str, Any],
    data: dict[str, np.ndarray], protocol_sha256: str,
) -> dict[str, Any]:
    run_id = f"{config.name}/seed_{seed}"
    root = Path(protocol["output_dir"])
    output = root / run_id
    checkpoints = Path(protocol["checkpoint_dir"]) / run_id
    output.mkdir(parents=True, exist_ok=True)
    result_file = output / "result.json"
    if result_file.exists():
        previous = json.loads(result_file.read_text())
        if previous.get("completed") and previous.get("protocol_sha256") == protocol_sha256:
            print(json.dumps({"event": "skip_completed", "run_id": run_id}), flush=True)
            return previous
        if previous.get("protocol_sha256") != protocol_sha256:
            raise RuntimeError(f"Refusing to overwrite {run_id} from a different protocol")
    torch.manual_seed(seed)
    model = ByteTransformer(config)
    initial = snapshot(model)
    optimizer = make_optimizer(model, protocol)
    steps = protocol["steps"]
    milestones = sorted(set([0, steps] + protocol["milestones"]))
    if milestones[0] < 0 or milestones[-1] > steps:
        raise ValueError("Milestone outside training horizon")
    started = time.monotonic()
    training_seconds = 0.0
    rows = []
    recent_losses = []
    initial_summary = parameter_summary(model)
    result = {
        "run_id": run_id, "seed": seed, "model_config": asdict(config),
        "protocol_sha256": protocol_sha256, "completed": False,
        "initial_parameters": initial_summary,
        "parameter_count": initial_summary["count"], "milestones": rows,
        "training_target_bytes": steps * protocol["batch_size"] * config.context_length,
    }
    dump_json(result_file, result)
    with (output / "training_log.jsonl").open("w") as log:
        def append(record: dict[str, Any]) -> None:
            log.write(json.dumps(record, allow_nan=False) + "\n")
            log.flush()

        for step in range(steps + 1):
            if step in milestones:
                row = {
                    "step": step,
                    "validation": evaluate(model, data["validation"], data["validation_eval_starts"], protocol["eval_batch_size"], output / f"validation_step_{step:06d}.npz"),
                    "train_probe": evaluate(model, data["train"], data["train_eval_starts"], protocol["eval_batch_size"], output / f"train_probe_step_{step:06d}.npz"),
                    "movement": relative_displacement(model, initial),
                    "parameters": parameter_summary(model),
                    "elapsed_seconds": time.monotonic() - started,
                }
                checkpoint = checkpoints / f"step_{step:06d}.pt"
                save_checkpoint(model, checkpoint, seed, step, protocol_sha256, step in (0, steps))
                row["checkpoint_path"] = str(checkpoint)
                rows.append(row)
                append({"event": "milestone", **row})
                dump_json(result_file, result)
                progress = {"event": "milestone", "run_id": run_id, "step": step, "steps": steps, "validation_loss": row["validation"]["nats_per_byte"], "elapsed_seconds": time.monotonic() - started}
                dump_json(root / "status.json", progress)
                print(json.dumps(progress), flush=True)
            if step == steps:
                break
            update = step + 1
            train_started = time.monotonic()
            x, y = get_batch(data["train"], data["batch_starts"][step], config.context_length)
            rate = learning_rate(update, protocol)
            for group in optimizer.param_groups:
                group["lr"] = rate
            optimizer.zero_grad(set_to_none=True)
            loss = model.loss(x, y)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss at {run_id}, step {update}")
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), protocol["optimizer"].get("grad_clip", 1.0))
            if not torch.isfinite(grad_norm):
                raise FloatingPointError(f"Non-finite gradient at {run_id}, step {update}")
            optimizer.step()
            training_seconds += time.monotonic() - train_started
            record = {"event": "update", "step": update, "loss": float(loss.detach()), "learning_rate": rate, "unclipped_gradient_norm": float(grad_norm)}
            append(record)
            recent_losses.append(record["loss"])
            if update % 100 == 0:
                progress = {"event": "progress", "run_id": run_id, "step": update, "steps": steps, "last_100_training_loss": sum(recent_losses[-100:]) / min(100, len(recent_losses)), "training_seconds": training_seconds, "elapsed_seconds": time.monotonic() - started}
                dump_json(root / "status.json", progress)
                print(json.dumps(progress), flush=True)

    # Test data are evaluated only after the prescribed final update.
    if "validation_final_starts" in data:
        result["final_full_validation"] = evaluate(model, data["validation"], data["validation_final_starts"], protocol["eval_batch_size"], output / "validation_final_full.npz")
    result["final_test"] = evaluate(model, data["test"], data["test_eval_starts"], protocol["eval_batch_size"], output / "test_final.npz")
    result["final_parameters"] = parameter_summary(model)
    result["final_movement"] = relative_displacement(model, initial)
    result["training_seconds"] = training_seconds
    result["elapsed_seconds"] = time.monotonic() - started
    result["completed"] = True
    dump_json(result_file, result)
    completed = {"event": "run_complete", "run_id": run_id, "final_validation_loss": rows[-1]["validation"]["nats_per_byte"], "final_test_loss": result["final_test"]["nats_per_byte"], "elapsed_seconds": result["elapsed_seconds"]}
    dump_json(root / "status.json", completed)
    print(json.dumps(completed), flush=True)
    return result


def benchmark(protocol: dict[str, Any], configs: list[ModelConfig], threads: list[int], steps: int, warmup_steps: int) -> dict[str, Any]:
    rows = []
    for config in configs:
        for thread_count in threads:
            configure_runtime(thread_count)
            torch.manual_seed(999001)
            model = ByteTransformer(config)
            optimizer = make_optimizer(model, protocol)
            generator = torch.Generator().manual_seed(999002)
            tokens = torch.randint(0, 256, (protocol["batch_size"], config.context_length + 1), generator=generator)
            x, y = tokens[:, :-1], tokens[:, 1:]
            timing = []
            for index in range(warmup_steps + steps):
                started = time.monotonic()
                optimizer.zero_grad(set_to_none=True)
                loss = model.loss(x, y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), protocol["optimizer"].get("grad_clip", 1.0))
                optimizer.step()
                if index >= warmup_steps:
                    timing.append(time.monotonic() - started)
            row = {"model": config.name, "parameter_count": sum(p.numel() for p in model.parameters()), "threads": thread_count, "batch_size": protocol["batch_size"], "context_length": config.context_length, "timed_steps": steps, "warmup_steps": warmup_steps, "mean_seconds_per_step": float(np.mean(timing)), "median_seconds_per_step": float(np.median(timing)), "estimated_seconds_per_run_training_only": float(np.mean(timing)) * protocol["steps"]}
            rows.append(row)
            print(json.dumps({"event": "benchmark", **row}), flush=True)
    return {"benchmark": rows, "torch_version": str(torch.__version__), "note": "Synthetic batches; does not include evaluation/checkpoint cost; production starts with freshly reset initialization seeds."}


def verify(protocol: dict[str, Any], configs: list[ModelConfig], data: dict[str, np.ndarray], steps: int) -> dict[str, Any]:
    rows = []
    seed = protocol["seeds"][0]
    steps = min(steps, protocol["steps"])
    for config in configs:
        states = []
        traces = []
        hashes = []
        for repetition in range(2):
            torch.manual_seed(seed)
            model = ByteTransformer(config)
            optimizer = make_optimizer(model, protocol)
            trace = []
            for step in range(steps):
                x, y = get_batch(data["train"], data["batch_starts"][step], config.context_length)
                for group in optimizer.param_groups:
                    group["lr"] = learning_rate(step + 1, protocol)
                optimizer.zero_grad(set_to_none=True)
                loss = model.loss(x, y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), protocol["optimizer"].get("grad_clip", 1.0))
                optimizer.step()
                trace.append(float(loss.detach()))
            states.append(snapshot(model))
            traces.append(trace)
            hashes.append(parameter_summary(model)["parameter_sha256"])
        exact = all(torch.equal(states[0][name], states[1][name]) for name in states[0])
        max_difference = max(float((states[0][name] - states[1][name]).abs().max()) for name in states[0])
        row = {"model": config.name, "seed": seed, "steps": steps, "bitwise_identical_parameters": exact, "identical_training_losses": traces[0] == traces[1], "maximum_absolute_parameter_difference": max_difference, "parameter_hashes": hashes, "loss_traces": traces}
        rows.append(row)
        print(json.dumps({"event": "same_seed_control", **row}), flush=True)
        if not exact or traces[0] != traces[1]:
            raise AssertionError("Same-seed reproducibility check failed")
    return {"same_seed_controls": rows, "threads": protocol["threads"], "torch_version": str(torch.__version__)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--mode", choices=["benchmark", "verify", "train"], default="train")
    parser.add_argument("--config", default=None, help="Optional model name filter")
    parser.add_argument("--seed", type=int, default=None, help="Optional seed filter for production")
    parser.add_argument("--benchmark-threads", default="1,2,4,8")
    parser.add_argument("--benchmark-steps", type=int, default=20)
    parser.add_argument("--benchmark-warmup", type=int, default=5)
    parser.add_argument("--verify-steps", type=int, default=20)
    parser.add_argument("--summary-output", type=Path, default=None)
    args = parser.parse_args()
    raw_protocol = args.protocol.read_bytes()
    protocol = json.loads(raw_protocol)
    protocol_sha256 = hashlib.sha256(raw_protocol).hexdigest()
    configs = [ModelConfig(**entry) for entry in protocol["models"] if args.config is None or entry["name"] == args.config]
    if not configs:
        raise ValueError("No model configuration selected")
    torch.set_num_interop_threads(1)
    configure_runtime(protocol.get("threads", 1))
    if args.mode == "benchmark":
        result = benchmark(protocol, configs, [int(x) for x in args.benchmark_threads.split(",")], args.benchmark_steps, args.benchmark_warmup)
    else:
        data = load_data(protocol)
        if args.mode == "verify":
            result = verify(protocol, configs, data, args.verify_steps)
        else:
            seeds = [seed for seed in protocol["seeds"] if args.seed is None or seed == args.seed]
            if not seeds:
                raise ValueError("No initialization seeds selected")
            started = time.monotonic()
            runtime = {"python": platform.python_version(), "platform": platform.platform(), "torch": str(torch.__version__), "numpy": str(np.__version__), "threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(), "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(), "dtype": str(torch.get_default_dtype()), "device": "cpu", "protocol_sha256": protocol_sha256}
            source_directory = Path(__file__).resolve().parent
            runtime["source_sha256"] = {
                name: hashlib.sha256((source_directory / name).read_bytes()).hexdigest()
                for name in ["model.py", "train.py"]
            }
            if protocol.get("data_manifest"):
                runtime["data_manifest_sha256"] = hashlib.sha256(Path(protocol["data_manifest"]).read_bytes()).hexdigest()
            dump_json(Path(protocol["output_dir"]) / "runtime.json", runtime)
            runs = [run_seed(config, seed, protocol, data, protocol_sha256) for config in configs for seed in seeds]
            result = {"completed": True, "protocol_sha256": protocol_sha256, "runtime": runtime, "elapsed_seconds": time.monotonic() - started, "runs": runs}
            dump_json(Path(protocol["output_dir"]) / "all_runs.json", result)
            dump_json(Path(protocol["output_dir"]) / "status.json", {"event": "study_complete", "completed_runs": len(runs), "elapsed_seconds": result["elapsed_seconds"]})
    if args.summary_output is not None:
        dump_json(args.summary_output, result)
    print(json.dumps({"event": "mode_complete", "mode": args.mode, "summary_output": str(args.summary_output) if args.summary_output else None}), flush=True)


if __name__ == "__main__":
    main()
