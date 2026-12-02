"""Audit the global relative L2 displacement of the pinned Qwen3 pair.

Run with the installed runtime on PYTHONPATH. All arithmetic is FP64, in
bounded chunks, using a single CPU thread. Tied embeddings are counted once.
"""
import os

for _variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_variable] = "1"

import argparse
import json
import math
from pathlib import Path
import time

import torch
from safetensors import safe_open


def summarize_groups(records, total_before_sq, total_delta_sq):
    groups = {}
    selections = {
        "all_2d_matrices": [item for item in records if len(item["shape"]) == 2],
        "all_1d_normalization_vectors": [item for item in records if len(item["shape"]) == 1],
        "transformer_2d_matrices_excluding_tied_embedding": [item for item in records if len(item["shape"]) == 2 and item["name"] != "model.embed_tokens.weight"],
    }
    for name, subset in selections.items():
        before_sq = math.fsum(item["before_squared_l2_norm"] for item in subset)
        delta_sq = math.fsum(item["delta_squared_l2_norm"] for item in subset)
        groups[name] = {
            "tensor_count": len(subset),
            "parameter_count": sum(item["parameters"] for item in subset),
            "relative_l2_displacement_percent": 100 * math.sqrt(delta_sq / before_sq),
            "share_of_initial_squared_global_norm": before_sq / total_before_sq,
            "share_of_squared_global_delta": delta_sq / total_delta_sq,
        }
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parent
    parser.add_argument("--before", type=Path, default=root / "models/qwen3_06b_before/model.safetensors")
    parser.add_argument("--after", type=Path, default=root / "models/qwen3_06b_after/model.safetensors")
    parser.add_argument("--manifest", type=Path, default=root / "models/qwen3_06b_manifest.json")
    parser.add_argument("--output", type=Path, default=root / "composition_probe/results/parameter_norm_audit.json")
    parser.add_argument("--chunk-size", type=int, default=1_048_576)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    started = time.monotonic()
    records = []
    sums_before = []
    sums_after = []
    sums_delta = []
    tied_head_verified = False
    with safe_open(str(args.before), framework="pt", device="cpu") as old_file, safe_open(str(args.after), framework="pt", device="cpu") as new_file:
        old_keys, new_keys = set(old_file.keys()), set(new_file.keys())
        excluded = old_keys - new_keys
        assert excluded == {"lm_head.weight"}, excluded
        assert not new_keys - old_keys, new_keys - old_keys
        old_head = old_file.get_tensor("lm_head.weight").reshape(-1)
        old_embedding = old_file.get_tensor("model.embed_tokens.weight").reshape(-1)
        assert old_head.shape == old_embedding.shape
        for offset in range(0, old_head.numel(), args.chunk_size):
            assert torch.equal(old_head[offset:offset + args.chunk_size], old_embedding[offset:offset + args.chunk_size]), "Stored tied head and embedding differ"
        tied_head_verified = True
        del old_head, old_embedding
        for index, name in enumerate(sorted(new_keys), 1):
            old_tensor, new_tensor = old_file.get_tensor(name), new_file.get_tensor(name)
            assert old_tensor.shape == new_tensor.shape, name
            old_flat, new_flat = old_tensor.reshape(-1), new_tensor.reshape(-1)
            old_parts, new_parts, delta_parts = [], [], []
            max_abs_delta = 0.0
            changed = 0
            for offset in range(0, old_flat.numel(), args.chunk_size):
                old_chunk = old_flat[offset:offset + args.chunk_size].to(torch.float64)
                new_chunk = new_flat[offset:offset + args.chunk_size].to(torch.float64)
                delta = new_chunk - old_chunk
                old_parts.append(torch.dot(old_chunk, old_chunk).item())
                new_parts.append(torch.dot(new_chunk, new_chunk).item())
                delta_parts.append(torch.dot(delta, delta).item())
                max_abs_delta = max(max_abs_delta, delta.abs().max().item())
                changed += torch.count_nonzero(delta).item()
                del old_chunk, new_chunk, delta
            old_sq, new_sq, delta_sq = math.fsum(old_parts), math.fsum(new_parts), math.fsum(delta_parts)
            old_norm, new_norm, delta_norm = math.sqrt(old_sq), math.sqrt(new_sq), math.sqrt(delta_sq)
            records.append({
                "name": name,
                "shape": list(old_tensor.shape),
                "parameters": old_tensor.numel(),
                "before_dtype": str(old_tensor.dtype),
                "after_dtype": str(new_tensor.dtype),
                "before_squared_l2_norm": old_sq,
                "after_squared_l2_norm": new_sq,
                "delta_squared_l2_norm": delta_sq,
                "before_l2_norm": old_norm,
                "after_l2_norm": new_norm,
                "delta_l2_norm": delta_norm,
                "relative_l2_displacement": delta_norm / old_norm if old_norm else None,
                "max_absolute_coordinate_change": max_abs_delta,
                "coordinates_changed": changed,
            })
            sums_before.append(old_sq)
            sums_after.append(new_sq)
            sums_delta.append(delta_sq)
            del old_flat, new_flat, old_tensor, new_tensor
            if index % 50 == 0 or index == len(new_keys):
                print(json.dumps({"status": "progress", "tensors": index, "total_tensors": len(new_keys), "seconds": round(time.monotonic() - started, 2)}), flush=True)
    before_sq, after_sq, delta_sq = math.fsum(sums_before), math.fsum(sums_after), math.fsum(sums_delta)
    before_norm, after_norm, delta_norm = math.sqrt(before_sq), math.sqrt(after_sq), math.sqrt(delta_sq)
    ratio = delta_norm / before_norm
    manifest = json.loads(args.manifest.read_text())
    weights = [entry for entry in manifest["files"] if entry["file"] == "model.safetensors"]
    audit = {
        "definition": "||theta_after-theta_before||_2 / ||theta_before||_2 over all unique parameters; tied embeddings counted once",
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "checkpoint_files": weights,
        "arithmetic_dtype": "float64",
        "conversion": "BF16 before and FP32 after values are converted exactly to FP64 before subtraction; dot products and math.fsum aggregation are FP64",
        "cpu_threads": 1,
        "chunk_size": args.chunk_size,
        "torch_version": torch.__version__,
        "tied_embedding_count": 1,
        "excluded_duplicate_before_tensor": "lm_head.weight",
        "excluded_duplicate_exact_equality_verified": tied_head_verified,
        "unique_tensor_count": len(records),
        "unique_parameter_count": sum(item["parameters"] for item in records),
        "coordinates_changed": sum(item["coordinates_changed"] for item in records),
        "before_squared_l2_norm": before_sq,
        "after_squared_l2_norm": after_sq,
        "delta_squared_l2_norm": delta_sq,
        "before_l2_norm": before_norm,
        "after_l2_norm": after_norm,
        "delta_l2_norm": delta_norm,
        "relative_l2_displacement": ratio,
        "relative_l2_displacement_percent": 100 * ratio,
        "largest_single_tensor_relative_displacement_percent": max(100 * item["relative_l2_displacement"] for item in records if item["relative_l2_displacement"] is not None),
        "parameter_group_summaries": summarize_groups(records, before_sq, delta_sq),
        "seconds": time.monotonic() - started,
        "per_tensor": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: value for key, value in audit.items() if key not in ("per_tensor", "checkpoint_files")}, indent=2), flush=True)
    print("Saved " + str(args.output), flush=True)


if __name__ == "__main__":
    main()
