"""Independently recompute endpoint distances from saved model checkpoints.

This does not call projector.py or trust its stored displacement measurements.
It reconstructs each original initialization, loads actual stored endpoint
weights, and uses an FP64 sum of squared differences. Checkpoints in this
package are locally generated and trusted. Only those checkpoints should be
loaded by this script, since torch.load(..., weights_only=False) uses pickle.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from model import Config, TinyTransformer

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    anchors = {}
    rows = []
    for dirname in ["runs", "lr_sensitivity_runs", "optimizer_geometry_runs"]:
        for result_path in sorted((args.root / dirname).glob("*/result.json")):
            record = json.loads(result_path.read_text())
            config = record["config"]
            if config["selection_role"] == "calibration":
                continue
            path = result_path.parent / "checkpoint.pt"
            if not path.exists():
                raise ValueError(f"Missing endpoint checkpoint: {path}")
            key = (json.dumps(config["architecture"], sort_keys=True), config["seed"])
            if key not in anchors:
                torch.manual_seed(config["seed"])
                model = TinyTransformer(Config(**config["architecture"]))
                anchors[key] = {name: parameter.detach().clone().double()
                                for name, parameter in model.named_parameters()}
            anchor = anchors[key]
            stored = torch.load(path, map_location="cpu", weights_only=False)
            if stored["config"]["run_id"] != config["run_id"]:
                raise ValueError(f"Checkpoint identity mismatch: {path}")
            state = stored["model"]
            if set(state) != set(anchor):
                raise ValueError(f"Checkpoint parameter keys mismatch: {path}")
            initial_sq, delta_sq, tensor_relative = [], [], {}
            for name, initial in anchor.items():
                final = state[name]
                if final.dtype != torch.float32 or final.shape != initial.shape:
                    raise ValueError(f"Checkpoint dtype/shape mismatch: {path}, {name}")
                n0sq = float((initial * initial).sum())
                difference = final.double() - initial
                ndsq = float((difference * difference).sum())
                initial_sq.append(n0sq)
                delta_sq.append(ndsq)
                tensor_relative[name] = math.sqrt(ndsq / n0sq)
            initial_norm = math.sqrt(math.fsum(initial_sq))
            relative = math.sqrt(math.fsum(delta_sq) / math.fsum(initial_sq))
            maximum = max(tensor_relative.values())
            if not math.isclose(initial_norm, config["initial_norm"], rel_tol=1e-11, abs_tol=1e-12):
                raise ValueError(f"Initialization reconstruction mismatch: {path}")
            if not math.isclose(relative, record["final_audit"]["relative"], rel_tol=1e-10, abs_tol=1e-12):
                raise ValueError(f"Recorded global endpoint displacement differs: {path}")
            for name, value in tensor_relative.items():
                if not math.isclose(value, record["final_audit"]["tensor_relative"][name],
                                    rel_tol=1e-10, abs_tol=1e-12):
                    raise ValueError(f"Recorded tensor endpoint displacement differs: {path}, {name}")
            bound_ratio = None
            if config["mode"] != "none":
                measured = relative if config["mode"] == "global" else maximum
                bound_ratio = measured / config["epsilon"]
                if not math.isfinite(bound_ratio) or bound_ratio > 1 + 1e-12:
                    raise ValueError(f"Saved endpoint violates requested ball: {path}")
            rows.append({"run_id": config["run_id"], "role": config["selection_role"],
                         "mode": config["mode"], "epsilon": config["epsilon"],
                         "independent_initial_norm": initial_norm,
                         "independent_relative_displacement": relative,
                         "independent_max_tensor_relative": maximum,
                         "independent_bound_ratio": bound_ratio,
                         "recorded_values_match": True})
    output = args.root / "analysis" / "checkpoint_verification.json"
    output.parent.mkdir(exist_ok=True)
    report = {"checkpoints_checked": len(rows), "all_checks_passed": True,
              "method": "Reconstructed CPU initialization; FP64 sum of squared stored-weight differences; no projector.py calls",
              "runs": rows}
    output.write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps({key: value for key, value in report.items() if key != "runs"}, indent=2))


if __name__ == "__main__":
    main()
