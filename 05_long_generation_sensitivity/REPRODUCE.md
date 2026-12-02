# Reconstructing the parameter-perturbation experiment

## What is included

`perturbation_sensitivity/` preserves the original protocols, source code, raw per-condition measurements, exact generated text and token IDs, full-vocabulary first-token logits, summaries, figures, qualitative reviews, and both HTML reports. `run/` contains the 128-token experiment; `run512/` extends those exact prefixes. `ORIGINAL_PROVENANCE.json` records hashes of the copied originals.

The original multi-GB per-position baseline-logit caches are omitted: the runners regenerate them. No installed Python runtime is bundled. The public model's approximately 1.19-GB weight file is omitted; its exact immutable revision, byte count and SHA-256 are in `CHECKPOINTS.json`. Tokenizer, config, model card and license files are included under `models/qwen3_06b_base/`.

The model is `Qwen/Qwen3-0.6B-Base` at revision `da87bfb608c14b7cf20ba1ce41287e8de496c0cd`. This experiment used raw continuation without a chat template.

## Reference environment

Python 3.12; FP32 model computation; CPU; six Torch threads; SDPA attention. Exact package pins are in `requirements.txt`; the recovered runtime inventory is in `runtime/environment.json`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

Hardware and kernel changes can change last-bit logits and sometimes greedy decisions. The original exact-prefix replay checks may intentionally fail if those decisions differ. CPU inference with several long traces and full-vocabulary diagnostics is substantial work; allow several GB of RAM and ample disk space for regenerated caches.

## Inspect without downloading or running a model

Run these commands from this experiment folder:

```bash
python fetch_models.py --verify-only --metadata-only
python reproduce.py --help
python reproduce.py --prepare-only --work-dir ../e05_prepared
```

The new preparation adapter writes a clean source/input layout and an explicit command plan. It does not copy recorded measurements into that output directory. Original human semantic reviews are also not copied: they describe the recorded trajectories, not an arbitrary fresh run.

## Run a fresh full reproduction

```bash
python reproduce.py --run --maximum 512 --work-dir ../e05_fresh_run
```

Choose a work directory that does not already exist. The adapter verifies/downloads the pinned public files, then runs the original scripts in order:

```text
inspect_base.py
run/experiment.py
analyze_results.py
plot_results.py
build_report.py
run512/experiment.py
analyze_results512.py
plot_results512.py
build_report512.py
```

Use `--maximum 128` for the first stage alone. No experimental choices are changed by the adapter. `fetch_models.py` and `reproduce.py` are explicitly marked packaging additions; the historical download and experiment scripts remain unchanged.

To execute an already prepared directory manually, run its `fetch_models.py`, then the commands in `REPRODUCTION_PLAN.json`. That file uses the Python interpreter which prepared it, so activate the intended environment first.

## Rebuild summaries from the saved evidence

Make a separate copy of the experiment folder before running analysis scripts, because they write output alongside their inputs. Rebuilding the numerical summaries requires no weights and no inference:

```bash
python perturbation_sensitivity/analyze_results.py
python perturbation_sensitivity/analyze_results512.py
python perturbation_sensitivity/plot_results.py
python perturbation_sensitivity/plot_results512.py
python perturbation_sensitivity/build_report.py
python perturbation_sensitivity/build_report512.py
```

The complete text is already embedded in both HTML reports and in `all_paired_continuations*.json`; original raw generations also live under each condition's `generations.json`. It is unnecessary to regenerate a model answer just to inspect surrounding prose.

## Validation during packaging

Packaging checks cover byte-for-byte copying, pinned metadata hashes, Python syntax, the preparation-only path, data-derived headline values, and reconstruction of summaries from saved outputs. The full inference path was not rerun during packaging. The original recorded executions and their logs remain available for provenance.
