# Reconstructing the same-prefix RL comparison

## Contents and provenance

The original `qwen_rl_composition_experiment.zip` was unpacked here. `CONTENTS_SHA256.json` is the original archive's manifest; `ORIGINAL_PROVENANCE.json` records its original ZIP hash. Original code and measured results were not edited. Small public model/tokenizer/config/license files, `CHECKPOINTS.json`, `fetch_models.py`, and these explanatory Markdown files were added for portability.

The separate weight-interpolation/linearity experiment is not included: the blog's next-token example is fully supported by this endpoint comparison, and the two experiments should not be conflated.

`composition_probe/results/` includes the exploratory 24-problem screening records, selection records, exact contexts and token IDs, all measured natural answers and interventions, full-vocabulary logits/probabilities, and the global/per-tensor norm audit. `SELECTED_EXAMPLE.md` extracts the exact selected prompt and all relevant surrounding prose without paraphrasing the model's words.

## Install

Use Python 3.12 and the pinned environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

The recovered runtime inventory is `runtime/environment.json`. The original detailed guide is [composition_probe/README_REPRODUCE.md](composition_probe/README_REPRODUCE.md).

## Inspect the protocol without model inference

```bash
python fetch_models.py --verify-only --metadata-only
python composition_probe/reproduce_example.py --help
python composition_probe/reproduce_example.py --prepare-only --output-dir ../e06_prepared
```

## Run the selected example

The portable script can download and checksum-verify both immutable snapshots itself:

```bash
python composition_probe/reproduce_example.py --threads 2 --include-digit-patch --output-dir ../e06_fresh_output
```

Alternatively, fetch the exact omitted public weight files into the included model directories, then run offline:

```bash
python fetch_models.py
python composition_probe/reproduce_example.py --before-dir models/qwen3_06b_before --after-dir models/qwen3_06b_after --offline --threads 2 --include-digit-patch --output-dir ../e06_fresh_output
```

The checkpoints are approximately 1.50 GB before and 2.38 GB after. They are loaded sequentially. This runs inference, not GRPO training. It measures fresh natural greedy answers, same-prefix next-token distributions, same-prefix continuations, the full-product intervention, and the optional digit-only intervention. It does not insert recorded answers as model outputs. The common prefix is a frozen probe taken from the recorded before-model answer.

To recompute the global parameter displacement after fetching both checkpoints:

```bash
python norm_audit.py --output ../e06_fresh_norm_audit.json
```

The original screening scripts (`probe.py`, `hard_probe.py`, `batch_generate.py`, `rank_hard_digits.py`, `intervention_before.py`, `selected_after.py`) and their frozen protocols remain included for reconstructing how the example was found. The portable script above is the documented route for reconstructing the selected example; the full raw screening output is retained so the selection process remains reviewable.

## Numerical details that matter

Both checkpoints use the original architecture configuration with `rope_theta=1000000`; the after checkpoint serialized RoPE settings using a newer Transformers format. The before tokenizer plus the after published chat template implement the same verified nonthinking prompt. The model uses FP32, while reported full-vocabulary log-softmax uses FP64. Input and output embeddings are tied. Greedy generation is distinct from temperature-1 probabilities used in the fixed-prefix table. Changing runtime/hardware can alter last-bit logits and occasionally a greedy answer.

## Validation status

Original artifact hashes, pinned metadata checksums, syntax, help/protocol-only execution, and the headline values computed from stored full-vocabulary arrays were checked during packaging. Full inference was not rerun. The original README also distinguishes the earlier portable-script smoke checks from the historical runs that produced the saved measurements.
