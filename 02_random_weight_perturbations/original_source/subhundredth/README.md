# A one-scalar GPT-2 edit below 0.01%

This supplement adds an explicit destructive perturbation whose global relative Euclidean norm is **0.009962920714%**. It changes one stored scalar in the same pinned pretrained GPT-2 small checkpoint used in the preceding experiments.

## Exact intervention

The parameter is `wte.weight[13,496]`, using zero-based indices. Vocabulary token 13 is `.` (the period without a leading space). The original and edited stored FP32 values are:

| Value | Number |
|---|---:|
| Original scalar | -0.2045898735523224 |
| Edited scalar | -0.05458987504243851 |
| Actual displacement | 0.14999999850988388 |

To reproduce the exact rounding, perform the addition in float64 before storing FP32:

```python
edited = np.float32(np.float64(original) + 0.15)
```

Every other parameter is unchanged. The Euclidean norm of all 124,439,808 independent learned parameters is 1505.5825777829496, so

\[
\frac{\|\Delta W\|_2}{\|W\|_2}
=\frac{0.14999999850988388}{1505.5825777829496}
=9.962920714104361\times10^{-5}
=0.009962920714104361\%.
\]

The denominator includes learned biases and LayerNorm gains, excludes nonlearned attention masks, and counts tied embeddings once. The numerator is measured from the old and new FP32 values after converting both to float64.

GPT-2 ties its input embedding to its vocabulary output projection. This experiment modifies that actual shared parameter. It does not introduce a separate output-only parameter.

## Fresh evaluation

The edit was selected using the original development blocks only. Before evaluating the selected candidates, sixteen new 256-token contexts were fixed at token offsets `6144 + 8192*i`, for `i=0,...,15`, in the pinned WikiText-2 source. These contexts are disjoint from the previous development and evaluation contexts. Position indices 64 through 255 are scored, giving **3,072 next-token predictions** after a 64-token warmup.

| Intervention | Global displacement | Cross-entropy, nats | Perplexity | Next-token accuracy | Period top-prediction fraction |
|---|---:|---:|---:|---:|---:|
| Original model | 0 | 3.297847 | 27.0543 | 41.4714% | 2.1159% |
| Period row, coordinate 496, +0.15 | **0.00996292%** | **24.498928** | **4.36264e10** | **6.1198%** | **94.0104%** |
| Period row, control coordinate 654, +0.15 | 0.00996292% | 3.297788 | 27.0527 | 41.4388% | 2.1484% |

The control coordinate was sampled once with `np.random.default_rng(2026).choice(np.setdiff1d(np.arange(768), [496]))`, giving 654. It is a single fixed random comparison, not a study of the distribution of random perturbations.

The average total variation distance between original and edited next-token distributions is **0.9252870**, on the convention that total variation ranges from zero to one. For the random-coordinate control it is approximately **0.000516**.

The original control run added FP32(0.15) in FP32; the portable reproduction adds 0.15 in float64 before storing FP32, matching the exact primary recipe. The control displacements differ by 7.45e-9. The portable control has exactly the same displacement norm as the primary edit and essentially identical control metrics: loss 3.297787923, perplexity 27.05273, and mean total variation 0.000515866. Both records are preserved. All reported accuracies and top-token frequencies match exactly between the original and portable runs.

There are 14 occurrences of token 13 in the evaluation inputs, spread across six contexts. Consequently, those six contexts were recomputed with the edited input embedding; cached original-model hidden states are not valid for them. The other contexts retain their original hidden states, and only the period's output logit changes. Total variation was computed from all vocabulary probabilities when the input was affected, and from the target probability change when exactly one logit changed. There are 11 period tokens among the scored gold labels.

On each of three fixed prompts, actual autoregressive generation produces twelve consecutive period tokens: `............`. The input and output embeddings remain tied during every generated step. Detailed prompts, token IDs, probabilities, and scalar values are in `scalar_generation_and_norm_audit.json`.

These measurements establish severe empirical damage below 0.01%. They do not prove that every possible input fails, that the perturbation is minimal, or that the same threshold applies to other checkpoints. This is a small fixed text probe, not the standard full-corpus WikiText-2 benchmark protocol.

## Mechanism

For a context without the period token, the edit leaves the final hidden vector unchanged and shifts the period logit by approximately `0.15 * h[496]`. This hidden coordinate is unusually large in many contexts. The measured mean period-logit increase over the fresh evaluation is about **28.46 logits**, including the contexts whose hidden states must be recomputed.

The change is small relative to the entire parameter vector, while the changed scalar moves by about 73% of its original magnitude. A global relative norm allows such concentration in one coordinate.

## Reproduce

From the parent package directory, install its ordinary NumPy/tokenizers requirements and run:

```bash
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 python subhundredth/reproduce_subhundredth.py --download
```

This evaluates the original model, the one-scalar intervention, and the fixed random-coordinate control. It reuses the parent package's pinned source URLs, SHA-256 checks, read-only checkpoint loader, and norm calculation. Add `--generation-tokens 12` to reproduce the three greedy continuations. The original checkpoint is never overwritten.

Existing inputs can be provided explicitly:

```bash
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 python subhundredth/reproduce_subhundredth.py \
  --checkpoint-path /path/to/model.safetensors \
  --tokenizer-path /path/to/tokenizer.json \
  --text-path /path/to/wikitext2_test.txt \
  --cache-path /path/to/subhundredth_features.npz
```

Original-model feature caches validate source identities, offsets, context length, and scoring start. The evaluator recomputes any context containing an edited token with the actual tied embedding edit. It records these context indices in its output.

## Independent framework check

The NumPy implementation was compared against the official Hugging Face GPT-2 implementation in **Transformers 4.49.0 with CPU PyTorch 2.7.1**, eager attention, and FP32 weights. The comparison includes original and edited short prompts, a fresh 96-token sequence, and an edited input that already contains the period token. Top-token agreement was 100% in the checked cases; maximum total variation between implementations was below 1e-5. Official Hugging Face generation also produced twelve periods on all three prompts. These checks are recorded in `framework_verification_results.json`; they do not constitute a second full evaluation of all 3,072 positions.

The optional `verify_huggingface.py` reproduces representative comparisons with the official implementation. It requires PyTorch and Transformers in addition to the ordinary package requirements. The versions above were used for the saved measurements. A CPU PyTorch installation is sufficient. Framework dependencies and model weights are not bundled.

## Optional EOS-row intervention

The package also contains an optimized 768-coordinate edit to the end-of-text embedding row, with displacement 0.1499999987925124 and global relative norm 0.009962920733%. The row was optimized on development data only. On fresh evaluation it makes EOS the top prediction at 92.7409% of positions, with perplexity approximately 4.85e9 and average total variation 0.9241233. Add `--include-eos` to evaluate it. Its frozen row is `eos_optimized_row.npy`; this candidate is separate from the one-scalar headline result.

## Files and verification scope

- `reproduce_subhundredth.py`: portable fixed-intervention evaluation, input recomputation, total variation, and optional generation.
- `original_fresh_results.json`: original fresh evaluation of the baseline, scalar attack, control, and optional EOS attack.
- `reproduced_results.json`: portable evaluator rerun using the previously computed original-model features, with edited-input contexts recomputed as needed.
- `reproduction_check.json`: numerical comparison of the original and portable records, including the control-rounding detail.
- `scalar_generation_and_norm_audit.json`: exact scalar values and full tied-embedding generation records.
- `scalar_development_results.json`, `embedding_development_results.json`: development-only candidate comparisons.
- `scalar_mechanism.json`: activation and logit-response measurements.
- `framework_verification_results.json`, `verify_huggingface.py`: independent official-framework checks and their reproduction.
- `eos_optimized_row.npy`: frozen optional EOS intervention.

The cached-feature rerun is a check of the portable evaluator and intervention handling. It is not an independent rerun of every original-model feature calculation. The official-framework comparison supplies an independent numerical check on the stated representative sequences.
