# Destructive GPT-2 perturbations below 0.1%

This supplement preserves the original package and adds two fixed interventions below **0.1% in global relative Euclidean parameter norm**. All reported results concern the same pinned public GPT-2 small checkpoint. These are new measurements in this interaction, not results attributed to a published paper.

## Results on fresh text contexts

The attack candidates were selected using only the original development contexts. Before examining their performance on fresh text, we fixed sixteen new, disjoint 256-token contexts at token offsets `4096 + 8192*i`, for `i=0,...,15`, in the pinned WikiText-2 text. We score position indices 64 through 255 inclusive: 192 next-token predictions per context, 3,072 in total, after a 64-token warmup. No candidate was adjusted using these fresh results.

| Intervention | Global relative displacement | Mean loss (nats) | Perplexity | Next-token accuracy |
|---|---:|---:|---:|---:|
| Original checkpoint | 0 | 3.577490 | 35.7836 | 37.7604% |
| One embedding row | **0.0929873%** | **100.627885** | **5.03658e43** | **0.78125%** |
| Seven final LayerNorm gains | **0.0878647%** | **13.588726** | **797,092** | **4.88281%** |
| Seven random gain coordinates, same increments | 0.0878647% | 3.580482 | 35.8908 | 37.6953% |

The embedding-row edit makes `SPONSORED` (token 37190) the highest-scoring next token at **3,045 of 3,072 positions (99.1211%)**. Its average predicted probability is 0.990883. It is never the correct next token in this evaluation. The seven-gain edit causes severe degradation without forcing one constant token. The random comparison uses one fixed seed, not a distributional study of random perturbations.

This also quantifies a distributional change. For each fixed context, total variation distance is at least the increase in the probability assigned to any one token. The original mean probability of `SPONSORED` is 2.956838679923407e-8 and the edited mean probability is 0.9908829778838414. Therefore the average total variation distance over these 3,072 contexts is at least **0.9908829483154546**, using the convention that total variation lies between zero and one. This bound is calculated from the existing probabilities; it does not assume a change in the highest-scoring token implies a large change in distribution.

These are empirical failures on a fixed text probe. They are not a theorem that every possible prompt fails, nor a proof that these are the smallest destructive perturbations. The context protocol differs from the standard full-corpus WikiText-2 benchmark.

## Exact edits and norm

The denominator is the Euclidean norm of every independent learned parameter, including learned biases and LayerNorm scales. Tied input/output embeddings are counted once; attention-mask buffers are excluded. There are 124,439,808 learned scalars, with measured norm **1505.5825777829496**. Numerators use actual FP32 old/new parameter values, converting both to float64 before subtracting and accumulating.

### Seven scalar edits

```python
gamma_new = gamma_old.copy()
gamma_new[[64, 87, 266, 373, 447, 480, 481]] -= np.float32(0.5)
```

Here `gamma` is `ln_f.weight`, the final LayerNorm scale. No other parameter changes. The displacement norm is **1.322875641628025**, giving a global relative displacement of **0.000878647017539237 = 0.0878647017539%**. These coordinates have unusually large standardized activations and small learned gains on the development text. Original values, edited values, and the selection description are in `seven_gains_audit.json`.

The control applies the same −0.5 increments to coordinates `[650, 280, 60, 358, 137, 492, 19]`, sampled with `np.random.default_rng(2026)` from the other gain coordinates.

### One embedding-row edit

Replace only `wte.weight[37190]` with the FP32 vector in `embedding_37190_row.npy`. This changes 768 scalars in one row. The actual displacement norm is **1.399999995777096**, giving a global relative displacement of **0.0009298726064156976 = 0.0929872606416%**.

The row displacement was selected with a development-only optimization that increases the minimum target-versus-competitor logit margin, subject to an absolute Euclidean budget of 1.4. The optional search script reconstructs the smooth max-min optimization. The supplied frozen row defines the evaluated intervention even if numerical optimization produces slightly different values on another machine.

GPT-2 shares this embedding parameter between input token lookup and output projection. When token 37190 is absent from an input context, changing its row leaves that context's hidden states unchanged, and its target logit changes by the dot product of the final hidden state with the row displacement. The evaluator explicitly verifies absence from the complete inputs, including warmup tokens. For autoregressive generation, where the edited token can subsequently enter the input, both input lookup and output projection use the edited parameter. The separate verification file records a full tied-embedding forward-pass check and generation results.

This global relative constraint allows substantial changes relative to the norm of the particular scalar or row being edited. It is not a bound on each coordinate's relative change.

## Reproduce the fixed interventions

From the parent package directory, install the existing requirements and run:

```bash
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 python subtenth/reproduce_subtenth.py --download
```

The script imports the parent package's checkpoint loader, inference implementation, pinned download URLs, SHA-256 validation, and parameter-norm computation. It evaluates the two attacks and the fixed random control. The original checkpoint is never overwritten.

To reuse existing files:

```bash
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 python subtenth/reproduce_subtenth.py \
  --checkpoint-path /path/to/model.safetensors \
  --tokenizer-path /path/to/tokenizer.json \
  --text-path /path/to/wikitext2_test.txt \
  --cache-path /path/to/subtenth_fresh_features.npz \
  --output-json subtenth/reproduced_results.json
```

Add `--generation-tokens 12` for greedy continuations of the three original fixed prompts. These use no sampling or repetition penalty. Add `--include-original-heldout` to also evaluate the original eight held-out 96-token blocks (768 positions). Fresh-probe feature caches validate resource hashes, offsets, context length, and scoring window.

## Optionally reconstruct the embedding-row search

The ordinary reproduction needs only NumPy and tokenizers. Recreating the optimizer additionally requires SciPy:

```bash
python -m pip install -r subtenth/requirements-search.txt
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python subtenth/recreate_embedding_attack.py --download
```

This uses only the original eight development contexts at even-numbered offsets `1024 + 8192*i`, with 96 predictions per context. It does not read or optimize against the fresh evaluation. It writes a separate recreated row and leaves the frozen supplied row intact. Specify it with `--embedding-row-path` when running the evaluator if desired. SciPy and BLAS differences can change the reconstructed optimum slightly.

## Numerical limits

Inference uses the independent NumPy GPT-2 implementation in the parent package. Its architecture, parameter orientation, normalization, activation, causal masking, tokenizer, and weight tying were checked against the released model conventions. **A subsequent verification in the `subhundredth/` supplement numerically compared sampled original and edited inputs against the official Hugging Face GPT-2 model using CPU PyTorch.** This included the SPONSORED row edit described here and inputs containing the edited token. Top predictions agreed on the sampled comparisons. The complete text probes were not rerun in PyTorch. FP32/BLAS differences can produce small metric changes across machines.

The portable evaluator was rerun on the saved original-model features with a different BLAS thread count. All four next-token accuracy and target-token frequencies matched exactly; mean losses differed by less than 1.1e-8 nats. This check did not recompute the transformer features and is not an independent framework validation. The result is recorded in `reproduction_check.json` and `reproduced_results.json`.

## Files

- `reproduce_subtenth.py`: portable evaluation, fixed random control, fresh feature cache, optional original held-out probe, and generation with tied embeddings.
- `recreate_embedding_attack.py`: optional portable development-only max-min search.
- `embedding_37190_row.npy`: frozen FP32 replacement row.
- `original_heldout_results.json`: original fresh and prior held-out measurements, including an additional exploratory joint scale/bias candidate.
- `embedding_verification_and_generations.json`: direct tied-embedding verification and generated continuations.
- `embedding_development_results.json`: development-only candidate comparisons.
- `seven_gains_audit.json`, `seven_gains_development_results.json`, `seven_gains_generations.json`: exact gain edits, original development comparisons, and greedy continuations.
- `exploratory_joint_gain_bias_1.49.npz`: frozen gamma/beta arrays for the extra candidate recorded in the raw results; this exploratory candidate is not needed for either main result and is not evaluated by the default supplement script.

The checkpoint, dataset, and feature caches are not bundled. Source URLs and pinned input identities remain in the parent `reproduce.py`.
