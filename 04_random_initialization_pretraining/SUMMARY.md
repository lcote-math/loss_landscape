# Random initialization and pretraining outcomes

**Blog post reference:** the unnumbered pretraining experiment beginning “if I pre-train my LLM with different randomly initialized weights for N steps”.

## What was measured

Two small causal byte transformers, with 260,736 and 842,496 unique parameters, were each trained from five independent standard random initializations for 2,000 AdamW updates on the supplied WikiText-2 data. Every run used exactly the same training windows and order: 4,096,000 target-byte exposures per run. Dropout was zero. Norm scales and biases retained their usual deterministic initialization; the Gaussian matrix draws varied.

## Findings

| Model | Full-validation mean ± sample SD (nats/byte) | Across-seed range | Mean pairwise weight distance, initial → final |
|---|---:|---:|---:|
| 260,736 parameters | 1.965292 ± 0.014450 | 0.035228 | 12.274 → 44.787 |
| 842,496 parameters | 1.838176 ± 0.009342 | 0.025313 | 20.955 → 55.141 |

Losses clustered closely compared with the roughly 3.6–3.7 nats/byte learned. On the fixed subset used for the learning curves, the final seed range was 1.04% and 0.72% of the mean learning gain, respectively. However, **both sizes exceeded the prespecified 0.02 nats/byte range tolerance**. The result supports approximate concentration, not exact independence from initialization.

The weights remained separated in their original coordinates, with no hidden-unit alignment. On 8,192 identical held-out prefixes, mean next-byte argmax agreement was 76.70% and 76.64%; symmetric KL was 0.098831 and 0.119260 nats. The trained models therefore also differed functionally. These are one-step conditional metrics, not trajectory KL.

## Relation to the blog post

This gives examples of similar finite-training performance at different parameter vectors. It does **not** establish that the checkpoints are global minima, that a landscape has a particular geometry, or that the result holds for arbitrary initialization rules or large production LLMs. Seed spread also need not decrease monotonically with training.

## Files and reconstruction

- Start with `initialization_study_report.html` and `analysis.json` (identical standalone alias: `initialization_study_results.json`).
- `data/` contains the exact corpus bytes and training/evaluation window selections.
- `checkpoints/` contains all 70 original saved model states; `results/` contains logs and per-token loss arrays.
- `model.py`, `train.py`, `analyze.py`, and `report.py` implement the experiment. `README.txt` gives full instructions.
- `same_seed_control.json`, `final_independent_audit.json`, and the manifests record verification and hashes.

From this directory, install `requirements.txt` and run `python reproduce.py --mode all`. The helper creates a separate `reproduction/` directory and rewrites paths without altering the measured originals. Public model weights are not needed for this experiment. No new training was performed while assembling this blog bundle.
