# Experiment 02 — Random controls near pretrained GPT-2

**Reconstruction status: complete for the three archived random controls; partial evidence for the broader question asked in the blog post.** We recovered measured held-out cross-entropy controls from the same GPT-2 archive as Experiment 01. There is no recovered multi-seed sample of generic points throughout the full parameter ball. No new experiment was run during packaging.

## What was actually measured

Each control makes one random choice within a restricted family, then applies the same edit magnitude as a harmful intervention. The norm is the global relative Euclidean norm over all unique learned parameters, including biases and normalization gains, with tied embeddings counted once.

| Random control | Relative displacement, percent | Baseline CE | Control CE | CE change | Targets |
|---|---:|---:|---:|---:|---:|
| Random coordinate 654 of the period embedding, +0.15 | 0.00996292% | 3.297847427 | 3.297787923 | −0.000059504 | 3,072 |
| Seven randomly chosen final LayerNorm gains, each −0.5 | 0.08786470% | 3.577490373 | 3.580481905 | +0.002991532 | 3,072 |
| Random direction in the 768-dimensional final LayerNorm bias, norm 7.5 | 0.49814604% | 4.281386065 | 4.575977126 | +0.294591061 | 768 |

CE is cross-entropy in **nats per GPT-2 BPE next-token target**, not nats per byte. The three protocols use different text contexts; compare each control only to its own baseline.

The two smallest controls barely changed the measured loss, whereas their targeted counterparts in Experiment 01 raised it to **24.498928** and **13.588726**. The larger random-bias control did cause a measurable deterioration (perplexity **72.34 → 97.12**), although much less than the same-norm targeted bias edit (loss **27.106671**, perplexity about **5.92×10¹¹**).

## Randomization and limits

- The single-coordinate control samples from the other 767 coordinates of token 13's embedding row, excluding the selected harmful coordinate 496. Seed: 2026; sampled coordinate: 654.
- The seven-gain control samples seven coordinates from the final LayerNorm gain vector, excluding the seven selected harmful coordinates. Seed: 2026; indices: `[650, 280, 60, 358, 137, 492, 19]`.
- The bias control normalizes one Gaussian vector in the final bias block. Seed: 1729.

These are **one draw per restricted family**. They do not estimate the fraction of all points in the full 124-million-dimensional parameter ball with unchanged loss, provide confidence intervals, or establish local flatness in every direction. The scalar and seven-gain controls also condition on excluding the selected harmful coordinates. Therefore these controls are only partial evidence about “generic points in a small ball”, as the blog post notes.

The Qwen trajectory experiment elsewhere in this bundle is related but measured next-token distribution distances and generated text, not this held-out cross-entropy question.

## Files and reproduction

`measured_summary.json` contains exact control metrics. `original_source/` and the original ZIP preserve the complete source experiment, deliberately duplicated here so this folder is independently usable. `PROVENANCE.json` records its identity and hashes. Follow `REPRODUCE.md` or use the new `run_reproductions.py` launcher. The original evaluators compute controls alongside the attacks; neither training nor attack optimization is required to evaluate the frozen interventions.

The public checkpoint, tokenizer, and exact WikiText-2 text are fetched from immutable URLs and SHA-256 verified by the original code. They are not bundled. All summaries above are extracted from archived measurements; packaging did not repeat model inference.
