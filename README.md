# Small weight updates, big changes: experiments

The experiments in this repository accompany my blog post
**[Small weight updates, big changes: some mental images for pre-training and RL](https://lcotenotesonai.wordpress.com/small-weight-updates/)**.
The post explains the motivation and how the results fit together; this repository holds the code, data and results.

All code in this repository is AI written.

Background: pre-training moves the weights of a language model by an amount comparable to their norm, but RL typically moves them by only about 1/1000 of their norm. The first four experiments probe the pre-training loss landscape. The last two look at how much a tiny weight change can matter once a model generates long outputs.

## The experiments

Each folder is self-contained. Start with its `SUMMARY.md` (results and caveats); `REPRODUCE.md` explains how to rerun it.

| Folder | Question | Main result |
|---|---|---|
| [01_targeted_weight_perturbations](01_targeted_weight_perturbations/SUMMARY.md) | Can a tiny weight update destroy GPT-2? | Yes. Changing one embedding coordinate by 0.15 (0.01% of the weight norm) raises the held-out loss of GPT-2 small from 3.30 to 24.5 nats/token, and the model then outputs only periods. Other targeted edits of at most 0.5% do similar damage. |
| [02_random_weight_perturbations](02_random_weight_perturbations/SUMMARY.md) | Is the loss at *random* nearby points roughly unchanged? | Random edits of the same sizes and types barely move the loss (by under 0.003 nats/token at 0.01% and 0.09%; from 4.28 to 4.58 at 0.5%). This is only one random draw in each of three restricted families of directions. |
| [03_constrained_pretraining](03_constrained_pretraining/SUMMARY.md) | How low can the loss go if pre-training must stay within a ball of relative radius *r* around the random initialization? | A 443k-parameter byte transformer on WikiText-2. At *r* = 1% the test loss plateaus at 4.53 nats/byte within 300 updates (27.6% of the unconstrained improvement) and stays there through 5,000 updates. In a separate 500-update comparison, *r* = 10% reaches 86% of the improvement. Unconstrained training moves the weights by more than their own norm. |
| [04_random_initialization_pretraining](04_random_initialization_pretraining/SUMMARY.md) | Does the loss after *N* steps depend on the random initialization? Do the weights? | Five initializations at each of two model sizes, with identical data. Final losses agree to within 0.035 nats/byte. The trained weights are still about one weight-norm apart, and the models agree on the most likely next byte only about 77% of the time. All 70 checkpoints are included. |
| [05_long_generation_sensitivity](05_long_generation_sensitivity/SUMMARY.md) | After a tiny random weight change, do generated texts differ? | Qwen3-0.6B-Base, perturbed by 0.09% in five random directions. The first token is unchanged in 25/25 cases, but texts increasingly diverge with length: by 512 tokens, 14/25 greedy pairs and 45/50 sampled pairs differ. |
| [06_rl_next_token_change](06_rl_next_token_change/SUMMARY.md) | Given the same partial answer, does RL change the next-token probabilities a lot? | Qwen3-0.6B vs. `cmpatino/qwen-grpo-r5` (further GRPO training, a 0.057% weight change). After the prefix `428 \times 68 = 2`, the probability of the correct digit 9 goes from 0.08% to 85.8%. The example was selected from 24 arithmetic prompts; see [SELECTED_EXAMPLE.md](06_rl_next_token_change/SELECTED_EXAMPLE.md). |

## Conventions

The size of a weight update is the relative displacement ‖θ − θ₀‖ / ‖θ₀‖. Here ‖·‖ is the Euclidean norm of all unique learned parameters flattened into one vector: biases and normalization parameters are included, and tied embeddings are counted once. This is a global measure: individual coordinates or tensors can change by much larger fractions of their own size.

GPT-2 losses (folders 01–02) are in nats per BPE token; the byte-level models (03–04) report nats per byte. The two units are not comparable.

## What is included

- **Small models (03, 04):** training code, the exact data, logs, per-token losses and checkpoints are all included.
- **GPT-2 and Qwen (01, 02, 05, 06):** the public model weights are not included. The scripts download pinned revisions and check their SHA-256 hashes. Configuration and tokenizer files for the Qwen models are included.
- **Results:** all measured results, generated texts and reports (HTML) are included, so the results can be inspected without running any model.

Folders 01 and 02 deliberately contain the same original source archive, so that each can be used on its own. Use a separate Python environment for each model family; each folder lists its own requirements.

## Third-party material

- WikiText-2 (Merity et al., 2016), used in folders 01–04, is licensed under CC BY-SA 3.0.
- The Qwen3 configuration and tokenizer files in folders 05–06 come from [Qwen/Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base), [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) and [cmpatino/qwen-grpo-r5](https://huggingface.co/cmpatino/qwen-grpo-r5), all released under Apache-2.0.
- GPT-2 weights are downloaded from [openai-community/gpt2](https://huggingface.co/openai-community/gpt2) (MIT license).
