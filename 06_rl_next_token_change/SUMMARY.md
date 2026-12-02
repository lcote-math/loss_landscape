# A large next-token probability change after additional math RL

**Blog post reference:** both models receive the same partial arithmetic answer, and the next-token distribution changes sharply after RL. **Recovered evidence:** the original paired-checkpoint experiment, exploratory screening, exact prefixes, complete answers and full-vocabulary arrays. No RL training or new inference was run while assembling this folder.

## Model pair and norm

The before checkpoint is **Qwen/Qwen3-0.6B**; the after checkpoint is **cmpatino/qwen-grpo-r5**, an additional GSM8K GRPO run. The before model was already generally post-trained: this is not a raw pretraining-only versus post-RL comparison. Immutable revisions, file hashes, model cards, configs and tokenizer assets are included. [Checkpoint manifest](CHECKPOINTS.json)

The measured global displacement over **596,049,920 unique parameters** was

\[
\frac{\|\theta_{\rm after}-\theta_{\rm before}\|_2}{\|\theta_{\rm before}\|_2}
=0.0005661736194350431=\mathbf{0.05661736\%}.
\]

Tied input/output embeddings are counted once. [Full FP64 norm audit](composition_probe/results/parameter_norm_audit.json)

## Concrete result

The prompt asks how many bags of 12 rolls remain after making 428 trays of 68 rolls and selling 11,704 rolls. The before model's natural answer incorrectly used **428 × 68 = 28,984**, then answered **1,440**. The after model decomposed the multiplication, obtained **29,104**, then correctly answered **1,450**. [Exact prompt and complete prose](SELECTED_EXAMPLE.md)

At an identical supplied prefix ending in `428 \times 68 = 2`, both models received the same token IDs. Full-vocabulary softmax probabilities were:

| Next token | Before logit | After logit | Before probability | After probability |
|---|---:|---:|---:|---:|
| `8` | 30.192949 | 27.056911 | 99.918221% | 14.176327% |
| `9` | 23.073944 | 28.857630 | 0.080891% | 85.823406% |

The logit margin for `9` over `8` increased by **8.919724**, multiplying their odds ratio by approximately **7,478**. Next-token total variation was **0.857428**. The 14% and 85% probabilities are two competing tokens **within the after model**; they are not the before/after probabilities of the correct token. [Measured summary](composition_probe/results/measured_summary.json)

## Interpretation and limits

This establishes a concrete, large next-token change at a fixed context despite small global weight displacement. The example was selected adaptively after examining 24 arithmetic prompts; it is not a representative accuracy estimate. The after model naturally chooses different wording and a longer decomposition. Its continuation from the before model's supplied prefix first writes 29,184, then recomputes 29,104 and reaches 1,450: the increased probability of one correct digit is not itself a guarantee of correct arithmetic.

Supplying the before model with the **complete correct product** repairs its final answer; forcing only the digit `9` leads to repetition without an answer within 300 tokens. These interventions show sensitivity to the supplied intermediate result, but do not prove that the RL update acts only through that result or establish a general compositional-learning mechanism. No pretraining cross-entropy or repeated-sampling success rate was measured. [All interventions](composition_probe/results/intervention_before.json)

Start with the [original report](qwen_rl_composition_report.html), [complete selected example](SELECTED_EXAMPLE.md), and [reproduction instructions](REPRODUCE.md).
