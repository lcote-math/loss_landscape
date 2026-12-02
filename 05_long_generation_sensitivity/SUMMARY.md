# Long-generation sensitivity to small parameter perturbations

**Blog post reference:** the experiment about short versus long continuations after tiny weight changes. **Recovered evidence:** complete 128-token experiment and its extension to 512 tokens. No new inference was run while assembling this folder.

## What was measured

The pretrained-only **Qwen3-0.6B-Base** model (596,049,920 unique parameters) received five fixed short prompts. Five independent Gaussian parameter directions were globally rescaled to a relative Euclidean displacement of **0.09%**:

\[
\|\theta'-\theta\|_2/\|\theta\|_2=0.0009.
\]

All unique parameters, including normalization vectors, were included; tied embeddings were counted once. Initial-token probes also used a 0.03% radius. The continuation experiment used greedy decoding and full-vocabulary temperature-1 sampling, with two sampling seeds per prompt and matched Gumbel randomness between checkpoints. The 512-token run preserved and verified every original 128-token prefix. [Protocols and data](perturbation_sensitivity/experiment_protocol512.json)

## Findings

At 0.09%, the initial most likely token and the set of five most likely tokens stayed unchanged in **25/25** prompt–direction comparisons. Mean next-token total variation was **0.00506**; the largest change among the original top-five token probabilities was **1.32 percentage points**. [Initial measurements](perturbation_sensitivity/measured_results512.json)

| Generated-token horizon | Greedy pairs with any differing token | Matched temperature-1 pairs with any differing token |
|---:|---:|---:|
| 1 | 0/25 | 1/50 |
| 20 | 3/25 | 8/50 |
| 50 | 6/25 | 18/50 |
| 128 | 13/25 | 34/50 |
| 256 | 13/25 | 42/50 |
| 384 | 14/25 | 43/50 |
| 512 | 14/25 | 45/50 |

For the first **20 whitespace-delimited words**, the extended records gave 5/25 differing greedy pairs and 16/50 differing matched-sampling pairs, counting short EOS-terminated outputs as complete. The original 128-token report had only 44 eligible sampling pairs (12 differed); the extra six become evaluable in the extension. These are different denominators, not contradictory measurements. [Complete paired text and token IDs](perturbation_sensitivity/all_paired_continuations512.json)

The mean estimated forward trajectory KL rose from **0.01953 nats at 128 tokens** to **0.05114 nats at 512**. This sums exact full-vocabulary conditional KLs along baseline sampled traces, then estimates the baseline-path expectation with just **two samples per prompt**. Ten unique reference traces are reused across five directions; the resulting 50 evaluations are not 50 independent sampled traces. [KL results](perturbation_sensitivity/measured_results512.json)

## What this supports—and the limits

Small first-token probability changes can accompany increasingly different exact output strings over longer generation. The experiment **did not use epsilon-greedy decoding**. Temperature 1 means sampling; greedy means argmax. Tokens and words are separate measurements.

“Wildly different answers” is stronger than the evidence: four of the five baseline greedy outputs mainly repeat text, and only one additional greedy branch appeared after token 128. Exact-string disagreement is not a measured semantic distance or trajectory total variation. This experiment applied random weight noise, not an RL update; it does not establish dynamical chaos, an optimal RL step scaling of 1/T, or why learned RL updates are small. No held-out pretraining cross-entropy was measured here. [Qualitative review](perturbation_sensitivity/semantic_review512.json)

Start with the [512-token report](perturbation_sensitivity/qwen_parameter_sensitivity_512_report.html), the [original 128-token report](perturbation_sensitivity/qwen_parameter_sensitivity_report.html), and [reproduction instructions](REPRODUCE.md).
