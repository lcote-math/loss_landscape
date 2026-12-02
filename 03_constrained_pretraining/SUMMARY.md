# Experiment 3 — constrained pretraining

**Finding:** with a fixed global 1% radius around its random initialization,
the 443,008-parameter byte Transformer learned substantially at first, then
plateaued. Extending this particular trajectory from 1,000 to 5,000 updates
barely changed held-out loss.

## The exact experiment quoted in the blog post

The architecture has two decoder blocks, width 128, four attention heads,
context 128 bytes, vocabulary 256, tied token/output embeddings, and no biases.
The initialization seed is 1729. The constraint is

\[
\frac{\|\theta_k-\theta_0\|_2}{\|\theta_0\|_2}\leq0.01.
\]

Every independent learned scalar is counted, including LayerNorm gains; the
tied embedding is counted once. The anchor stays fixed. The original norm is
27.706398404427; the guarded radius is 0.277061213404. Every stored accepted
iterate was measured in FP64 after FP32 weight storage. The maximum relative
displacement was 0.009999900612; there were zero violations in 5,000 updates.

The exact uploaded WikiText-2 raw bytes are used without normalization. Test
evaluation partitions the file into 10,015 nonoverlapping spans of 129 bytes,
scoring 128 next-byte targets per span: **1,281,920 targets**. Loss is **nats per
byte**, not word- or subword-token loss.

| Updates | Training targets processed | Test loss |
|---:|---:|---:|
| 0 | 0 | 5.565798693 |
| 300 | 614,400 | 4.529193159 |
| 1,000 | 2,048,000 | 4.529059353 |
| 2,000 | 4,096,000 | 4.529000254 |
| 5,000 | 10,240,000 | 4.529011326 |

The unrestricted 5,000-update reference has test loss **1.814785294** on these
same positions. Thus the 1% model improves by **1.036787367 nats/byte**, recovering
**27.6402%** of that unrestricted model's improvement. Its additional gain from
1,000 to 5,000 updates is only **0.000048028 nats/byte**.

Source: `continuous_1percent/summary.json`, `results/results.json`, checkpoint
files, per-window loss arrays, and `results/independent_audit/`. The original
training code, optimizer/sampler states, raw data, and unrestricted reference
are included. `README.md` gives replay commands.

## Evidence for a larger radius

A separate original 500-update comparison, using the same 443,008-parameter
architecture and initialization seed but an **earlier WikiText byte
representation and a 32,768-target test probe**, measured:

| Condition | Test loss, nats/byte | Recovery against its own unrestricted reference |
|---|---:|---:|
| Random initialization | 5.574130962 | 0% |
| 1% global radius | 4.547197461 | 28.6447% |
| 10% global radius | 2.496978196 | 85.8324% |
| Unrestricted | 1.989061244 | 100% |

Both constrained conditions used matched batches, 500 updates, and normalized
momentum projection. Their result/config/checkpoint/audit files and exact data
are in `radius_comparison/`. This supports the blog post's **r = 0.1 (10%)** claim.
**A constrained r = 1.0 (100%) run was not measured.** The original radius grid
ended at r = 0.3; its unrestricted runs cannot be relabeled as r = 1.0 runs.

## Interpretation notes

- “The loss hardly changes” applies to the plateau **after the initial learning**,
  not to the total gain from random initialization. The quoted table itself
  shows a reduction of about 1.04 nats/byte inside 1%.
- The older **0.000358 nats/byte** discussion concerned the *additional* gain
  from stronger optimization, on a different earlier data representation. It
  was not total learning from initialization.
- These are achieved finite-budget optimization results, not a proof of the
  smallest attainable loss in a ball. A plateau does not establish a global
  optimum or determine the arrangement of global minima in parameter space.
- The continuous 1% run and its unrestricted reference use different optimizers
  (normalized momentum projection versus AdamW). The recovery fraction is a
  descriptive comparison, not a controlled estimate independent of optimizer.
- These are custom small byte Transformers, not GPT-2 or frontier models. The
  global relative norm depends on parameterization and norm allocation; it
  does not force each individual matrix to move by at most 1% of its own norm.

These notes identify what the recovered evidence supports and where its scope
is narrower.
