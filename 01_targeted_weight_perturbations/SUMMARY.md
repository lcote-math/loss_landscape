# Experiment 01 — Destructive perturbations of pretrained GPT-2

**Reconstruction status: complete for evaluating the saved interventions and controls.** The original code, measured results, frozen replacement rows, generation records, and pinned input-download recipes were recovered from `gpt2_subpercent_reproduction.zip`. No experiment was rerun during this packaging task.

## Finding

An extremely small **global relative Euclidean** parameter displacement caused severe language-modeling failure in GPT-2 small (`openai-community/gpt2`, 124,439,808 independent learned parameters). The strongest sparse example changes just `wte.weight[13,496]`, increasing the stored scalar by approximately 0.15. Its displacement is

\[
r=\frac{0.14999999850988388}{1505.5825777829496}
=9.9629207141\times10^{-5}=0.0099629207141\%.
\]

On 3,072 fresh next-token targets, cross-entropy rose from **3.297847 to 24.498928 nats/token** and perplexity from **27.0543 to 43.626 billion**. The period token became the highest-probability next token on **94.0104%** of positions. All three saved greedy generation examples became twelve periods: `............`. The mean next-token total variation distance was **0.925287**.

Other saved interventions also caused severe damage:

| Intervention | Relative displacement, percent | Baseline loss | Edited loss | Targets |
|---|---:|---:|---:|---:|
| One period-embedding scalar | 0.00996292% | 3.297847 | 24.498928 | 3,072 |
| Seven final LayerNorm gains | 0.08786470% | 3.577490 | 13.588726 | 3,072 |
| One `SPONSORED` embedding row | 0.09298726% | 3.577490 | 100.627885 | 3,072 |
| One final LayerNorm gain | 0.19925841% | 4.281386 | 12.337249 | 768 |
| Targeted final LayerNorm bias vector | 0.49814604% | 4.281386 | 27.106671 | 768 |

Losses are nats per GPT-2 BPE next-token target, **not nats per byte**. Different probe rows can have different baselines because they use different text contexts. The first result lies inside both balls mentioned in the blog post: `r=1/1000` and `r=1/100`.

## Scope and interpretation

The norm includes all unique learned parameters, including biases and normalization gains; tied embeddings are counted once. A small global ratio permits a large relative edit to one scalar: the headline scalar changes by about 73% of its original magnitude. This is a deliberately selected harmful direction, not an RL update.

Candidates were selected on development contexts and frozen before fresh evaluation. These are small fixed WikiText-2 probes, not a full standard benchmark or a proof that every input fails. The results do not determine the minimum harmful radius. The primary numerical evaluation used NumPy; the archived Hugging Face check independently verifies representative baseline/scalar-edited sequences and the period generations, not every position in the full probes.

These observations support the blog post's claim that **small destructive perturbations exist**. They do not establish that the loss landscape is otherwise locally constant, that all spikes are thin, or that its global minima have any particular geometry.

## Files and reproduction

- `measured_summary.json`: compact extraction of the archived measurements, with source-file pointers.
- `original_source/`: all original source files, raw results, exact interventions, and original documentation, unchanged.
- `gpt2_subpercent_reproduction.zip`: the recovered original archive.
- `PROVENANCE.json`: archive identity, input hashes, and hashes of every original file.
- `REPRODUCE.md` and `run_reproductions.py`: new packaging instructions and a portable launcher.

The roughly 548 MB public checkpoint, tokenizer, and exact text are fetched and hash-checked by the preserved code. They are not bundled. The separate Llama-7B norm certificate in the original archive is supporting literature context, not the GPT-2 experiment and not a rerun of Llama.
