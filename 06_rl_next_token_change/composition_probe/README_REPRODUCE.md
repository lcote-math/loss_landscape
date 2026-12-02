# Reproducing the selected arithmetic example

`reproduce_example.py` compares the same Qwen3 model immediately before and after an additional math RL run. It downloads pinned public checkpoints, uses identical prompt token IDs, generates both answers, measures the two models' next-token logits at one identical prefix, and changes an intermediate result while leaving the original model's weights fixed.

The initializer, **Qwen/Qwen3-0.6B**, was already generally posttrained. The comparison is **before versus after the additional GSM8K GRPO run** described in the [RL model card](https://huggingface.co/cmpatino/qwen-grpo-r5). It is not a comparison with a model that has never received RL. The selected example was found by exploratory screening; it is not a benchmark estimate or a randomly sampled test case.

## The exact problem

The complete user prompt, including its initial instruction, is embedded in the script:

```text
Solve this math problem. Show the three calculations concisely, then end with ANSWER: <number>.

A bakery makes 428 trays of 68 rolls each. It sells 11704 rolls. It puts all the remaining rolls into bags containing 12 rolls each. How many bags does it fill?
```

The mathematical answer is:

```text
428 × 68 = 29,104
29,104 − 11,704 = 17,400
17,400 ÷ 12 = 1,450
```

The saved original model response used `28,984` for the first product. The common-prefix probe stops immediately before its next digit, after the following authentic prefix from that response:

```text
We are given:

- Total number of trays: 428  
- Number of rolls per tray: 68  
- Total number of rolls: $ 428 \times 68 = 2
```

The script preserves the two spaces before the first two line breaks, the exact prompt, the recorded prefix token IDs, the original saved response, and its source file hash. It verifies that the prefix token IDs match. Both checkpoints receive **exactly the same complete context** for the next-token comparison, even if their freely generated answers take different paths.

## What the script runs

1. **Natural answers:** unbatched greedy generation from the user prompt, independently for each checkpoint, with an identical 800-token limit by default.
2. **Identical-prefix measurement:** raw logits and probabilities for `8` and `9` after the prefix above. Probabilities use softmax over the entire model vocabulary at temperature 1, not a renormalization over these two digits. Full-vocabulary arrays are also saved.
3. **Identical-prefix continuations:** greedy continuation from that prefix under each checkpoint.
4. **Full-product intervention on the original model:** replace the supplied prefix's first result with `29,104`, then allow the original model to continue with all its weights unchanged.
5. **Optional one-digit intervention:** append only `9` to the common prefix, producing `... = 29`, then let the original model complete the rest itself.

The script does not assume that an intervention succeeds or that the RL model gives the correct answer. It records each output and its parsed answer. A successful intermediate-result intervention demonstrates sensitivity to that supplied value. It does not by itself establish that the RL update acts only through that value or establish a general compositional-learning mechanism.

## Installation

The reference runtime is **Python 3.12**, Torch **2.7.1+cpu**, Transformers **4.51.3**, NumPy **2.3.5**, Safetensors **0.8.0**, Hugging Face Hub **0.36.2**, Tokenizers **0.21.4**, and Accelerate **1.10.1**. The pinned Python requirements are in `requirements_reproduce.txt`.

From the directory containing these files, a CPU setup is:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements_reproduce.txt
```

The checkpoint downloads occupy about **3.9 GB**, plus tokenizer files and the Python runtime. Models are loaded sequentially to limit RAM use. An 8 GB or larger RAM budget is a practical starting point for FP32 CPU execution; actual usage depends on the runtime. Inference takes longer on CPUs than on GPUs.

## Run

For the complete CPU comparison, including the optional digit intervention:

```bash
python reproduce_example.py --threads 2 --include-digit-patch --output-dir reproduction_output
```

The usual Hugging Face cache is used. To choose another cache directory:

```bash
python reproduce_example.py --cache-dir ./model_cache --threads 2 --include-digit-patch
```

To use already downloaded local checkpoint directories:

```bash
python reproduce_example.py --before-dir ../models/qwen3_06b_before --after-dir ../models/qwen3_06b_after --offline --include-digit-patch
```

These are relative examples, not required directory layouts. All checkpoint files are checked against the embedded byte counts and SHA-256 hashes, whether downloaded or supplied locally. `--offline` also works with already cached pinned snapshots.

With a compatible CUDA PyTorch installation, the same script can use a GPU:

```bash
python reproduce_example.py --device cuda --include-digit-patch --output-dir reproduction_cuda
```

Model computation remains FP32; TF32 is disabled on CUDA. Hardware, attention kernels, package versions, and thread counts can change last-bit logits and occasionally a greedy trajectory. The output records these settings. CPU and CUDA runs should not be assumed to be bit-identical.

To inspect the frozen protocol without importing ML libraries, downloading checkpoints, or running inference:

```bash
python reproduce_example.py --prepare-only --output-dir prepared_protocol
```

Natural answers default to 800 newly generated tokens. Continuations from an intermediate prefix default to 300. These can be changed with `--max-new-tokens` and `--continuation-max-new-tokens`. Check the recorded `eos` flag: an output that reaches its token limit before an end-of-sequence token is incomplete.

## Pinned models and loading conventions

| Role | Repository | Revision |
|---|---|---|
| Before additional math RL | [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) | `c1899de289a04d12100db370d81485cdf75e47ca` |
| After additional math RL | [cmpatino/qwen-grpo-r5](https://huggingface.co/cmpatino/qwen-grpo-r5) | `06c0dac913ec3ca17e3a6418c136be7bf8fcedb8` |

The before weights occupy 1,503,300,328 bytes, SHA-256 `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b`. The after weights occupy 2,384,234,968 bytes, SHA-256 `1159b651a1e50d89ce17d2ea98b664cd182e34b500aeae9a64aeddcbfac42412`.

Several details matter for a valid comparison:

- **One architecture configuration:** both checkpoints use the original model's `AutoConfig`, preserving `rope_theta=1000000`, with caching enabled. The newer RL checkpoint serialized RoPE settings differently; loading its raw config directly with Transformers 4.51.3 would otherwise use the wrong RoPE default.
- **One tokenizer:** the before tokenizer is used for both, with the after checkpoint's published chat template. This avoids a tokenizer-config serialization incompatibility between Transformers versions.
- **Same nonthinking prompt:** the script asserts that the after template equals the before template with `enable_thinking=False`. The generation prompt ends with an empty `<think>...</think>` block.
- **Tied embeddings:** input and output embedding weights must share storage. The before checkpoint stores a redundant copy of the tied output head; this is not an additional set of unique model parameters.
- **Same numerical protocol:** FP32 forward computation, SDPA attention, batch size 1, greedy decoding, identical EOS IDs `[151645,151643]`, and FP64 full-vocabulary log-softmax for reported probabilities.
- **No remote model code:** loading uses `trust_remote_code=False`.

## Output files

`protocol.json` contains the exact prompt, source prefix, token IDs, checkpoint revisions and hashes, runtime versions, raw checkpoint configs, shared architecture config, chat template, and generation settings.

`results.json` contains both natural answers, the identical-prefix scores and continuations, the original-model interventions, and the change in the `9` versus `8` logit margin. `before_results.json` and `after_results.json` provide the corresponding per-model results. Each generation includes its exact input token IDs, generated token IDs, decoded text, token limit, EOS status, and parsed answer. The raw text is retained even if the answer parser does not recognize its formatting.

The two `*_common_prefix_full_vocabulary.npz` files contain all vocabulary logits, log-probabilities, and probabilities. For example:

```python
import json
import numpy as np

with open("reproduction_output/results.json", encoding="utf-8") as f:
    result = json.load(f)

for label in ("before", "after"):
    scored = result["models"][label]["common_prefix_next_token"]
    print(label, scored["digits"], scored["logit_margin_9_minus_8"])

arrays = np.load("reproduction_output/before_common_prefix_full_vocabulary.npz")
print(arrays["probabilities"].sum())
```

The logit margin is directly interpretable as a log-odds ratio:

```text
log(p(9) / p(8)) = logit(9) − logit(8)
```

The final JSON also reports how much RL multiplies these odds at the identical context. A next-token probability is not, by itself, the probability of a completely correct final answer; those answers are measured separately by the free generations.

## Validation status

The portable script was prepared from the saved checkpoint manifest and actual recorded prefix. Its syntax and protocol-only path were checked without loading a model. Its full inference path was not separately rerun while preparing this reproduction package; the original experiment used the companion measurement scripts and saved raw outputs. Running this script generates a fresh set of measurements and does not substitute assumed values for any results.
