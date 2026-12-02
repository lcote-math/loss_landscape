# Sub-percent parameter perturbations in pretrained GPT-2

## Update: a single scalar below 0.01%

The `subhundredth/` supplement gives a one-scalar modification with global relative displacement **0.0099629207%**: increase the period token's embedding coordinate `wte.weight[13,496]` by approximately 0.15. On 3,072 fresh next-token positions, perplexity increases from 27.05 to 4.36e10, and the period becomes the top prediction at 94.01% of positions. On each of three fixed prompts, greedy generation yields twelve periods. The independent NumPy implementation has now also been numerically checked against the official Hugging Face GPT-2 implementation on sampled original and edited inputs, including inputs containing edited tokens; the official implementation reproduces the three twelve-period generations. See `subhundredth/README.md` for exact edits, protocols, and verification scope.

## Update: perturbations below 0.1%

The `subtenth/` supplement provides two smaller fixed interventions and a fresh evaluation on 3,072 next-token positions: seven final LayerNorm scale edits costing approximately **0.0878647%** globally, and one tied embedding-row edit costing **0.0929873%**. The first raises fresh-probe perplexity from about 35.8 to 797,000. The second makes `SPONSORED` the top prediction at 99.1% of those positions and produces 12 consecutive `SPONSORED` tokens on each of three fixed generation prompts. See `subtenth/README.md` for exact parameters, selection and evaluation protocols, limitations, and reproduction instructions. The earlier sub-percent results below are preserved.

This package reproduces two fixed interventions in the public GPT-2 small checkpoint (`openai-community/gpt2`, 124,439,808 independent learned parameters).

1. **Final LayerNorm bias:** add a vector of Euclidean norm 7.5 pointing toward the output-embedding vector of token 37190, `SPONSORED`, after subtracting the mean vocabulary embedding. Its global relative parameter displacement is approximately **0.498146%**.
2. **One final LayerNorm scale parameter:** increase `ln_f.weight[373]` by 3. Its global relative parameter displacement is approximately **0.199258%**.

The first intervention made `SPONSORED` the highest-scoring next token at all 768 held-out positions in this probe. The second caused a severe increase in held-out language-modeling loss. The package includes the original measurements and a same-norm random bias control.

## Meaning of the norm

The denominator is the Euclidean norm of **all independent learned parameters**, including biases and LayerNorm scales, with tied embeddings counted once. Attention masks are buffers and are excluded. The measured norm is approximately 1505.5825778. The numerator is the actual parameter displacement after conversion to the checkpoint's FP32 precision.

This is a global relative norm. It does not require each edited scalar or parameter block to change by a small fraction of its own norm.

## Reproduce

Python 3.10 or later and ordinary CPU hardware suffice. Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Run from this directory:

```bash
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 python reproduce.py --download --generation-tokens 12
```

The first run downloads about 548 MB for the public checkpoint, plus a tokenizer and the WikiText-2 test text. Downloads are pinned and verified by SHA-256. The original checkpoint is opened read-only and is never overwritten. Later runs reuse local files and the feature cache.

Existing inputs can be supplied explicitly:

```bash
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 python reproduce.py \
  --checkpoint-path /path/to/model.safetensors \
  --tokenizer-path /path/to/tokenizer.json \
  --text-path /path/to/wikitext2_test.txt \
  --cache-path /path/to/new_feature_cache.npz \
  --output-json reproduced_results.json
```

The inputs must have the hashes specified in `reproduce.py`. Omit `--generation-tokens` to run only the teacher-forced next-token evaluations.

## Evaluation protocol and limits

- Sixteen blocks are selected at token offsets `1024 + 8192*i`, for `i = 0,...,15`, from the pinned public WikiText-2 test text in the PyTorch examples repository.
- Each block supplies 96 next-token predictions, using the first 96 tokens as inputs and the following 96 as labels.
- Even-numbered blocks form the development split; odd-numbered blocks form the held-out split. Each split has 768 evaluated positions.
- The interventions were selected on development data and then applied unchanged to held-out data.
- Each block starts with a fresh context. This is a **small fixed probe**, not the standard full-context WikiText-2 benchmark protocol.
- Greedy generation examples use three fixed prompts and 12 new tokens, without sampling, repetition penalties, or other decoding modifications.
- The results establish severe empirical failure on this probe, not a theorem that every possible input fails, and not the minimum destructive perturbation.
- Inference is an independent NumPy implementation following the released GPT-2 architecture. It was inspected against the parameter shapes, causal attention, layer normalization, GELU, weight tying, and tokenization conventions. A subsequent verification, documented in `subhundredth/`, compared sampled original and edited inputs and generation against the official Hugging Face model using CPU PyTorch. The complete probes were not rerun in PyTorch. Minor FP32/BLAS differences across machines are possible.

## Files

- `reproduce.py`: resource validation, feature caching, fixed interventions, evaluation, and optional generation.
- `gpt2_numpy.py`: read-only safetensors loader and NumPy GPT-2 inference.
- `original_dev_results.json`: initial development search measurements.
- `original_heldout_results.json`: fixed-candidate held-out measurements and random control.
- `original_generations.json`: original greedy generation examples.
- `reproduced_results.json`: independent rerun using the portable script.
- `llama_norm_certificate.json`: a separate checkpoint measurement of the published Llama-7B super weight and a certified upper bound on its deletion's relative norm; see below.

Checkpoint weights, installed dependencies, feature caches, and the complete WikiText-2 text are deliberately not bundled.

## Separate Llama-7B certificate

The published super-weight coordinate is `model.layers.2.mlp.down_proj.weight[3968,7003]`. The downloaded scalar in `huggyllama/llama-7b` at revision `4782ad278652c7c71b72204d462d6d01eaaf7549` is **-1.9267578125**. The Euclidean norm of its output matrix alone is **229.5364319152**. Therefore the whole-model norm is at least that large, and deleting this scalar has relative Euclidean displacement at most

\[
1.9267578125 / 229.5364319152 = 0.00839412635,
\]

or **0.839413%**. This is an upper bound, not the exact whole-model ratio. The failure evidence for this Llama intervention comes from Yu et al.'s published experiment; this package does not rerun the Llama model. The GPT-2 experiment above is separate and directly evaluated here.

## Sources

- GPT-2 checkpoint: https://huggingface.co/openai-community/gpt2
- GPT-2 reference implementation: https://github.com/openai/gpt-2/blob/master/src/model.py
- WikiText-2 text used here: https://github.com/pytorch/examples/tree/main/word_language_model/data/wikitext-2
- Yu et al., *The Super Weight in Large Language Models*: https://arxiv.org/abs/2411.07191

Pinned resource URLs and SHA-256 digests are recorded in `reproduce.py` and the generated results JSON. The Llama certificate records its own pinned revision, tensor coordinates, and byte ranges.
