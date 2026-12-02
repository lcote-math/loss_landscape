# Reproduce the archived random controls

This experiment folder deliberately includes the entire original GPT-2 intervention package. Its three original evaluators report the baseline, attack, and random control together. Use the launcher below and read these rows in the new output JSON:

| Output file | Array | Control name |
|---|---|---|
| `subpercent_results.json` | `heldout` | `random_bias_7.5_seed1729` |
| `subtenth_results.json` | `splits.fresh_heldout` | `random_seven_gains_minus_0.5_seed2026` |
| `subhundredth_results.json` | `fresh_heldout` | `period_coordinate654_plus_0.15_control` |

Each must be compared to the `baseline` row in the same array. There is one random draw per family. Repeating these scripts reproduces those fixed controls; it does not create a new multi-seed global-ball experiment.

The original and portable scalar control records differ by a rounding detail of approximately 7.45e-9 in displacement. The table in this folder uses the portable record, whose actual displacement exactly matches the primary scalar intervention. The original source documents both versions.

The complete portable instructions follow.

# Reproduce the archived GPT-2 interventions

This document and `run_reproductions.py` are **new packaging helpers**. Everything under `original_source/` is unchanged from the recovered archive. The results described in `SUMMARY.md` were already measured in that archive; they were not remeasured while packaging.

## Install

Use Python 3.10 or later on a machine that can reach Hugging Face and GitHub. From this experiment folder:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r original_source/requirements.txt
```

The required NumPy/tokenizers inference path runs on CPU. The saved independent framework check used PyTorch `2.7.1+cpu`, Transformers `4.49.0`, and NumPy `2.3.5`.

## Reproduce the main results

```bash
python run_reproductions.py --download --generation-tokens 12
```

The launcher runs all three original evaluators: sub-percent, sub-0.1%, and sub-0.01%. Each reports the baseline, the frozen attack(s), and the corresponding random control. No training or optimization is needed. It also evaluates the saved optional EOS-row intervention.

The first run downloads about 548 MB of checkpoint data plus the tokenizer and exact WikiText-2 text. Each input has an immutable source revision and SHA-256 digest in `original_source/reproduce.py` and `PROVENANCE.json`. The text is the pinned **PyTorch examples tokenized WikiText-2 test text**, not the user's separate `wiki.test.raw` upload.

Inputs and computed feature caches go to `rerun_inputs/`; new measurements go to `rerun_outputs/`. Original results stay unchanged. Subsequent runs can omit `--download`.

For only the one-scalar result:

```bash
python run_reproductions.py --phase subhundredth --download --generation-tokens 12
```

To share downloaded inputs with another experiment folder, supply `--inputs-dir /path/to/inputs`. That directory must contain `model.safetensors`, `tokenizer.json`, and `wikitext2_test.txt`; the preserved evaluator verifies their hashes. `--output-dir /path/to/outputs` selects a separate output directory.

## Optional official-framework check

Install compatible CPU PyTorch and Transformers. For the versions used in the archived check:

```bash
python -m pip install torch==2.7.1 transformers==4.49.0
python run_reproductions.py --phase framework --download
```

This compares representative baseline and period-edited inputs between NumPy and Hugging Face and generates twelve periods from the three saved prompts. It does not evaluate the complete fresh corpus probe twice.

## Optional candidate-search reconstruction

The frozen replacement rows are included. For the sub-0.1% embedding-row optimizer, see `original_source/subtenth/README.md` and `recreate_embedding_attack.py`; that optional step adds SciPy. The one-scalar main result is fully specified by its coordinate and increment and needs no search. The optional EOS optimizer's protocol and frozen result are preserved, but no complete optimizer script for that optional candidate was present in the recovered archive.

## Reading the results

Use the fresh-held-out arrays in the two supplements and the held-out array in the root evaluation. Keep the protocols separate: 768, 3,072, and 3,072 targets respectively. Loss is nats per token. FP32/BLAS differences can cause small numerical changes; use the raw records, original reproduction checks, and framework comparison to assess tolerances.

The original source README says the framework comparison includes the `SPONSORED` intervention. The saved framework JSON and script explicitly cover the period-scalar edit; this package makes only that narrower verification claim. All historical documentation is preserved unchanged.
