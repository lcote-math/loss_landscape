INITIALIZATION-ONLY LANGUAGE-MODEL PRETRAINING STUDY
==================================================

Question
--------
When a fixed language-model architecture is trained for the same number of
updates on exactly the same examples in exactly the same order, do different
random initializations produce similar held-out loss but different final weights?

This is a small, controlled CPU experiment using byte-level transformers. It is
not a new pretraining run of a billion-parameter LLM. Read the report for the
measured result rather than treating the hypothesis as an assumed conclusion.

Start here
----------
  initialization_study_report.html  Self-contained report with embedded figure
                                    and complete analysis JSON.
  analysis.json                     Machine-readable measurements and summaries.
  initialization_study_results.json Identical standalone alias of analysis.json.
  initialization_study.png          Standalone scientific figure.
  initialization_study.svg          Vector version of the same figure.
  protocol.json                     Original frozen experimental specification.

Open the HTML file in an ordinary browser. It needs no internet connection to
show the report, figures, or embedded measurements. The external references and
relative links to other archive files are optional.

Measured outcome
----------------
Final full-validation loss (mean +/- sample standard deviation over five seeds):

  small: 1.965292 +/- 0.014450 nats/byte; max-minus-min spread 0.035228.
  large: 1.838176 +/- 0.009342 nats/byte; max-minus-min spread 0.025313.

Both spreads exceed the prespecified 0.02-nats/byte descriptive tolerance.
Nevertheless, the seeds have similar broad learning curves, and the final
cross-seed loss differences are small compared with the total learning gain.
All final parameter vectors differ. Their conditional output distributions also
differ: mean symmetric KL over the ten seed pairs is 0.098831 nats for small and
0.119260 nats for large on the fixed 8,192-prefix functional probe.

This supports a qualified version of the hypothesis, not exact independence of
the final loss from initialization. The report gives all individual seed values,
the precise evaluation selections, and the weight-distance denominators.

What was held fixed
-------------------
The supplied WikiText-2 raw train, validation, and test files were converted
directly into UTF-8 byte IDs 0 through 255. No tokenizer was fitted. Both
architectures and every initialization use the same precomputed training-window
starts, with identical batches and batch order. There is no dropout.

Only the random seed for the initial Gaussian parameter draws varies. Biases
start at zero, and LayerNorm scales start at one for every seed. All trained
parameters are subsequently updated normally, with no displacement constraint.

The frozen experiment uses:

  Model       Unique parameters    Layers    Width    Heads    Context
  small       260,736               2         96       4        128 bytes
  large       842,496               4         128      4        128 bytes

  Initialization seeds: 101, 202, 303, 404, 505
  Updates per run:      2,000
  Batch size:           16 sequences
  Targets per update:   2,048 bytes
  Exposures per run:    4,096,000 target bytes

Training windows are sampled with replacement; exposures are not distinct bytes
or an exact number of corpus passes. The models are causal pre-LayerNorm
transformers with GELU MLPs, learned positions, and tied input/output embeddings.
The exact initialization, optimizer, learning-rate schedule, gradient clipping,
arithmetic, threading, and evaluation selections are specified in protocol.json
and implemented in model.py and train.py.

Interpreting the measurements
----------------------------
Loss uses natural logarithms and is reported in nats per byte. It is not directly
comparable to the nats-per-subword-token loss of a different tokenizer.

Learning curves evaluate the same 65,536 validation target bytes at every saved
milestone. The primary endpoint uses 1,147,904 target bytes from the validation
split; final test evaluation uses 1,291,904 target bytes. These full-split
evaluations use nonoverlapping blocks of 128 targets. Context resets for each
block, the first source byte supplies context rather than a target, and the final
incomplete target block is omitted. Therefore a plotted subset loss can differ
slightly from the final full-split loss of the same checkpoint.

Before production, the descriptive tolerance for "roughly equal" was a
maximum-minus-minimum validation-loss spread <= 0.02 nats per byte over five
initializations. This is approximately a 2.02% ratio between maximum and minimum
byte perplexity. It is a chosen practical effect size, not a significance test
or a universal definition of equivalent models. Actual spreads are reported
whether or not they meet the tolerance. Sample standard deviation uses ddof=1.

Parameter distances use the global flattened Euclidean norm over all unique
learned parameters, including normalization scales and biases. The tied
embedding/readout is counted once. Own-initialization movement divides by that
run's initial norm. Pairwise endpoint distances divide by the specifically named
reference endpoint's final norm when reported as a relative distance. Absolute
distances and norms are also included. No hidden-unit alignment is performed.

Functional comparisons evaluate full 256-byte conditional distributions on the
same 8,192 fixed held-out byte prefixes. The metrics include symmetric KL,
Jensen-Shannon divergence, total variation, and argmax agreement. Symmetric KL
is half the sum of the two directional KL divergences. These are one-step
conditional comparisons, not free-generation trajectory divergences.

Similar mean loss does not imply identical predictions. Different parameter
vectors do not necessarily imply different functions, because neural networks
have parameter symmetries. The functional comparisons address that distinction
on the selected held-out prefixes.

Reproduce the complete experiment
---------------------------------
Use a fresh Python environment and unpack the archive into a writable directory.
The archive's data/*.npy arrays preserve the exact supplied corpus bytes and
the exact training/evaluation window selections; no dataset download is needed.

From the unpacked experiment directory:

  python -m pip install -r requirements.txt
  python reproduce.py --mode all

The reproduction helper rewrites absolute data and output paths in a separate
copy of the protocol and runs these stages in order:

  verify  Same-seed short training control.
  train   All specified architectures and initialization seeds.
  analyze Parameter, loss, and conditional-distribution comparisons.
  report  Self-contained HTML plus PNG and SVG figures.

By default, new files are written under reproduction/, leaving the original
protocol and measured outputs intact. To use another directory or CPU thread
count:

  python reproduce.py --mode all --destination ./rerun --threads 4

An existing reproduction directory must use the same relocated protocol;
otherwise choose a fresh destination. Changing threading, library versions,
hardware, or arithmetic can affect numerical reproducibility. The verification
control checks reproducibility within the current configured environment; it
does not certify bitwise agreement across different machines or libraries.

You can also run the stages separately:

  python reproduce.py --mode prepare
  python reproduce.py --mode verify
  python reproduce.py --mode train
  python reproduce.py --mode analyze
  python reproduce.py --mode report

To rebuild only the original report from the saved analysis without training:

  python report.py --root .

Do not rerun prepare_data.py over the original experiment directory to reproduce
the report. That setup script creates a provisional protocol; reproduce.py is
the intended portable entry point for the frozen experiment.

Code and evidence
-----------------
  model.py                 Model, initialization, and unique-parameter norms.
  train.py                 Fixed batches, optimizer, evaluations, checkpoints.
  analyze.py               Cross-seed comparisons and summary measurements.
  report.py                HTML and scientific-figure generation.
  reproduce.py             Portable reproduction driver.
  prepare_data.py           Original data-preparation procedure.
  data_manifest.json       Corpus and selection hashes, evaluation sizes.
  results/                 Per-run measurements and training logs.
  checkpoints/             Saved model states, when included in this archive.

The analysis provenance and experiment manifest describe execution controls and
the exact files used. Inspect those records rather than assuming that a short
same-seed control repeats every complete training run.

Scope
-----
There are five independently initialized runs per architecture, one dataset, one
initialization distribution, one optimizer recipe, and a finite training budget.
The experiment does not prove exact independence from initial weights, establish
behavior for all initializations, or show convergence to a global optimum. Its
results also do not establish that the independently trained models occupy
disconnected loss basins.

Related primary sources
-----------------------
  https://spencerfrei.github.io/blog/2026-08-17_pretraining_variance/
  https://aclanthology.org/2025.emnlp-main.1675/
  https://arxiv.org/abs/2209.04836

The report explains the relevance and limitations of each source. Published
results are kept separate from this experiment's measurements.
