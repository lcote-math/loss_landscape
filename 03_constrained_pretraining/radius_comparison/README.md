# Pre-training inside a ball around random initialization

This package runs a paired experiment: how much held-out language-modeling improvement can a small Transformer recover while every accepted training iterate remains close to its original random initialization? It contains ordinary Python scripts, exact input identities, configurations, per-step constraint audits, and per-context losses. The models are small byte-level language models trained from scratch, rather than edited pretrained checkpoints.

The requested global distance is the relative Euclidean parameter displacement used in Section 2 and Appendix A of [*What a Weight Update Buys: Leverage Across Training Stages*](https://arxiv.org/html/2610.37719v1). The global and tensorwise experiments use separate hard constraints. A tensorwise experiment is included because a global radius can be concentrated on a small subset of the parameters.

## The measured quantity

For each architecture and initialization seed, define

\[
R(\varepsilon)=
\frac{L_{\mathrm{init}}-L_{\mathrm{constrained}}(\varepsilon)}
     {L_{\mathrm{init}}-L_{\mathrm{unrestricted}}}.
\]

All three losses are evaluated at the same held-out positions. The constrained and unrestricted models start at exactly the same initialization and receive the same sequence of training batches. The unrestricted denominator is the improvement achieved by the corresponding fixed-budget run, not an estimate of the best possible loss for that architecture.

The nominal radii are fractions, not percentages:

| CLI epsilon | Relative displacement allowed |
|---:|---:|
| `0.001` | 0.1% |
| `0.003` | 0.3% |
| `0.01` | 1% |
| `0.03` | 3% |
| `0.1` | 10% |
| `0.3` | 30% |

Keep seed-level results visible. Two initialization seeds provide a useful replication check but do not establish a precise distribution over random initializations. Values of R should not be clipped to [0,1]: a constrained run can improve on the chosen unrestricted baseline, or can perform worse than initialization.

## Frozen primary protocol

The authoritative configuration is `study_plan.json`; each run also records its own complete configuration and source-file hashes.

| Property | Setting |
|---|---|
| Architecture | Decoder-only causal Transformer, pre-LayerNorm, GELU MLPs |
| Layers | 2 at every model size |
| Widths | 64, 128, 256 |
| Attention heads | 2, 4, 8, respectively; head dimension 32 |
| Independent learned parameters | 123,200; 443,008; 1,672,448 |
| Vocabulary | 256 unmodified UTF-8 byte values |
| Context length | 128 input bytes per window |
| Initialization seeds | 1729 and 2718 |
| Training batches | 500 steps, batch size 16 |
| Training exposure | 1,024,000 next-byte prediction targets per run, sampled with replacement |
| Optimizer | AdamW, betas (0.9,0.95), epsilon 1e-8, weight decay 0 |
| Peak learning rate | 0.003 |
| Schedule | 25-step linear warmup, then cosine decay to 10% of the peak |
| Gradient clipping | Global gradient norm 1 |
| Dropout | 0 |
| Parameters and optimizer arithmetic | FP32 parameters; exact displacement audits in FP64 |
| Main conditions | Unrestricted; six global radii; six tensorwise radii |
| Main grid | 3 sizes × 2 seeds × 13 conditions = 78 runs |
| Reported endpoint | Final fixed-budget iterate; no test-based checkpoint selection |

The peak learning rate was selected from 0.0003, 0.001, and 0.003 using 200-step unrestricted validation runs at width 128, seed 1729. The calibration runs evaluate training and validation only. The selected rate and schedule are shared by all primary conditions. Any later learning-rate sensitivity runs should be recorded separately and selected using validation, rather than mixed into the frozen grid.

Training data sampling uses a separate generator seeded by `7000 + initialization_seed`. Consequently, runs with the same seed use the same byte windows across constraint settings and model widths. Model initialization and batch sampling do not share a random-number stream.

## Architecture and initialization

`model.py` supplies learned token and position embeddings, two causal attention/MLP blocks, and a final normalization. The output projection uses the same token-embedding parameter as input lookup; no second output matrix is created or counted.

Linear layers have no biases. LayerNorm learns its scale but has no bias. This deliberate choice means every learned parameter tensor has a positive initialization norm, so each tensorwise relative constraint is well-defined. It also avoids silently freezing zero-initialized bias tensors. These are pilot architecture choices, not a claim that biases are unimportant in larger language models.

Embedding and linear weights are initialized from a normal distribution with standard deviation 0.02. Attention and MLP residual output projections instead use standard deviation `0.02/sqrt(2*depth)`. LayerNorm gains start at one. With small models, those gains contribute a substantial share of the initial global squared norm. Each configuration records measured norm shares for embeddings, attention, MLPs, and normalization parameters so that this effect is visible.

The main grid explicitly passes `--depth 2`. The dataclass defaults in `model.py` are general construction defaults and should not be treated as the experimental protocol.

## Exact constraints and optimizer behavior

For the global run, write every independent learned scalar as one vector theta, with fixed anchor theta0:

\[
\|\theta-\theta_0\|_2\leq\varepsilon\|\theta_0\|_2.
\]

Equivalently, square and sum the Frobenius norms over all independent parameter tensors. Tied embeddings are counted once. All learned tensors, including normalization gains, are included; optimizer states and nonlearned buffers are excluded.

The separate tensorwise experiment imposes, for every independent named parameter tensor j,

\[
\|\theta_j-\theta_{0,j}\|_F\leq\varepsilon\|\theta_{0,j}\|_F.
\]

This is stricter than the global condition at the same epsilon and stricter than one combined ball per Transformer block. The fused QKV projection is one tensor; each other projection, embedding matrix, and normalization gain is another. Tensor grouping is part of the experimental definition.

After every AdamW proposal, `projector.py` projects back onto the fixed initialization-centered ball or balls before the next forward pass. The anchor never moves. Adam's moments are retained; this is projected Adam, not optimizer-state projection or resetting. Weight decay is disabled to avoid an additional pull toward zero.

Every accepted main-grid iterate is audited in FP64, subtracting after converting the actual stored FP32 parameters to FP64. An observed violation triggers correction and otherwise aborts the run. The projector uses a small conservative inset to protect against FP32 rounding. At epsilon 0.001, it sacrifices less than 0.1% of the nominal radius. Both nominal and actually attained displacements are recorded. Intermediate optimizer proposals may be outside the ball; accepted iterates used for model evaluation or subsequent gradients may not.

## Data and held-out evaluation

`dataset.json` pins the train, validation, and test files from the PyTorch examples distribution of WikiText-2 to revision `d5678bc8ac0cdd79dbd5e44d4130271018bcec4e`. It contains their public URLs, exact byte counts, and SHA-256 digests. `download_data.py` downloads missing files and validates every existing or new file. Training validates these identities again. The text is read as raw bytes without normalization or decoding/re-encoding.

This representation retains the source dataset's existing whitespace and preprocessing markers. Losses are **nats per byte** (or bits per byte after dividing by log(2)); they are not standard word-level or subword-token WikiText-2 perplexities. Do not compare perplexities across different tokenizations as if they were the same quantity.

Evaluation contexts are selected at fixed evenly spaced offsets, independently of model outputs:

| Split | Windows | Scored next-byte positions | Role |
|---|---:|---:|---|
| Train | 64 | 8,192 | Fixed training-loss diagnostic |
| Validation | 64 | 8,192 | Hyperparameter selection and intermediate progress |
| Test | 256 | 32,768 | Final frozen-protocol comparison |

Every window starts with fresh context and scores all 128 shifted next-byte targets. Complete input/label spans within an evaluation split do not overlap. The exact offsets are in `evaluation_protocol.json`. This is a fixed held-out probe, not a full-corpus benchmark evaluation.

Unigram and bigram count baselines in `baselines.json` are fit using the training split only, then evaluated at the same positions. They help distinguish elementary frequency learning from context-sensitive improvement. They use the full training split and are descriptive references rather than equal-compute competitors to the neural runs. They are not the denominator of R.

## Install and reproduce

Use Python 3.12 for the closest match to the original run. Run the following commands from this package directory. A normal Python environment is sufficient; no notebook or special local path is required.

For a CPU environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python download_data.py
python download_data.py --verify-only
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python evaluation.py
```

The saved pilot used PyTorch 2.7.1+cpu and NumPy 2.3.5. Matplotlib is required only for plots and analysis. If PyTorch is already installed in a compatible environment, the separate CPU-wheel command is unnecessary. There is no required `PYTHONPATH` setting for a normal installation; the temporary dependency location used during the original run is not part of the package.

A single paired comparison can be rerun into a separate output directory:

```bash
python train.py --width 128 --depth 2 --heads 4 --seed 1729 \
  --mode none --steps 500 --warmup 25 --lr 0.003 --threads 8 \
  --output-dir rerun_runs --run-id unrestricted --save-checkpoint

python train.py --width 128 --depth 2 --heads 4 --seed 1729 \
  --mode global --epsilon 0.03 --steps 500 --warmup 25 --lr 0.003 --threads 8 \
  --output-dir rerun_runs --run-id global_3percent --save-checkpoint

python train.py --width 128 --depth 2 --heads 4 --seed 1729 \
  --mode tensorwise --epsilon 0.03 --steps 500 --warmup 25 --lr 0.003 --threads 8 \
  --output-dir rerun_runs --run-id tensorwise_3percent --save-checkpoint
```

To launch a genuinely fresh full grid, copy the experiment code and manifest to a new directory. This avoids overwriting the measured results and avoids the frozen-plan mismatch check:

```bash
mkdir ../ball_pretraining_fresh
cp model.py train.py projector.py evaluation.py run_grid.py analyze.py \
  analyze_supplementary.py verify_checkpoints.py build_report.py download_data.py \
  dataset.json requirements.txt ../ball_pretraining_fresh/
cd ../ball_pretraining_fresh
python download_data.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python evaluation.py
python run_grid.py --threads 8
```

Running `run_grid.py` in a directory that already contains completed `result.json` files skips those jobs. A different requested plan raises an error if `study_plan.json` is already frozen. Use a new study directory for changes of architecture, seeds, device, radii, learning rate, or budget. Completed jobs are resumable at the job level; interrupted jobs restart from initialization, not from an optimizer checkpoint. Use a new run ID or archive an interrupted run directory if you want its log history kept separate from the restart.

The 78-run primary grid is much more work than a single demonstration. Run the single paired comparison first when checking a new machine. Full timings depend on CPU architecture, threading, projection audits, and evaluation overhead.

## Records and result analysis

After the grid, generate the tables and plots with:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python analyze.py
```

The command reads `study_plan.json` and completed results in `runs/`. Its plots also read `baselines.json`, generated by the `evaluation.py` command above. `--no-plots` produces the numerical summaries without Matplotlib or count-baseline records. It can summarize a partially completed grid, which it explicitly labels partial; rerun it after the remaining jobs finish. The single-comparison examples in `rerun_runs/` are separate demonstrations and are not automatically included in the frozen primary-grid analysis.

The main numerical summaries and figures are collected under `analysis/`:

| File | Contents |
|---|---|
| `summary.json` | Structured analysis summary and experiment scope |
| `runs.csv` | One row per completed analyzed run |
| `metrics_by_condition.csv` | Grouped losses, recovery, and displacement measurements |
| `recovery_global.csv`, `recovery_tensorwise.csv` | Radius-by-size recovery tables for the two constraints |
| `initial_norm_decomposition.csv` | Initial norm contributions by parameter group |
| `constraint_audits.csv` | Summaries of every-step bound checks |
| `recovery_curves.png` and `.pdf` | Recovery as a function of the allowed radius |
| `test_loss_curves.png` and `.pdf` | Held-out loss as a function of the allowed radius |
| `baseline_learning_curves.png` and `.pdf` | Unrestricted training/validation progress |

Use the numeric CSV/JSON records for precise values; the figures summarize them. Partial execution records must not be interpreted as a complete grid. `grid_complete.json` and the analysis completion checks indicate whether all primary conditions are available.

After the primary grid and the intended supplementary runs have finished, build the standalone results report with:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python analyze_supplementary.py
python build_report.py
```

`build_report.py` reads both analysis summaries, the count baselines, the evaluation protocol, and the dataset manifest. It refuses a partial primary grid or incomplete/failed accepted-iterate audits. It writes `analysis/RESULTS.html`, embedding the three PNG figures so that the report also works as a standalone file; links to CSV, JSON, PDF, and README files remain relative for the unpacked package. The generator needs only the Python standard library. If `analysis/checkpoint_verification.json` is present, it reports the independent saved-checkpoint verification coverage separately from the every-step audits. Run `python verify_checkpoints.py --threads 1` before report generation to produce that optional endpoint check; this reconstructs initialization and checks saved weights without training.

Each `runs/<run_id>/` contains:

- `config.json`: architecture, seed, optimizer, data seed, initialization norms, precision, and source hashes.
- `initial.json`: initialization losses at the specified evaluation positions.
- `history.jsonl`: training-batch losses, validation checkpoints, and displacement history.
- `constraint_audits.npz`: every optimizer step's raw proposal displacement, accepted displacement, bound ratio, projection count, and correction count.
- `result.json`: final losses, per-context loss arrays, detailed tensor displacement ratios, the maximum audited bound ratio, and training time.
- `checkpoint.pt`, when saved: final learned weights and associated configuration. It is not a full optimizer-resume checkpoint.

`study_plan.json` fixes the grid. `status.json` and `grid_complete.json` describe execution progress and completion. Calibration runs are labeled separately. Analysis should pair the constrained and unrestricted results by width and initialization seed, compute R from unrounded losses, and preserve the individual seeds before averaging. A missing run is missing data, not a zero or an inferred result.

Supplementary learning-rate checks are stored separately in `lr_sensitivity_runs/`; they do not overwrite or replace the primary grid. Additional optimizer diagnostics, when included, must likewise be identified separately. Projected Adam's preconditioned proposal followed by a Euclidean projection is a particular optimization procedure, not a certified solver of the constrained objective. A projected normalized-gradient comparison can help identify sensitivity to that choice. Neither a shared learning rate nor a small supplementary sweep establishes the best attainable constrained loss.

For uncertainty over the held-out text, the saved per-context losses permit a paired bootstrap of complete windows. The 128 byte losses within a context are dependent; treating every byte as an independent replicate would understate uncertainty. Such a bootstrap measures variation over the selected contexts, not over arbitrary training seeds, architectures, or datasets.

## Extending the study to GPUs and larger sizes

The scripts already accept `--device cuda`. Install a CUDA-enabled PyTorch build appropriate for the machine and verify `torch.cuda.is_available()` before launching. The CPU wheel command above is for CPU reproduction only. Model initialization is performed on the CPU before moving the parameters to the requested device, and a separate CPU generator selects the paired training windows. The GPU path has been reviewed but this pilot's measurements were made on CPU; identical seeds do not promise bitwise identical CPU/GPU optimization trajectories. The existing projector requires **FP32 learned parameters**; do not cast the entire model or its anchors to BF16/FP16. Any future mixed-precision acceleration must preserve FP32 master parameters and exact constraint auditing.

For the current byte vocabulary, context length, and bias-free architecture, the independent parameter count is

\[
P(L,d)=12Ld^2+(256+128+2L+1)d.
\]

The following larger configurations preserve the pilot's two layers and 32-dimensional attention heads:

| Approximate scale | Width | Layers | Heads | Exact parameter count |
|---|---:|---:|---:|---:|
| 10M | 640 | 2 | 20 | 10,079,360 |
| 50M | 1,440 | 2 | 45 | 50,326,560 |
| 200M | 2,880 | 2 | 90 | 200,185,920 |

These are width-scaled versions of this pilot, not proposed standard production-LLM architectures. They can be selected with `python run_grid.py --widths 640 1440 2880 --device cuda` **in a new study directory**, but the original 500-step budget and learning rate should not be assumed adequate. If you instead want a more conventional deeper architecture, edit the grid to pass explicit depth/head configurations and record that as a different scaling experiment; simply changing widths in the existing grid leaves depth fixed at two. When choosing a new learning rate, update the plan's `selection` description in the copied grid script: the current text records how this pilot's rate was chosen, rather than automatically performing a new calibration.

A bounded expansion sequence is:

1. Reproduce one small unrestricted/global/tensorwise triplet on the GPU, checking initialization norms, final loss, and every-step bound audits.
2. Select learning rates on validation for each larger architecture using unrestricted runs, then examine a limited constrained-rate sensitivity sweep. Keep test losses out of those choices.
3. Increase the training budget and save validation curves at several budgets. A 500-step comparison is a finite-budget study and can confound slow optimization with lack of attainable performance inside the ball.
4. Repeat the six-radius global and tensorwise grids with paired initializations and batches. Retain at least the existing seeds and add more before making precise width-scaling claims.
5. Before claiming relevance to larger-scale language pretraining, use a substantially larger corpus and evaluate all conditions on a fixed, genuinely held-out split. Preserve the byte setup for a clean replication; changing tokenization, context length, depth, or initialization should be a separately documented experiment.

The first larger run should be a single architecture and a few representative radii rather than the entire 10M/50M/200M grid. Profile parameter projection and FP64 audits as well as forward/backward time. The current implementation deliberately favors transparent constraints over maximum GPU throughput.

## What this experiment can and cannot establish

An achieved result gives an attainable performance level inside the specified ball for this architecture, initialization, dataset, and training procedure. A poor constrained run does not prove that no better model exists in that ball. Small relative displacement alone also does not establish lazy training: that would require checking linearization, Jacobian stability, or a separately trained linearized model.

The global norm is the requested metric, but it depends on parameterization and initialization. LayerNorm gains, matrix initialization scales, tied parameters, depth, and width affect both the denominator and how a global radius can be allocated. The measured norm decompositions and the tensorwise comparison make these effects inspectable. Neither constraint defines a universal, architecture-independent amount of learned knowledge.

The study is a CPU pilot on small, short-context byte models. Its finite-budget R curves should be interpreted as experimental measurements, not as a theorem about the capacity of modern LLMs or the minimum parameter movement necessary for language learning.

## Selected context

- [Shiromani, *What a Weight Update Buys: Leverage Across Training Stages*](https://arxiv.org/html/2610.37719v1): the relative global norm convention used here; its primary experiments concern changes between trained checkpoints.
- [Graf et al., *On Measuring Excess Capacity in Neural Networks*, NeurIPS 2022](https://proceedings.neurips.cc/paper_files/paper/2022/hash/420492060687ca7448398c4c3fa10366-Abstract-Conference.html): empirical constrained training near initialization with layerwise group norms and Lipschitz restrictions in image classification.
- [Chizat, Oyallon, and Bach, *On Lazy Training in Differentiable Programming*, NeurIPS 2019](https://proceedings.neurips.cc/paper/2019/hash/ae614c557843b1df326cb29c57225459-Abstract.html): scaling and parameterization affect linearized training behavior.
- [Ji, Telgarsky, and Xian, *Neural tangent kernels, transportation mappings, and universal approximation*, ICLR 2020](https://arxiv.org/abs/1910.06956): near-initialization approximation for sufficiently wide shallow NTK models, not a finite-Transformer pretraining curve.

These references provide context; this package makes no claim that the broad near-initialization question is new.
