# Experiment 3: pretraining within a ball around random initialization

Start with [SUMMARY.md](SUMMARY.md). The main result quoted in the blog is in
[continuous_1percent/summary.json](continuous_1percent/summary.json) and
[continuous_1percent/one_percent_training_report.html](continuous_1percent/one_percent_training_report.html).

This folder contains recovered original code, exact input data, model checkpoints,
training records, and audit records. No new training was performed for this
packaging task. New files are this guide, `SUMMARY.md`, `prepare.py`,
`verify_bundle.py`, `packaging_audit.json`, the two convenience table CSVs,
and the provenance/index files.
Original recovered source and result files retain their original bytes.

## Contents

| Directory or file | Role |
|---|---|
| `continuous_1percent/` | The exact continuous 5,000-update trajectory quoted in the blog post; saved checkpoints at 0, 300, 1,000, 2,000, and 5,000 updates; every-update norm audit; optimizer/sampler state; per-window losses |
| `continuous_1percent/reference/` | Original initialization, original 5,000-step unrestricted reference, earlier 300-step reference, and exact uploaded raw WikiText bytes |
| `continuous_1percent/original_stage_training.py` | Original source that produces the unrestricted reference trajectory, recovered from the stage-comparison archive; renamed here without changing its bytes |
| `radius_comparison/` | The original matched 500-update normalized-gradient 1% and 10% runs and their unrestricted AdamW reference, for width 128, seed 1729 |
| `radius_comparison/data/` | The distinct, earlier PyTorch WikiText representation; downloaded using the unchanged original script and matched to its pinned SHA-256 values |
| `source_files.json` | Exact archive-member identities, retained-file hashes, and the deduplicated path mapping |
| `archive_provenance.json` | Original archive names, sizes, hashes, and persistent source identifiers |
| `packaging_audit.json` | Verification performed when assembling this bundle |

The original `radius_comparison/README.md` describes the broader historical
78-run pilot. This selected bundle retains the runs needed for the blog post's
1%-versus-10% comparison, not every run from that pilot. Likewise, the original
stage-training script also contains stage-comparison continuations; those
additional results are not part of this folder's claims.

## Reproduce the quoted 1% experiment

Use Python 3.12 with PyTorch 2.7.1 and NumPy 2.3.5 for the closest match. From this
folder:

```bash
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==2.3.5
python prepare.py
python verify_bundle.py
cd continuous_1percent
python train.py --prior reference --out rerun --threads 6
python independent_audit.py --results rerun --steps 1000 2000 5000 --threads 2
```

`prepare.py` recreates three data paths expected by the original evaluator,
using the identical bytes stored under `reference/data/`. It does not download,
edit, or train anything. The duplicate bytes are omitted from the ZIP.

The `rerun` directory is new; these commands preserve the recovered results.
Software and hardware changes can produce small numerical differences. The
recorded 1,000/2,000/5,000 table is one continuous trajectory; the anchor and
schedule were never restarted at those checkpoints.

To regenerate the earlier unrestricted 5,000-step reference, the original
source is included:

```bash
python original_stage_training.py --data-dir reference/data --out rerun_stage --threads 6
```

That original script also runs its subsequent stage-comparison conditions. Its
`anchor_05000.pt` is the unrestricted endpoint used for the recovery denominator.
The previously saved reference checkpoint itself is already supplied in
`reference/checkpoints/anchor_05000.pt`.

## Reproduce the supporting 1% versus 10% comparison

Run these commands from `radius_comparison/` after installing its requirements.
The exact older data bytes are already supplied, so verification is offline:

```bash
python download_data.py --verify-only
python train.py --width 128 --depth 2 --heads 4 --seed 1729 --mode none --steps 500 --warmup 25 --lr 0.003 --threads 6 --output-dir rerun_runs --run-id unrestricted --save-checkpoint
python train_projected_gradient.py --width 128 --depth 2 --heads 4 --seed 1729 --mode global --epsilon 0.01 --step-fraction 0.1 --momentum 0.9 --steps 500 --threads 6 --output-dir rerun_runs --run-id global_1percent --save-checkpoint
python train_projected_gradient.py --width 128 --depth 2 --heads 4 --seed 1729 --mode global --epsilon 0.1 --step-fraction 0.1 --momentum 0.9 --steps 500 --threads 6 --output-dir rerun_runs --run-id global_10percent --save-checkpoint
```

Both constrained runs start from the same random weights, use the same sampled
training windows and update count, and use the same normalized-gradient recipe.
The unrestricted reference uses AdamW. The original source explains this
optimizer distinction. A 100%-radius constrained run was not measured.

These supporting results use a different byte representation and test probe
from the quoted continuous run. Do not mix their losses or recovery denominators.

## Verify without training

`python verify_bundle.py` verifies original file hashes, the stored per-window
loss means, all 5,000 saved norm-audit values, and the distances of the main saved
checkpoints from the original initialization. It works before `prepare.py`
because it understands the deduplication mapping.

`python verify_bundle.py --forward` additionally rescores the two saved final
models (constrained and unrestricted) on the quoted full test protocol. This
evaluation was also performed when this bundle was assembled. Running it again
performs that evaluation on your machine. It writes its audit to a new
`verification_current.json`, preserving
the packaging audit and original records.
