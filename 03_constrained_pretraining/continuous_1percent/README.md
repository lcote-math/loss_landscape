# Learning within 1% of random initialization

This package records one continuous 5,000-update constrained language-model run.
Read `one_percent_training_report.html` for the results and limitations.

## Reproduce

Install a CPU-compatible PyTorch and NumPy, then run from the extracted directory:

```bash
python train.py --prior reference --out rerun --threads 6
python independent_audit.py --results rerun --steps 1000 2000 5000 --threads 2
```

Exact runtime: PyTorch 2.7.1+cpu, NumPy 2.3.5, Python 3.12.14.
For CPU-only wheels use the official PyTorch CPU wheel index; a generic PyTorch
install may include CUDA dependencies. A GPU is not required for this run.

`reference/checkpoints/anchor_00000.pt` is the authoritative original
initialization; `reference/data/` contains the exact uploaded bytes.
`results/checkpoints/` includes models, EMA state, sampler state, and update count.
`results/config.json` records the recipe, initial state digest, and source hashes.
`results/results.json` contains all reported losses.
`results/training.jsonl` and `results/constraint_audits.npy` record every update.
`results/training_window_ids.npy` gives every training window in consumption order.
`results/*_losses_*.npy` hold per-window held-out losses.
`results/independent_audit/` contains independently recomputed norms and test losses.

The constraint center remains the original initialization for all 5,000 updates.
The fixed global radius is 1% of that initialization's Euclidean parameter norm.
Tied input/output embeddings are counted once. Normalization gains are included.
The model has no biases. The step schedule is not restarted at checkpoints.

No test-based hyperparameter selection was performed. The step fraction 0.1
was selected by validation in the previous experiment and retained here.
The fresh 300-step result differs from the previous saved result by about
0.000066 nats/byte. Initial parameters and dataset bytes are identical, but
the old package lacks a retained sampler trace/optimizer state to identify
the precise cause. The reported long-run table is internally one trajectory.

This is one initialization and model size, not a proof of global optimality.
Earlier experiments used a different WikiText representation; compare only
losses scored on identical bytes, targets and context boundaries.
