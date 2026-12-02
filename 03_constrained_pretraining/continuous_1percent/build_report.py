#!/usr/bin/env python3
"""Build the experiment report from completed, independently audited records."""
import hashlib
import html
import json
import shutil
from pathlib import Path

root = Path(__file__).resolve().parent
r = root/'results'
config = json.loads((r/'config.json').read_text())
completed = json.loads((r/'completed.json').read_text())
rows = json.loads((r/'results.json').read_text())
assert completed['steps_completed'] == 5000
assert completed['violations'] == 0
for step in (1000, 2000, 5000):
    audit = json.loads((r/'independent_audit'/f'step_{step:06d}.json').read_text())
    assert audit['passed'] and abs(audit['test_loss_difference']) < 1e-6

by_step = {v['step']:v for v in rows}
initial = by_step[0]['test']['loss']
final = by_step[5000]['test']['loss']
gain = by_step[300]['test']['loss']-final
gain1000 = by_step[1000]['test']['loss']-final
free_record = json.loads((r/'independent_audit'/'unrestricted_5000_reference.json').read_text())
free_loss = free_record.get('independent_test_loss', free_record.get('test_loss'))
if free_loss is None:
    raise KeyError('Unrestricted reference audit has no recognized loss field')
recovery = (initial-final)/(initial-free_loss)
table = '\n'.join(
    f"<tr><td>{v['step']:,}</td><td>{v['targets_seen']:,}</td>"
    f"<td>{v['valid']['loss']:.9f}</td><td><strong>{v['test']['loss']:.9f}</strong></td>"
    f"<td>{100*v['relative_displacement']:.8f}%</td></tr>" for v in rows)
dataset_rows = '\n'.join(
    f"<tr><td>{html.escape(s)}</td><td>{v['bytes']:,}</td><td><code>{v['sha256']}</code></td></tr>"
    for s,v in config['dataset'].items())
report = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Learning within 1% of initialization: 1,000–5,000 updates</title>
<style>
body{{font:17px/1.6 system-ui,sans-serif;color:#142333;background:#f8fafc;margin:0}}
main{{max-width:1000px;margin:36px auto;padding:32px;background:#fff;border:1px solid #dfe6ee;border-radius:12px}}
h1{{font-size:30px;line-height:1.2}}h2{{margin-top:32px;font-size:23px}}
.lead{{font-size:20px}}.summary{{padding:16px 20px;background:#eef5ff;border-left:4px solid #2563eb}}
table{{border-collapse:collapse;width:100%;margin:20px 0;font-size:15px}}th,td{{padding:10px;border-bottom:1px solid #dfe6ee;text-align:right}}th:first-child,td:first-child{{text-align:left}}
.scroll{{overflow-x:auto}}code,pre{{font-family:ui-monospace,monospace;font-size:13px}}pre{{white-space:pre-wrap;padding:16px;background:#f1f5f9}}code{{overflow-wrap:anywhere}}
footer{{font-size:14px;color:#526174;margin-top:30px}}
</style></head><body><main>
<h1>Learning within 1% of random initialization</h1>
<p class="lead">A continuous 5,000-update run of the same 443,008-parameter byte Transformer, using the exact uploaded WikiText-2 files and a fixed global displacement bound.</p>
<div class="summary"><strong>Measured outcome:</strong> test loss changes from {initial:.6f} at initialization to {final:.6f} nats per byte at 5,000 updates. The additional reduction from update 1,000 to update 5,000 is {gain1000:.9f} nats per byte. This run reaches a plateau quickly.</div>
<h2>Full held-out evaluation</h2>
<p>Lower loss is better. Validation scores use 1,139,072 next-byte targets; test scores use 1,281,920. All rows use the same positions and context resets. The 300-update row is the fresh run’s own checkpoint.</p>
<div class="scroll"><table><thead><tr><th>Updates</th><th>Training targets processed</th><th>Validation loss</th><th>Test loss</th><th>Actual relative displacement</th></tr></thead><tbody>{table}</tbody></table></div>
<p>Total test improvement from initialization is <strong>{initial-final:.9f}</strong> nats per byte. Improvement after the first 300 updates is {gain:.9f}. All 80,000 training windows used in this trajectory are distinct; each contains 128 prediction targets. The dataset offers 84,895 such windows.</p>
<p>For context, the earlier unrestricted 5,000-update checkpoint, independently rescored on these exact test positions, has loss {free_loss:.9f}. The 1% run therefore recovers {100*recovery:.2f}% of that checkpoint’s improvement from initialization. This is a practical comparison between two optimizers: unrestricted AdamW and constrained normalized-momentum projection.</p>
<h2>Norm and training recipe</h2>
<pre>sqrt(sum_tensor ||theta_tensor − theta0_tensor||_F²)
-------------------------------------------------  ≤ 0.01
       sqrt(sum_tensor ||theta0_tensor||_F²)</pre>
<p>The anchor is the original random initialization throughout training. All independent learned tensors are counted, including LayerNorm gains; the tied embedding is counted once. This architecture has no bias parameters. The initial global norm is {config['initial_global_norm']:.12f}; the guarded projection radius is {config['projection_radius_absolute']:.12f}.</p>
<p>The model has two decoder blocks, width 128, four attention heads, a 128-byte context, and a 256-byte vocabulary. Initialization seed: 1729. Sampling seed: 8729. Each update uses 16 non-overlapping 129-byte spans selected without replacement. Training uses the previously selected normalized EMA-gradient method, momentum 0.9 and step fraction 0.1. The proposal length is 0.1 × 0.01 × ||theta0|| × s(t), where s(t)=t/25 through update 25 and sqrt(25/t) thereafter. Projection follows every update; the schedule and anchor are never restarted.</p>
<p>Every accepted update’s actual stored FP32 weights are audited in FP64. Maximum measured relative displacement: {completed['max_relative_displacement']:.12f}. Constraint violations: <strong>0 of 5,000</strong>. Evaluation uses FP64 cross entropy of FP32 logits.</p>
<h2>Independent verification and interpretation</h2>
<p>A separate evaluator imports only the model architecture, computes parameter distances in NumPy float64, and computes test loss using log-sum-exp minus the observed-token logit. It independently verifies the 1,000-, 2,000-, and 5,000-update checkpoints and their hashes.</p>
<p>These are achieved optimization results for one model, one initialization and one training order. They do not certify the best possible loss anywhere inside the ball. A nearly flat test curve is evidence about this optimization run, not a proof that more data or another model size cannot help.</p>
<p>The earlier saved 300-update model has full-test loss 4.529259442; the fresh run has {by_step[300]['test']['loss']:.9f}. The initial weights, data bytes, model and documented recipe match, but the replay is not bitwise identical. The older package does not retain its sampler/optimizer state, so the precise source of this small trajectory difference is unresolved. All entries in the table above belong to the same fresh trajectory.</p>
<p>The previously discussed 0.000358 nats/byte was an additional gain from stronger optimization in a different, earlier dataset representation. It was not the total improvement from random initialization. Do not mix absolute losses from that older corpus representation with the current table.</p>
<h2>Exact data</h2>
<p>The uploaded raw files are used as bytes without decoding, whitespace changes or re-encoding.</p>
<div class="scroll"><table><thead><tr><th>Split</th><th>Bytes</th><th>SHA-256</th></tr></thead><tbody>{dataset_rows}</tbody></table></div>
<h2>Reproduction</h2>
<p>The complete archive contains code, exact source data, the saved initialization, optimizer state at checkpoints, training-window IDs, every update’s norm audit, per-window validation/test losses, and independent verification records.</p>
<pre>python -m pip install torch numpy
python train.py --prior reference --out rerun --threads 6
python independent_audit.py --results rerun --steps 1000 2000 5000 --threads 2</pre>
<p>The recorded run uses PyTorch {html.escape(config['torch'])}, NumPy {html.escape(config['numpy'])}, Python {html.escape(config['python'])}, and a CPU. Numerical results can vary slightly across software versions or hardware.</p>
<footer>Completed 1 December 2026. Values are generated from saved run records. This experiment performs ordinary next-byte language-model training under a parameter constraint.</footer>
</main></body></html>'''
(root/'one_percent_training_report.html').write_text(report)
readme = f'''# Learning within 1% of random initialization

This package records one continuous 5,000-update constrained language-model run.
Read `one_percent_training_report.html` for the results and limitations.

## Reproduce

Install a CPU-compatible PyTorch and NumPy, then run from the extracted directory:

```bash
python train.py --prior reference --out rerun --threads 6
python independent_audit.py --results rerun --steps 1000 2000 5000 --threads 2
```

Exact runtime: PyTorch {config['torch']}, NumPy {config['numpy']}, Python {config['python']}.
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
'''
(root/'README.md').write_text(readme)
(root/'requirements.txt').write_text('torch==2.7.1\nnumpy==2.3.5\n')
summary = {
    'experiment': 'Fixed global 1% radius from random initialization',
    'parameter_count': config['parameter_count'], 'epsilon': config['epsilon'],
    'initial_norm': config['initial_global_norm'],
    'loss_unit': 'nats per byte', 'rows': rows,
    'test_gain_initial_to_5000': initial-final,
    'test_gain_300_to_5000': gain, 'test_gain_1000_to_5000': gain1000,
    'unrestricted_5000_reference_test_loss': free_loss,
    'fraction_of_unrestricted_5000_improvement_recovered': recovery,
    'maximum_relative_displacement': completed['max_relative_displacement'],
    'constraint_violations': completed['violations'],
    'independent_audits_passed': [1000,2000,5000],
}
(root/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
