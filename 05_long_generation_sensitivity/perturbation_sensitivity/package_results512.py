#!/usr/bin/env python3
"""Package the 512-token extension with its original-run dependencies."""
import json
import zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parent
r=json.loads((ROOT/'measured_results512.json').read_text())
assert r['all_five_conditions_complete']
required=['qwen_parameter_sensitivity_512_report.html','measured_results512.json',
          'all_paired_continuations512.json','qwen_parameter_sensitivity_512.png',
          'qwen_parameter_sensitivity_512.svg','semantic_review512.json']
assert all((ROOT/f).is_file() for f in required)
readme='''SAME WEIGHT PERTURBATIONS, EXTENDED TO 512 TOKENS
Qwen3-0.6B-Base / 2 December 2026

START HERE
Open qwen_parameter_sensitivity_512_report.html for the result tables, plots,
and exact paired continuations. measured_results512.json is the quantitative
summary. all_paired_continuations512.json contains all 75 perturbation pairs
and five independent-baseline controls. Every continuation includes its
original 128-token prefix; an original EOS is never restarted.

SCOPE
This extends the prior completed experiment. The model checkpoint, five
prompts, five parameter directions, 0.09% global relative L2 radius, and two
temperature-1 sampling seeds are unchanged. Only the generation limit changes
from 128 to 512 tokens. Original 0.03%/0.09% initial-token probes are inherited.
The longer run was requested after the 128-token results had been inspected.

METHOD
The runner rebuilds the KV cache from the recorded prefix. For each sampling
seed it consumes exactly 128 original-shaped 5-by-vocabulary Gumbel draws,
then continues the stream. Finished rows still consume draws. Each recorded
prefix choice is checked under teacher forcing. A short batch-5/batch-15
benchmark selects the implementation; its exact validation scope and selected
batch are recorded in run512/batch_benchmark.json. This does not claim that
all possible CPU kernels would make bitwise-identical future near-tied choices.

EOS is absorbing. Identical responses that both end before a token horizon
count as identical. Conditional KL after a reference EOS is zero.
Word metrics use whitespace-delimited units; their available denominators
can grow relative to the 128-token run. Compare token-horizon counts directly.
Generated text can be repetitive, factually incorrect, or multilingual; it
is retained verbatim. Qualitative descriptions are not a semantic benchmark.

DISTRIBUTION DIAGNOSTICS
The original first 128 positions are inherited exactly. New fixed-prefix
full-vocabulary TV and forward KL measurements cover the suffix. Sampled-path
KL sums use ten unique baseline sampled trajectories (two per prompt), reused
across five parameter directions. These are exploratory Monte Carlo estimates,
not certified bounds or 50 independent sampled reference trajectories. Greedy
path KL is a diagnostic only. Paired string disagreement is not trajectory TV.

FILES
experiment_protocol512.json and run512/execution_protocol.json record scope.
run512/baseline and run512/direction_01 ... direction_05 contain full outputs,
prefix checks, norm audits, and per-position distribution measurements.
run/ contains original-run dependencies; its experiment.py is imported by
the extension runner. Original measured_results.json is included for comparison.
Model provenance is recorded in base_model_manifest.json; tensor norms are in
base_model_norm_audit.json. Public weights and temporary large logit caches are
excluded. Plot and report generators are included.

REPRODUCTION
Use a fresh Python 3.12 environment. The measured runtime used:
torch 2.7.1+cpu, transformers 4.51.3, numpy 2.3.5, accelerate 1.10.1,
safetensors 0.8.0, huggingface_hub 0.36.2, tokenizers 0.21.4.
Plotting used matplotlib 3.10.8. Inference used CPU FP32 and six Torch threads.
Different hardware/kernels can change later near-tied decoding choices.

From the parent of the extracted perturbation_sensitivity folder, download
the public checkpoint into models/qwen3_06b_base:

python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download(
    'Qwen/Qwen3-0.6B-Base',
    revision='da87bfb608c14b7cf20ba1ce41287e8de496c0cd',
    local_dir='models/qwen3_06b_base',
)
PY

To regenerate everything numerically in a separate copy of the experiment:
python perturbation_sensitivity/inspect_base.py
python perturbation_sensitivity/run/experiment.py
python perturbation_sensitivity/run512/experiment.py
python perturbation_sensitivity/analyze_results512.py
python perturbation_sensitivity/plot_results512.py
python perturbation_sensitivity/build_report512.py

The runners write into their own directories. Keep the delivered data
separately before rerunning. Qualitative review refers to the delivered run
and is not regenerated automatically.
'''
(ROOT/'README512.txt').write_text(readme)
core=required+['README512.txt','experiment_protocol512.json','experiment_protocol.json',
 'base_model_manifest.json','base_model_norm_audit.json','measured_results.json',
 'inspect_base.py','analyze_results.py','analyze_results512.py',
 'plot_results512.py','build_report512.py','package_results512.py']
files=[ROOT/f for f in core]
for folder in ['run','run512']:
    for path in (ROOT/folder).rglob('*'):
        if not path.is_file() or 'cache' in path.relative_to(ROOT/folder).parts or '__pycache__' in path.parts:
            continue
        if path.suffix in {'.json','.jsonl','.py','.log'}:files.append(path)
archive=ROOT/'qwen_parameter_sensitivity_512_experiment.zip'
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=7) as z:
    for path in sorted(set(files)):
        z.write(path,Path('perturbation_sensitivity')/path.relative_to(ROOT))
print(json.dumps({'archive':str(archive),'bytes':archive.stat().st_size,'files':len(set(files))}))
