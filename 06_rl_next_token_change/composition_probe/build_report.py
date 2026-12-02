#!/usr/bin/env python3
"""Build the measured-results report and compact reproducibility archive."""
import hashlib
import html
import json
import math
import re
import shutil
import zipfile
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
WORK=ROOT.parent
R=ROOT/'results'
OUT=WORK/'deliverables'


def read(name):
    return json.loads((R/name).read_text())


def lines(name):
    return [json.loads(s) for s in (R/name).read_text().splitlines()]


def pre(s):
    return '<pre>'+html.escape(s)+'</pre>'


def table(head, rows):
    return ('<table><thead><tr>'+''.join('<th>'+html.escape(str(s))+'</th>' for s in head)+
            '</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(s))+'</td>' for s in row)+'</tr>' for row in rows)+'</tbody></table>')


def answer(g):
    text=g['text'].replace('**','').replace('<','').replace('>','')
    m=re.findall(r'ANSWER:\s*\$?\s*(-?[\d,]+(?:\.\d+)?)',text,re.I)
    return float(m[-1].replace(',','')) if m else None


def main():
    OUT.mkdir(exist_ok=True)
    before=read('intervention_before.json')
    after=read('selected_after_probe.json')
    natural=after['unbatched_natural_generation']
    assert natural['eos'] and natural['parsed_answer']==1450
    b=before['next_token']; a=after['actual_before_prefix']
    assert b['rendered_context']==a['prompt']
    assert b['context_token_ids']==a['prompt_token_ids']
    p=np.load(R/'intervention_before_probabilities.npy')
    q=np.load(R/'selected_after_probabilities.npy')
    z=np.load(R/'intervention_before_logits.npy').astype(np.float64)
    w=np.load(R/'selected_after_logits.npy').astype(np.float64)
    assert abs(p.sum()-1)<1e-10 and abs(q.sum()-1)<1e-10
    margin_before=float(z[24]-z[23]);margin_after=float(w[24]-w[23])
    norm=read('parameter_norm_audit.json')
    original=next(x for x in lines('hard_before_generation.jsonl') if x['case_id']=='hard_bakery_06')
    completed=next(x for x in lines('hard_after_completed.jsonl') if x['case_id']=='hard_bakery_06')
    summary={
      'description':'Exploratory paired-checkpoint arithmetic composition example, measured 2026-12-02',
      'before':{'repository':'Qwen/Qwen3-0.6B','revision':'c1899de289a04d12100db370d81485cdf75e47ca'},
      'after':{'repository':'cmpatino/qwen-grpo-r5','revision':'06c0dac913ec3ca17e3a6418c136be7bf8fcedb8'},
      'baseline_scope':'Before this additional GRPO stage; the released Qwen baseline already underwent general post-training.',
      'user_prompt':before['user_prompt'],
      'common_assistant_prefix':b['assistant_prefix'],
      'identical_rendered_context_and_ids_verified':True,
      'before_answer':answer(original['generation']),
      'after_answer':natural['parsed_answer'],
      'before_natural_text':original['generation']['text'],
      'after_natural_text':natural['text'],
      'after_unbatched_vs_resumed_batch_token_ids_equal':natural['token_ids']==completed['generation']['token_ids'],
      'next_token':{str(i):{'id':i+15,'before_logit':float(z[i+15]),'after_logit':float(w[i+15]),
                          'before_probability':float(p[i+15]),'after_probability':float(q[i+15])} for i in [8,9]},
      'logit_margin_9_minus_8':{'before':margin_before,'after':margin_after,'change':margin_after-margin_before},
      'odds_multiplier_9_versus_8':math.exp(margin_after-margin_before),
      'next_token_total_variation':float(np.abs(p-q).sum()/2),
      'global_relative_parameter_displacement':norm['relative_l2_displacement'],
      'global_relative_parameter_displacement_percent':norm['relative_l2_displacement_percent'],
      'unique_parameter_count':norm['unique_parameter_count'],
      'norm_definition':norm['definition'],
      'intervention_results':[{k:v[k] for k in ['name','parsed_answer','correct','eos','generated_tokens']} for v in before['continuations']],
      'limitations':[
        'The example was selected adaptively after screening 24 arithmetic prompts; no representative benchmark accuracy is inferred.',
        'The RL checkpoint was trained on complete GSM8K problems, not on atomic operations only.',
        'The RL model changes its solution strategy and uses a longer decomposition in its natural answer.',
        'The same-prefix logit comparison is a controlled counterfactual for the RL model, which naturally chooses different wording.',
        'The RL same-prefix continuation initially writes 29,184, then explicitly recomputes 29,104 and reaches 1450.',
        'Forcing only digit9 in the before model leads to repetition and no answer within300tokens; forcing the complete correct product repairs the answer.',
        'No pretraining cross-entropy loss or randomized repeated-sampling success rate was measured.'
      ]}
    (R/'measured_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n')

    screening=[]
    before_easy={x['case_id']:x for x in lines('before_both.jsonl')}
    after_all={x['case_id']:x for x in lines('after_generation.jsonl')}
    after_hard={x['case_id']:x for x in lines('hard_after_completed.jsonl')}
    before_hard={x['case_id']:x for x in lines('hard_before_generation.jsonl')}
    for label,bb,aa in [('Original easy suite',before_easy,after_all),('Selected harder cases',before_hard,after_hard)]:
      for key,x in bb.items():
        y=aa[key]; gb=x['generation'];ga=y['generation'];ab=answer(gb);ac=answer(ga)
        screening.append({'suite':label,'case':key,'gold':x['gold'],'before_answer':ab,'after_answer':ac,
                          'before_tokens':gb['tokens'],'after_tokens':ga['tokens'],
                          'after_terminated':ga['eos'],'before_correct':ab==x['gold'],
                          'after_correct':None if ac is None else ac==x['gold']})
    (R/'screening_summary.json').write_text(json.dumps(screening,indent=2)+'\n')

    digits=table(['Next token','Before logit','After logit','Before probability','After probability'],
       [[str(i),f'{z[i+15]:.6f}',f'{w[i+15]:.6f}',f'{100*p[i+15]:.6f}%',f'{100*q[i+15]:.6f}%'] for i in [8,9]])
    arithmetic=table(['Operation','Before this GRPO run','After GRPO'],[
      ['Multiply','428 × 68 = 28,984 (wrong)','400 × 68 + 28 × 68 = 27,200 + 1,904 = 29,104'],
      ['Subtract','28,984 − 11,704 = 17,280','29,104 − 11,704 = 17,400'],
      ['Divide','17,280 ÷ 12 = 1,440','17,400 ÷ 12 = 1,450']])
    intervention=table(['Before-model condition','Final answer','Interpretation'],[
      ['Original prefix ending = 2','1,440','Reproduces the original wrong answer exactly'],
      ['Supply complete correct product: = 29,104','1,450','Correcting the first intermediate result repairs the chain'],
      ['Supply only the next correct digit: = 29','No answer within 300 tokens','Repetition; one-token repair did not suffice']])
    screen_table=table(['Suite / case','Gold','Before','After','After tokens / termination'],[
       [v['suite']+' / '+v['case'],v['gold'],v['before_answer'],v['after_answer'] if v['after_answer'] is not None else 'No final answer',
        str(v['after_tokens'])+(' / EOS' if v['after_terminated'] else ' / truncated')] for v in screening])

    body=f'''<header><p class="eyebrow">Paired checkpoint experiment · 2 December 2026</p>
    <h1>A small weight change, a repaired calculation chain</h1>
    <p class="lead">In a public Qwen3-0.6B pair, additional math RL changes the answer to an original three-operation problem from <strong>1,440</strong> to the correct <strong>1,450</strong>. The measured global relative L2 weight displacement is <strong>{norm['relative_l2_displacement_percent']:.6f}%</strong>.</p></header>
    <p>This is an exploratory, measured example. The comparison is before versus after one additional GRPO training lineage, not a never-RL pretrained model versus its first RL stage. The released baseline already underwent general post-training. The RL model also changes how it performs the calculation, including using more explicit decomposition.</p>
    <section><h2>1. Models and protocol</h2>
    {table(['Role','Repository','Pinned revision'],[[k,summary[k]['repository'],summary[k]['revision']] for k in ['before','after']])}
    <p>The RL checkpoint's author documents additional GRPO on complete GSM8K problems. This provenance is a model-author claim; the experiment independently checks the downloaded files, architecture, parameter differences, and outputs. <a href="https://huggingface.co/cmpatino/qwen-grpo-r5">RL model card</a>; <a href="https://huggingface.co/Qwen/Qwen3-0.6B">Qwen model card</a>.</p>
    <p>Both checkpoints are evaluated with CPU float32 inference, the same tokenizer and chat template, thinking disabled, and greedy decoding. Reported probabilities are a temperature-one softmax over all 151,936 vocabulary entries. They are not renormalized over the two shown digits. The selected complete post-RL answer is regenerated unbatched from the original user prompt with an 800-token limit.</p>
    <p>Compatibility matters: the after checkpoint was saved by a newer Transformers version. Both models use the original architecture configuration so that RoPE theta remains 1,000,000. The original tokenizer plus the after checkpoint's equivalent non-thinking template avoids a tokenizer serialization incompatibility. No weight quantization is used.</p></section>
    <section><h2>2. Exact user prompt</h2>{pre(before['user_prompt'])}
    <h3>Actual calculations</h3>{arithmetic}
    <p>The baseline's subtraction and division are correct conditional on its mistaken product. The after model explicitly decomposes the multiplication into smaller products. These are summaries of actual generated text; complete outputs appear below.</p></section>
    <section><h2>3. Same-prefix next-token logits</h2>
    <p>After the same user prompt, supply both models the following assistant prefix. This is the exact beginning generated by the baseline, ending immediately before its erroneous digit. It is a controlled counterfactual prefix for the after model, whose natural answer uses different wording.</p>
    {pre(b['assistant_prefix'])}
    {digits}
    <p>The logit margin z(9) − z(8) changes from <strong>{margin_before:.6f}</strong> to <strong>{margin_after:.6f}</strong>, a change of <strong>{margin_after-margin_before:.6f}</strong>. The odds of 9 versus 8 are multiplied by <strong>{summary['odds_multiplier_9_versus_8']:,.1f}</strong>. The full next-token distributions have total variation distance <strong>{summary['next_token_total_variation']:.6f}</strong>, where the maximum possible value is one.</p>
    <p>The rendered contexts and token IDs are verified identical. The correct next digit is only part of the multiplication: its probability is not the probability of producing the whole correct product or final answer.</p></section>
    <section><h2>4. Intervention with the baseline's weights unchanged</h2>{intervention}
    <p>The successful intervention supplies only the complete first arithmetic result; the model generates the subtraction, division, and final answer itself. It shows that the baseline already has the downstream abilities needed for this particular calculation once the early result is repaired. It does not show that the full RL effect is mediated by one digit.</p></section>
    <section><h2>5. What the example supports</h2>
    <p>One erroneous intermediate result can spoil a composite solution even when subsequent operations work. The trained checkpoint executes a successful chain, and the original checkpoint can execute the same downstream arithmetic when supplied the correct first result. Small global parameter displacement coexists with a large local next-token probability change.</p>
    <p>The comparison also shows a strategy change. The after model naturally spends more tokens decomposing the multiplication. When continued from the baseline's prefix, it initially writes <code>29, 184</code>, then recomputes <code>27,200 + 1,904 = 29,104</code> and reaches 1,450. Thus the evidence includes decomposition and correction, rather than isolating pure probability sharpening of an otherwise identical rollout.</p>
    <p>The paper <a href="https://arxiv.org/abs/2602.08281">New Skills or Sharper Primitives?</a> studies training on atomic operations and evaluation on compositions. This checkpoint was trained on complete math problems. This example illustrates a local compositional dependency; it does not reproduce that paper's atomic-only training design or establish the sole source of broad RL gains.</p></section>
    <section><h2>6. Parameter-norm convention</h2>
    <p>The norm flattens all unique trainable tensors, including normalization vectors, into one vector. Tied embedding/output weights are counted once. There are {norm['unique_parameter_count']:,} unique parameters across {norm['unique_tensor_count']} tensors.</p>
    {table(['Quantity','Measured value'],[['Before L2 norm',f"{norm['before_l2_norm']:.12f}"],['Difference L2 norm',f"{norm['delta_l2_norm']:.12f}"],['Relative difference',f"{norm['relative_l2_displacement']:.12f}"],['Relative difference, percent',f"{norm['relative_l2_displacement_percent']:.9f}%"],['Maximum individual tensor relative displacement',f"{norm['largest_single_tensor_relative_displacement_percent']:.6f}%"]])}
    <p>The corresponding matrices-only ratio is approximately 0.1166%; normalization vectors account for about 76.42% of the before model's squared global norm. The per-tensor audit is included. This distinction matters when comparing percentages across different norm conventions.</p></section>
    <section><h2>7. Screening and limitations</h2>
    <p>Twelve original easier problems were fixed before examining outputs. They were already solved by the baseline. Twelve harder variants were then frozen. Both models were scored on all 24 using a fixed arithmetic template. Four harder cases were selected for full generation after inspecting these conditional scores. This selected case is illustrative; the screening is not an unbiased benchmark or a repeated-sampling success-rate estimate.</p>
    <p>The canonical-template scores sometimes strongly favor different formatting or decomposition strategies. They must not be interpreted directly as unrestricted problem accuracy. All raw scores and selection records are retained. The complete natural-generation results inspected are:</p>{screen_table}
    <p>The 400-token truncation in one easier after-model answer is retained as unresolved. Four initially truncated harder after answers were continued from their exact token IDs; case 06 was additionally regenerated from scratch without batching. The resulting selected unbatched and resumed-batch token sequences are {'identical' if summary['after_unbatched_vs_resumed_batch_token_ids_equal'] else 'different; both final answers are correct'}.</p>
    <p>No pretraining cross-entropy loss was measured, and this single example cannot quantify how much of a model's overall RL improvement comes from this mechanism.</p></section>
    <section><h2>8. Complete selected outputs</h2>
    <details open><summary>Before: natural answer</summary>{pre(original['generation']['text'])}</details>
    <details open><summary>After: natural answer, unbatched</summary>{pre(natural['text'])}</details>
    <details><summary>After: controlled continuation from the before-model prefix</summary>{pre(after['same_prefix_full_assistant'])}</details>
    {''.join('<details><summary>Before intervention: '+html.escape(v['name'])+'</summary>'+pre(v['full_assistant_text'])+'</details>' for v in before['continuations'])}
    </section><footer>Raw data, exact tokens, full-vocabulary arrays, protocols, checkpoint hashes, and executable reproduction code accompany this report. Large public model weights are referenced by pinned revision and checksum rather than included in the archive.</footer>'''
    css='''body{font:17px/1.6 system-ui,sans-serif;max-width:1100px;margin:48px auto;padding:0 28px;color:#192838;background:#fbfcfe}h1{font-size:38px;line-height:1.15;letter-spacing:-.7px}h2{font-size:26px;margin-top:45px}h3{margin-top:24px}.eyebrow{color:#46637d;text-transform:uppercase;letter-spacing:1.5px;font-size:13px}.lead{font-size:22px;line-height:1.5}table{width:100%;border-collapse:collapse;font-size:14px;margin:22px 0;overflow-wrap:anywhere}th,td{text-align:left;padding:11px 12px;border:1px solid #d5dee8;vertical-align:top}th{background:#e8eff6}tr:nth-child(even){background:#f1f5f9}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#eef3f8;border-left:4px solid #426b91;padding:18px;font:14px/1.65 ui-monospace,monospace}code{font-size:.92em}details{margin:20px 0}summary{cursor:pointer;font-weight:650}a{color:#135d96}footer{margin-top:55px;border-top:1px solid #ccd8e3;padding-top:20px;color:#526577;font-size:14px}@media print{body{font-size:11pt;margin:0}details{display:block}pre{font-size:9pt}h2{break-after:avoid}tr{break-inside:avoid}}'''
    report=OUT/'qwen_rl_composition_report.html'
    report.write_text('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Qwen RL composition experiment</title><style>'+css+'</style></head><body>'+body+'</body></html>')
    shutil.copy2(R/'measured_summary.json',OUT/'qwen_rl_measured_summary.json')

    package=OUT/'qwen_rl_composition_experiment.zip'
    sources=[p for p in ROOT.rglob('*') if p.is_file() and p.suffix in ['.py','.json','.jsonl','.npy','.md','.txt'] and '__pycache__' not in p.parts]
    extras=[WORK/'norm_audit.py',WORK/'download_qwen_pair.py',WORK/'runtime/environment.json',
            WORK/'models/qwen3_06b_manifest.json',WORK/'models/qwen3_06b_tied_embeddings_verification.json']
    with zipfile.ZipFile(package,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
      manifest=[]
      for p in sources+extras:
        arc=str(p.relative_to(WORK))
        archive.write(p,arc)
        manifest.append({'path':arc,'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
      archive.write(report,report.name)
      archive.writestr('CONTENTS_SHA256.json',json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({'report':str(report),'summary':str(OUT/'qwen_rl_measured_summary.json'),
                      'archive':str(package),'archive_bytes':package.stat().st_size,
                      'measured_summary':{k:summary[k] for k in ['before_answer','after_answer','next_token_total_variation','global_relative_parameter_displacement_percent','after_unbatched_vs_resumed_batch_token_ids_equal']}},indent=2))


if __name__=='__main__':main()
