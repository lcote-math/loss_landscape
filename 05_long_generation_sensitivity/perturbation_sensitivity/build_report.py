#!/usr/bin/env python3
"""Build a self-contained, inspectable report from completed measurements.

Default mode refuses incomplete experiments. --preview renders explicitly
labelled partial data solely for layout inspection. No measurements are changed.
"""
import argparse
import base64
import html
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / 'qwen_parameter_sensitivity_report.html'


def load(name):
    return json.loads((ROOT / name).read_text())


def esc(value):
    return html.escape(str(value))


def number(value, places=5):
    return '—' if value is None else f'{value:.{places}f}'


def probability(value):
    return '—' if value is None else f'{100 * value:.4f}%'


def quoted_token(value):
    return '<code class="token">' + esc(json.dumps(value, ensure_ascii=False)) + '</code>'


def table(headers, rows, caption=None):
    result = '<div class="table-scroll"><table>'
    if caption:
        result += '<caption>' + esc(caption) + '</caption>'
    result += '<thead><tr>' + ''.join('<th scope="col">' + esc(x) + '</th>' for x in headers) + '</tr></thead><tbody>'
    result += ''.join('<tr>' + ''.join('<td>' + str(x) + '</td>' for x in row) + '</tr>' for row in rows)
    return result + '</tbody></table></div>'


def word_fraction(summary, horizon):
    w = summary['word_horizons'][str(horizon)]
    return f"{w['different_word_prefix_pairs']} / {w['available_pairs']}"


def count_ratio(a, b):
    return f'{a} / {b}'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--preview', action='store_true', help='Render clearly marked incomplete data for layout checks')
    args = ap.parse_args()
    summary = load('partial_results.json' if args.preview else 'measured_results.json')
    pairs = load('partial_pairs.json' if args.preview else 'all_paired_continuations.json')
    conditions = summary['complete_conditions']
    if not args.preview:
        assert summary['all_five_conditions_complete'] and len(conditions) == 5
        assert len(pairs['perturbation_pairs']) == 75
        assert len(pairs['independent_baseline_pairs']) == 5
    protocol = summary['protocol']
    model = protocol['model']
    norm = summary['model_norm_audit']
    full_norm_audit = load('base_model_norm_audit.json')
    prompts = protocol['prompts_fixed_before_evaluation']
    prompt_map = {p['id']: p['text'] for p in prompts}
    high = summary['initial_summary']['high']
    low = summary['initial_summary']['low']
    continuation = summary['continuation_summary']
    greedy = continuation['greedy']
    sampled = continuation['temperature_one_shared_noise']
    independent = continuation['temperature_one_independent_baseline']
    review_path = ROOT / 'semantic_review.json'
    review = json.loads(review_path.read_text()) if review_path.exists() else None
    manifest_path = ROOT / 'base_model_manifest.json'
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else None
    branch_path = ROOT / 'door_branch_probabilities.json'
    branch = json.loads(branch_path.read_text()) if branch_path.exists() else None
    all_pairs = pairs['perturbation_pairs'] + pairs['independent_baseline_pairs']

    sections = []
    state = ('PREVIEW — ' if args.preview else '') + f'{len(conditions)} of 5 parameter directions complete'
    sections.append(f'''<header><p class="eyebrow">Controlled parameter-perturbation experiment · 2 December 2026</p>
      <h1>Small weight changes: next-token stability and long-continuation sensitivity</h1>
      <p class="status {'preview' if args.preview else ''}">{esc(state)}</p>
      <p class="lead">Five short prompts, five generic perturbation directions, and a pretrained Qwen model. The primary perturbations have global relative L2 radius <strong>0.09%</strong>. We compare the next-token distributions, deterministic greedy continuations, and temperature-1 samples with matched randomness.</p>
      <nav><a href="#method">Method</a><a href="#initial">Next token</a><a href="#continuations">Long outputs</a><a href="#decisions">First divergence</a><a href="#viewer">Full paired text</a><a href="#distribution">Distribution distance</a><a href="#downloads">Raw data</a></nav></header>''')

    cards = [
      (count_ratio(high['top1_flips'], high['comparisons']), 'Initial greedy-token changes'),
      (count_ratio(greedy['pairs_with_any_token_divergence'], greedy['pairs']), 'Greedy pairs with any token difference'),
      (count_ratio(sampled['pairs_with_any_token_divergence'], sampled['pairs']), 'Shared-noise sample pairs with any token difference'),
      (number(high['total_variation']['max'], 5), 'Maximum initial total variation'),
    ]
    sections.append('<section><h2>Measured overview</h2><div class="metric-grid">' + ''.join(
        '<div class="metric"><strong>' + esc(value) + '</strong><span>' + esc(label) + '</span></div>' for value, label in cards) + '</div>')
    sections.append(f'''<p>The largest absolute change in any of the original top-five token probabilities was <strong>{100 * high['max_abs_change_in_baseline_top5_probability']['max']:.4f} percentage points</strong>. At 50 words, greedy continuations differed in <strong>{word_fraction(greedy, 50)}</strong> available pairs; matched-noise samples differed in <strong>{word_fraction(sampled, 50)}</strong> available pairs.</p>
      <p class="callout"><strong>Different strings and different distributions are distinct measurements.</strong> A small change in a near-tied decision can change the following text. A text mismatch alone does not establish a large probability-distribution distance, a new capability, or dynamical chaos.</p></section>''')
    plot_path = ROOT / 'qwen_parameter_sensitivity.png'
    if plot_path.exists() and not args.preview:
        plot_data = base64.b64encode(plot_path.read_bytes()).decode('ascii')
        sections.append('<figure><img class="summary-chart" src="data:image/png;base64,' + plot_data + '" alt="Measured initial probability shifts, continuation differences, and shared-prefix survival across the five parameter directions"><figcaption>Summary of the complete measured experiment. Exact values and availability denominators appear in the tables below.</figcaption></figure>')

    method_rows = [
      ['Model', '<a href="https://huggingface.co/' + esc(model['repository']) + '">' + esc(model['repository']) + '</a>'],
      ['Pinned revision', '<code>' + esc(model['revision']) + '</code>'],
      ['Training stage / input format', 'Pretraining only; raw text continuation, no chat template'],
      ['Unique parameters', f"{norm['unique_parameters']:,} across {norm['unique_tensors']} tensors"],
      ['Global parameter norm', number(norm['global_l2'], 9)],
      ['Norm convention', esc(norm['norm_definition'])],
      ['Perturbations', 'Five independent isotropic Gaussian directions, normalized once over the full parameter vector'],
      ['Radii', '0.09% for all measurements; 0.03% for initial next-token probes only, in the same directions'],
      ['Numerics', 'FP32 model and perturbation arithmetic; FP64 probability/KL and displacement calculations'],
      ['Generation', 'Greedy argmax and unrestricted temperature-1 sampling; 128 new tokens maximum; stop at EOS'],
      ['Randomness', 'Two sampling seeds per prompt, with the same Gumbel-max noise stream in each paired condition'],
    ]
    sections.append('<section id="method"><h2>1. Method and fixed prompts</h2>' + table(['Item', 'Specification'], method_rows))
    sections.append('''<p class="equation">δ = ε ‖θ‖₂ g / ‖g‖₂, &nbsp; g ∼ N(0, I)</p>
      <p>Every model starts from the same original checkpoint. The Gaussian direction covers all unique parameter coordinates; each matrix is not separately normalized. Tied input/output embedding weights are counted once. Actual displacement is checked after FP32 rounding. Greedy decoding selects the largest next-token logit; temperature-1 sampling draws from the full model distribution. Greedy decoding need not produce the globally most probable complete sequence.</p>''')
    groups = full_norm_audit['groups']
    expected_matrix_percent = 0.09 * norm['global_l2'] / groups['matrices']['l2'] * (groups['matrices']['parameters'] / norm['unique_parameters']) ** 0.5
    sections.append('<p><strong>The denominator matters.</strong> In this checkpoint, normalization vectors contribute ' + f"{100 * groups['vectors']['squared_norm_fraction']:.2f}%" + ' of the squared global norm. The combined matrix norm is ' + number(groups['matrices']['l2'], 3) + ', compared with the global norm ' + number(norm['global_l2'], 3) + '. Since almost all coordinates are matrix entries, an isotropic perturbation at 0.09% global radius has an expected matrix-only relative displacement of approximately ' + f'{expected_matrix_percent:.3f}%' + '. A global bound does not impose that same relative bound separately on every matrix or vector.</p>')
    sections.append(table(['Prompt ID', 'Exact prompt'], [[esc(p['id']), '<code>' + esc(p['text']) + '</code>'] for p in prompts]))
    high_norms = [x for x in summary['actual_parameter_displacements'] if x['radius_label'] == 'high']
    low_norms = [x for x in summary['actual_parameter_displacements'] if x['radius_label'] == 'low']
    sections.append(table(['Direction', 'Direction seed', 'Measured low radius', 'Measured high radius'], [
      [esc(a['condition']), a['direction_seed'], f"{next(b['actual_relative_l2_percent'] for b in low_norms if b['condition'] == a['condition']):.9f}%", f"{a['actual_relative_l2_percent']:.9f}%"] for a in high_norms]))
    sections.append('</section>')

    sections.append('''<section id="initial"><h2>2. Initial next-token probabilities</h2>
      <p>These are the <strong>original model's five most likely tokens</strong> for each prompt, scored under the original model and every high-radius perturbation. Token strings are quoted so that leading spaces and newline escapes remain visible. Probabilities are full-vocabulary softmax probabilities; the five rows are not renormalized.</p>''')
    for prompt in prompts:
        top = [q for q in summary['baseline_top5_probability_ranges'] if q['prompt_id'] == prompt['id']]
        sections.append('<h3><code>' + esc(prompt['text']) + '</code></h3>')
        sections.append(table(['Token', 'Token ID', 'Baseline probability', 'Perturbed minimum', 'Perturbed maximum'], [
          [quoted_token(q['token']), q['token_id'], probability(q['baseline_probability']), probability(q['perturbed_min_probability']), probability(q['perturbed_max_probability'])] for q in top]))
    sections.append('<h3>Both radii: summary over all prompt–direction pairs</h3>')
    if high['top5_overlap_count']['min'] == 5:
        sections.append('<p>All five original top-five token sets remain unchanged under every high-radius perturbation. Their probabilities can still move within that set.</p>')
    sections.append(table(['Relative radius', 'Comparisons', 'Top-one changes', 'Mean TV', 'Maximum TV', 'Mean KL (nats)', 'Maximum top-five probability change'], [
      [label, q['comparisons'], count_ratio(q['top1_flips'], q['comparisons']), number(q['total_variation']['mean']), number(q['total_variation']['max']), number(q['forward_kl']['mean'], 7), f"{100*q['max_abs_change_in_baseline_top5_probability']['max']:.4f} percentage points"] for label, q in [('0.03%', low), ('0.09%', high)]]))
    sections.append('<p>TV denotes total variation, with range 0 to 1; it is displayed here as a fraction. KL is D<sub>KL</sub>(baseline ∥ perturbed), measured in nats. The lower-radius condition evaluates only the first next-token distributions; it has no separate long-generation sweep.</p></section>')

    sections.append('''<section id="continuations"><h2>3. Continuations at 20 words, 50 words, and the token limit</h2>
      <p>“Words” are whitespace-delimited units. An exact word comparison needs enough complete units, or a genuine EOS termination. A token-capped final unit may be incomplete and is excluded where necessary. Language switching can make whitespace counts unsuitable as linguistic word counts; such outputs remain visible in the full-text viewer.</p>''')
    long_rows = []
    for name, q in [('Greedy: baseline vs perturbed', greedy), ('Temperature 1: baseline vs perturbed, shared noise', sampled), ('Temperature 1: baseline vs baseline, independent noise', independent)]:
        for horizon in [20, 50]:
            w = q['word_horizons'][str(horizon)]
            long_rows.append([esc(name), f'{horizon} words', count_ratio(w['available_pairs'], q['pairs']), w['unavailable_pairs'], count_ratio(w['different_word_prefix_pairs'], w['available_pairs']), number(w['normalized_word_edit_distance']['mean'] if w['normalized_word_edit_distance'] else None, 4), w['early_eos_pairs']])
    sections.append(table(['Comparison', 'Horizon', 'Available / total pairs', 'Unavailable', 'Different / available', 'Mean normalized word edit distance', 'Early-EOS pairs'], long_rows))
    sections.append(table(['Comparison', 'Pairs', 'Exactly identical full token sequences', 'Different full token sequences', 'Median shared token prefix'], [
      [name, q['pairs'], q['full_token_sequence_equal'], q['pairs_with_any_token_divergence'], number(q['common_token_prefix_length']['median'], 1)] for name, q in [('Greedy perturbations', greedy), ('Shared-noise sampled perturbations', sampled), ('Independent baseline samples', independent)]]))
    sections.append('''<p>Full sequences end at EOS or the 128-token cap. Word edit distance allows insertions, deletions, and substitutions and is divided by the longer word sequence. It measures text change, not semantic difference. The independent-baseline comparison shows the variation caused by ordinary sampling with <strong>unchanged weights</strong>.</p>
      <h3>Variation by prompt at the 0.09% radius</h3>''')
    sections.append(table(['Prompt', 'Mean initial TV', 'Initial top-one changes', 'Greedy: any token difference', 'Greedy: 20-word difference / available', 'Greedy: 50-word difference / available', 'Shared-noise sampling: any token difference'], [
      ['<code>' + esc(q['prompt']) + '</code>', number(q['initial_tv']['mean']), count_ratio(q['initial_top1_flips'], len(conditions)), count_ratio(q['greedy']['pairs_with_any_token_divergence'], q['greedy']['pairs']), word_fraction(q['greedy'], 20), word_fraction(q['greedy'], 50), count_ratio(q['sample']['pairs_with_any_token_divergence'], q['sample']['pairs'])] for q in summary['by_prompt']]))
    sections.append('</section>')

    sections.append('''<section id="decisions"><h2>4. The first changed greedy decision</h2>
      <p>The original greedy continuation is replayed under each perturbed model. Up to the first changed token, both freely generated histories are identical. Therefore the first argmax change on the replayed prefix should equal the first actual greedy divergence. The execution checks this equality for every greedy pair.</p>
      <p>Token positions below are numbered from 1. Each margin is that model's own largest minus second-largest logit at the common prefix. A small margin means that a small distribution change can switch the greedy choice.</p>''')
    if branch and branch['condition'] in conditions:
        sections.append('<h3>A concrete near-tie: “had” versus “was”</h3><p>For <code>' + esc(branch['condition']) + '</code> and the door prompt, the first ' + str(branch['next_token_position_one_based'] - 1) + ' generated tokens agree. The shared generated text is:</p><pre>' + esc(branch['common_generated_prefix']) + '</pre>')
        sections.append(table(['Candidate next token', 'Baseline probability', 'Perturbed probability', 'Change'], [
            [quoted_token(t['token']), probability(t['baseline_probability']), probability(t['perturbed_probability']), f"{100 * (t['perturbed_probability'] - t['baseline_probability']):+.4f} percentage points"] for t in branch['tokens']]))
        sections.append('<p>A change of less than one percentage point switches the winning token at position ' + str(branch['next_token_position_one_based']) + '. The full-vocabulary conditional TV at this prefix is ' + number(branch['total_variation'], 6) + '. Subsequent predictions then receive different histories. The probability of perturbed “was” is reconstructed from the recorded top-two logit gap; the other probabilities are recorded directly. The recorded perturbed probability of “had” exceeds one third, so it must be second when “was” is first.</p>')
    div_rows = []
    for d in summary['greedy_first_divergence_details']:
        r = d['first_divergence_details']
        div_rows.append([esc(d['condition']), esc(d['prompt_id']), d['actual_first_divergent_token_index'] + 1, quoted_token(d['baseline_next_token']), quoted_token(d['perturbed_next_token']), number(r['baseline_top1_top2_logit_margin'], 6), number(r['perturbed_top1_top2_logit_margin'], 6), number(r['total_variation'], 6), number(r['forward_kl'], 7)])
    sections.append(table(['Direction', 'Prompt', 'First changed token', 'Baseline choice', 'Perturbed choice', 'Baseline top-two margin', 'Perturbed top-two margin', 'Conditional TV', 'Conditional KL'], div_rows))
    for d in summary['greedy_first_divergence_details']:
        sections.append('<details class="prefix-detail"><summary>' + esc(d['condition'] + ' · ' + d['prompt_id']) + ' — exact common text before the first changed token</summary><p><strong>Prompt</strong></p><pre>' + esc(prompt_map[d['prompt_id']]) + '</pre><p><strong>Shared generated prefix</strong></p><pre>' + esc(d['common_generated_prefix']) + '</pre></details>')
    sections.append('</section>')

    if review:
        reviewed = [v for k, v in review.get('conditions', {}).items() if k in conditions]
        counts = Counter()
        for v in reviewed:
            counts.update(v.get('category_counts', {}))
        coverage = sum(v.get('greedy_pair_count', len(v.get('cases', []))) for v in reviewed)
        sections.append('<section><h2>5. Qualitative inspection of changed text</h2><p>The saved manual review covers <strong>' + esc(f'{coverage} / {greedy["pairs"]}') + '</strong> greedy pairs. These categories are descriptive judgments, not an automatic semantic metric or a representative accuracy estimate. Model claims in the continuations have not been independently fact-checked.</p>')
        sections.append(table(['Descriptive category', 'Reviewed pairs'], [[esc(k.replace('_', ' ')), v] for k, v in sorted(counts.items())]))
        for v in reviewed:
            sections.append('<details><summary>' + esc(v['condition']) + ' — reviewer notes</summary><p>' + esc(v.get('conclusion', '')) + '</p>')
            for case in v.get('cases', []):
                sections.append('<p><strong>' + esc(case['prompt_id']) + ':</strong> ' + esc(case.get('note', '')) + '</p>')
            sections.append('</details>')
        sections.append('<p>Both unchanged and changed outputs can already be repetitive, inconsistent, or multilingual because this is a small raw pretrained model rather than a chat assistant.</p></section>')

    sections.append('''<section id="viewer"><h2>6. All paired continuations</h2>
      <p>Every measured perturbation pair is retained. The full view preserves the complete decoded text, including leading spaces and line breaks. Word-horizon views are derived excerpts. The independent-baseline controls use the same weights with different random seeds.</p>
      <div class="filters"><label>Comparison<select id="comparisonFilter"><option value="parameter_perturbation">Weight perturbations</option><option value="independent_baseline_sampling">Independent baseline controls</option><option value="all">All comparisons</option></select></label>
      <label>Prompt<select id="promptFilter"><option value="all">All prompts</option>''' + ''.join('<option value="' + esc(q['id']) + '">' + esc(q['id']) + '</option>' for q in prompts) + '''</select></label>
      <label>Direction<select id="directionFilter"><option value="all">All directions</option>''' + ''.join('<option value="' + esc(c) + '">' + esc(c) + '</option>' for c in conditions) + '''<option value="baseline">Baseline controls</option></select></label>
      <label>Decoding<select id="modeFilter"><option value="all">Both modes</option><option value="greedy">Greedy</option><option value="sample">Temperature 1</option></select></label>
      <label>Output view<select id="horizonFilter"><option value="full">Full decoded continuation</option><option value="20">First 20 words</option><option value="50">First 50 words</option></select></label>
      <label>Full-sequence difference<select id="differenceFilter"><option value="all">All pairs</option><option value="different">Only differing pairs</option><option value="identical">Only identical pairs</option></select></label></div>
      <div class="viewer-actions"><button id="expandVisible" type="button">Expand visible pairs</button><button id="collapseAll" type="button">Collapse pairs</button><span id="pairCount" aria-live="polite"></span></div><div id="pairList">''')
    for i, pair in enumerate(all_pairs):
        label = 'Greedy' if pair['mode'] == 'greedy' else f"Temperature 1 · seed {pair['baseline_sampling_seed']}"
        diff = 'identical token sequence' if pair['full_token_sequence_equal'] else f"first difference: token {pair['first_divergent_token_index'] + 1}"
        right_label = 'Perturbed weights' if pair['comparison'] == 'parameter_perturbation' else f"Same baseline weights · seed {pair['comparison_sampling_seed']}"
        left_label = 'Baseline weights' + (f" · seed {pair['baseline_sampling_seed']}" if pair['mode'] == 'sample' else '')
        sections.append(f'''<details class="pair" data-index="{i}" data-comparison="{esc(pair['comparison'])}" data-prompt="{esc(pair['prompt_id'])}" data-condition="{esc(pair['condition'])}" data-mode="{esc(pair['mode'])}" data-equal="{str(pair['full_token_sequence_equal']).lower()}">
          <summary><span>{esc(pair['prompt_id'])} · {esc(pair['condition'])} · {esc(label)}</span><span class="pair-state">{esc(diff)}</span></summary>
          <p class="prompt"><strong>Prompt:</strong> <code>{esc(pair['prompt'])}</code></p>
          <p class="pair-note"></p><div class="paired-columns"><div><h4>{esc(left_label)}</h4><pre class="baseline-output">{esc(pair['baseline_text'])}</pre><p class="termination">{pair['baseline_tokens']} generated tokens · {'EOS termination' if pair['baseline_eos'] else '128-token cap'}</p></div>
          <div><h4>{esc(right_label)}</h4><pre class="comparison-output">{esc(pair['comparison_text'])}</pre><p class="termination">{pair['comparison_tokens']} generated tokens · {'EOS termination' if pair['comparison_eos'] else '128-token cap'}</p></div></div></details>''')
    sections.append('</div></section>')

    sections.append('''<section id="distribution"><h2>7. Conditional and trajectory distribution measurements</h2>
      <p>At a fixed prefix, total variation is one half of the sum of absolute differences between the full-vocabulary probabilities. Forward KL compares the baseline distribution to the perturbed distribution. These are measurements of probability distributions; string edit distance is a separate quantity.</p>
      <p>For a sampled baseline trajectory, sum the conditional KL values along its prefixes. Averaging this sum over baseline samples estimates the trajectory-distribution KL. Here there are only <strong>two baseline samples per prompt: ten unique sampled trajectories</strong>, reused for all five parameter directions. The table averages across the measured directions and those same paths. This small-sample estimate carries no certified bound or confidence interval. EOS is absorbing, so terms after a reference EOS are zero.</p>''')
    kl_rows = []
    for h in ['1', '20', '50', '128']:
        a = summary['reference_path_kl_summary']['sample'][h]
        b = summary['reference_path_kl_summary']['greedy'][h]
        kl_rows.append([h, number(a['mean'], 7), number(a['min'], 7) + ' – ' + number(a['max'], 7), number(b['mean'], 7)])
    sections.append(table(['Token horizon', 'Sampled-path mean KL sum (nats)', 'Sampled path/direction range', 'Greedy-reference mean KL sum (nats)'], kl_rows))
    sections.append('<p>Greedy-reference sums are conditional diagnostics along one chosen path per prompt. They are <strong>not</strong> estimates of the full sampled trajectory-distribution KL, because greedy paths were not drawn from that distribution.</p>')
    tv_rows = []
    for mode, label in [('greedy', 'Greedy reference paths'), ('sample', 'Sampled baseline reference paths')]:
        q = summary['reference_conditional_tv_summary'][mode]
        tv_rows.append([label, number(q['mean_conditional_tv_per_trace']['mean'], 6), number(q['max_conditional_tv_per_trace']['max'], 6)])
    sections.append(table(['Fixed-prefix population', 'Mean of per-trace mean TV', 'Largest conditional TV encountered'], tv_rows))
    sections.append('</section>')

    sections.append('''<section><h2>8. Checks and limits</h2><ul>
      <li>The baseline sampled twice with identical noise reproduces all five corresponding outputs exactly.</li>
      <li>Baseline greedy generation agrees with teacher-forced argmax predictions; each perturbed greedy first divergence is checked against its first reference-prefix argmax mismatch.</li>
      <li>All recorded perturbations have a measured global relative L2 radius strictly below 0.1%.</li>
      <li>The prompt set and five direction seeds were fixed before viewing experimental outputs. This remains an exploratory single-model experiment, not a population-wide benchmark.</li>
      <li>Random directions in this parameterization can differ markedly from the direction selected by RL training.</li>
      <li>Changing weights changes the autoregressive transition rule. It is not merely changing the prompt or initial hidden state.</li>
      <li>Long-string changes do not by themselves establish chaos or explain why learned RL endpoint updates are small.</li></ul></section>''')
    sections.append('''<section id="downloads"><h2>9. Download the embedded data</h2>
      <p>This HTML report is self-contained and makes no network requests. These buttons save the data embedded in this report.</p>
      <div class="download-buttons"><button type="button" data-download="results">Measured summary JSON</button><button type="button" data-download="pairs">All paired continuations JSON</button><button type="button" data-download="protocol">Frozen protocol JSON</button><button type="button" data-download="model_manifest">Pinned model manifest JSON</button><button type="button" data-download="semantic_review">Qualitative review JSON</button><button type="button" data-download="branch_example">Near-tie example JSON</button></div>
      <p>Model source: <a href="https://huggingface.co/Qwen/Qwen3-0.6B-Base">Qwen/Qwen3-0.6B-Base</a>. Exact revision and numerical conventions are recorded above. The accompanying archive contains the executed scripts and additional raw diagnostics; model weights are referenced by revision and checksums.</p></section>
      <footer>All numerical results in this report come from the supplied measured JSON files. Full decoded continuations are preserved for direct inspection.</footer>''')

    embedded = {'results': summary, 'pairs': pairs, 'protocol': protocol, 'model_manifest': manifest, 'semantic_review': review, 'branch_example': branch, 'model_norm_audit': full_norm_audit}
    payload = json.dumps(embedded, ensure_ascii=False, separators=(',', ':'), allow_nan=False).replace('<', '\\u003c').replace('&', '\\u0026')
    css = '''
      :root{color-scheme:light;--ink:#203449;--muted:#52677b;--line:#d5dfe8;--blue:#245f91;--pale:#f1f5f9}
      figure{margin:28px 0}.summary-chart{display:block;width:100%;height:auto;border:1px solid var(--line);border-radius:5px}figcaption{font-size:13px;color:var(--muted);margin-top:8px}
      *{box-sizing:border-box}body{font:16px/1.6 system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;color:var(--ink);background:#fff;margin:0 auto;max-width:1180px;padding:38px 28px 60px}h1{font-size:clamp(28px,4vw,40px);line-height:1.16;letter-spacing:-.7px;max-width:1000px}h2{font-size:25px;line-height:1.25;margin-top:45px}h3{font-size:19px;margin-top:27px}h4{font-size:15px;margin:12px 0}.eyebrow{text-transform:uppercase;letter-spacing:1.4px;font-size:12px;color:var(--muted)}.lead{font-size:19px}.status{font-size:13px;font-weight:650;color:#265e47}.status.preview{color:#a44920}.metric-grid{display:grid;grid-template-columns:repeat(4,1fr);gap:14px}.metric{border:1px solid var(--line);border-radius:8px;padding:16px;background:var(--pale)}.metric strong{display:block;font-size:27px;line-height:1.2;color:var(--blue)}.metric span{display:block;font-size:13px;margin-top:8px;color:var(--muted)}nav{display:flex;flex-wrap:wrap;gap:8px 18px;font-size:14px;border-block:1px solid var(--line);padding:14px 0;margin-top:25px}a{color:var(--blue)}.callout{border-left:4px solid var(--blue);background:var(--pale);padding:16px 18px}.table-scroll{overflow:auto;margin:20px 0}table{border-collapse:collapse;width:100%;font-size:13px;line-height:1.45}th,td{text-align:left;vertical-align:top;border:1px solid var(--line);padding:9px 11px}th{background:#e8eff6}tr:nth-child(even){background:#f8fafc}td{font-variant-numeric:tabular-nums}caption{text-align:left;margin-bottom:8px;color:var(--muted)}code{font:13px/1.5 ui-monospace,SFMono-Regular,Consolas,monospace;overflow-wrap:anywhere}.token{white-space:pre-wrap;overflow-wrap:anywhere}.equation{font:19px/1.8 ui-monospace,monospace;background:var(--pale);padding:15px 20px;overflow-wrap:anywhere}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f4f7fa;border:1px solid #e1e7ed;border-radius:4px;padding:15px;font:14px/1.7 ui-monospace,SFMono-Regular,Consolas,monospace;margin:10px 0}details{margin:12px 0;border:1px solid var(--line);border-radius:6px;padding:0 15px}details[open]{padding-bottom:14px}summary{cursor:pointer;font-weight:600;padding:13px 0}summary::marker{color:var(--blue)}details>p{margin:12px 0}.filters{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;background:var(--pale);border:1px solid var(--line);border-radius:7px;padding:17px}.filters label{font-size:12px;color:var(--muted);font-weight:600}select{display:block;width:100%;font:14px system-ui;margin-top:5px;border:1px solid #b8c8d6;background:#fff;color:var(--ink);border-radius:4px;padding:8px}button{font:13px system-ui;border:1px solid #aebfce;background:#fff;color:var(--blue);padding:9px 13px;border-radius:4px;cursor:pointer}button:hover{background:#eaf1f7}button:focus-visible,select:focus-visible,summary:focus-visible{outline:3px solid #83b3d9;outline-offset:3px}.viewer-actions,.download-buttons{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:15px 0}#pairCount{font-size:13px;color:var(--muted);margin-left:auto}.pair summary{display:flex;gap:12px;flex-wrap:wrap;justify-content:space-between;font-size:14px}.pair-state{font-size:12px;color:var(--muted);font-weight:400}.paired-columns{display:grid;grid-template-columns:1fr 1fr;gap:18px}.pair pre{min-height:110px}.pair-note{font-size:13px;color:var(--muted)}.termination{font-size:12px;color:var(--muted)}.pair[hidden]{display:none}.prompt code{font-size:14px}footer{margin-top:42px;padding-top:20px;border-top:1px solid var(--line);font-size:13px;color:var(--muted)}
      @media(max-width:750px){body{padding:24px 16px}.metric-grid{grid-template-columns:repeat(2,1fr)}.filters{grid-template-columns:repeat(2,1fr)}.paired-columns{grid-template-columns:1fr}#pairCount{width:100%;margin-left:0}table{font-size:12px}th,td{padding:8px}h2{font-size:23px}}
      @media print{body{max-width:none;padding:0;font-size:11pt}nav,.filters,.viewer-actions,.download-buttons{display:none}.metric-grid{grid-template-columns:repeat(4,1fr)}details[hidden]{display:none}pre{font-size:9pt}h2,h3{break-after:avoid}.pair{break-inside:avoid}a{color:inherit}}
    '''
    script = '''
      const DATA=JSON.parse(document.getElementById('reportData').textContent);
      const PAIRS=DATA.pairs.perturbation_pairs.concat(DATA.pairs.independent_baseline_pairs);
      const cards=Array.from(document.querySelectorAll('details.pair'));
      const filters=['comparisonFilter','promptFilter','directionFilter','modeFilter','differenceFilter'];
      function update(){
        const f=Object.fromEntries(filters.map(id=>[id,document.getElementById(id).value]));
        const horizon=document.getElementById('horizonFilter').value;let shown=0;
        for(const card of cards){
          const d=card.dataset;
          const visible=(f.comparisonFilter==='all'||d.comparison===f.comparisonFilter)&&
            (f.promptFilter==='all'||d.prompt===f.promptFilter)&&
            (f.directionFilter==='all'||d.condition===f.directionFilter)&&
            (f.modeFilter==='all'||d.mode===f.modeFilter)&&
            (f.differenceFilter==='all'||(f.differenceFilter==='identical')===(d.equal==='true'));
          card.hidden=!visible;if(visible)shown++;
          const p=PAIRS[Number(d.index)];let a=p.baseline_text,b=p.comparison_text,note;
          if(horizon==='full'){
            note='Full raw decoded text. Shared token prefix: '+p.common_token_prefix_length+'. '+
              (p.full_token_sequence_equal?'The token sequences are identical.':'Token sequences differ; inspect the content rather than treating mismatch as a semantic score.');
          }else{
            const w=p.word_horizons[horizon];a=w.baseline.text;b=w.comparison.text;
            note=(w.available?'Comparable '+horizon+'-word view. ':'Incomplete '+horizon+'-word view: at least one capped output lacks enough complete whitespace units. ')+
              (w.available?'Normalized word edit distance: '+w.normalized_word_edit_distance.toFixed(3)+'. ':'')+
              ((w.baseline.early_eos||w.comparison.early_eos)?'An output ended with EOS before this word horizon. ':'');
          }
          card.querySelector('.baseline-output').textContent=a;
          card.querySelector('.comparison-output').textContent=b;
          card.querySelector('.pair-note').textContent=note;
        }
        document.getElementById('pairCount').textContent='Showing '+shown+' pairs · '+DATA.pairs.perturbation_pairs.length+' perturbation pairs and '+DATA.pairs.independent_baseline_pairs.length+' independent-baseline controls available';
      }
      for(const id of filters.concat(['horizonFilter']))document.getElementById(id).addEventListener('change',update);
      document.getElementById('expandVisible').addEventListener('click',()=>cards.forEach(c=>{if(!c.hidden)c.open=true}));
      document.getElementById('collapseAll').addEventListener('click',()=>cards.forEach(c=>{c.open=false}));
      const names={results:'measured_results.json',pairs:'all_paired_continuations.json',protocol:'experiment_protocol.json',model_manifest:'base_model_manifest.json',semantic_review:'semantic_review.json',branch_example:'door_branch_probabilities.json'};
      for(const button of document.querySelectorAll('[data-download]'))button.addEventListener('click',()=>{
        const key=button.dataset.download;const blob=new Blob([JSON.stringify(DATA[key],null,2)+'\\n'],{type:'application/json;charset=utf-8'});
        const url=URL.createObjectURL(blob);const a=document.createElement('a');a.href=url;a.download=names[key];a.click();setTimeout(()=>URL.revokeObjectURL(url),2000);
      });
      update();
    '''
    document = '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="color-scheme" content="light"><title>Qwen parameter sensitivity experiment</title><style>' + css + '</style></head><body>' + '\n'.join(sections) + '<script type="application/json" id="reportData">' + payload + '</script><script>' + script + '</script></body></html>'
    OUTPUT.write_text(document, encoding='utf-8')
    print(json.dumps({'report': str(OUTPUT), 'preview': args.preview, 'complete_conditions': len(conditions), 'perturbation_pairs': len(pairs['perturbation_pairs']), 'independent_baseline_pairs': len(pairs['independent_baseline_pairs']), 'bytes': OUTPUT.stat().st_size}, indent=2))


if __name__ == '__main__':
    main()
