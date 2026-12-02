#!/usr/bin/env python3
"""Render the 512-token extension from completed, measured JSON artifacts.

No model runs or data files are changed. Default mode requires all five
directions; --preview explicitly labels a partial analysis.
"""
import argparse
import base64
import html
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / 'qwen_parameter_sensitivity_512_report.html'
HORIZONS = [128, 256, 384, 512]
WORDS = [20, 50, 100, 200]


def load(name, optional=False):
    path = ROOT / name
    if path.exists():
        return json.loads(path.read_text())
    if optional:
        return None
    raise FileNotFoundError(path)


def esc(value):
    return html.escape(str(value))


def num(value, digits=5):
    return '—' if value is None else f'{value:.{digits}f}'


def ratio(a, b):
    return f'{a} / {b}'


def token(text):
    return '<code class="token">' + esc(json.dumps(text, ensure_ascii=False)) + '</code>'


def table(headers, rows):
    return ('<div class="table-scroll"><table><thead><tr>' +
            ''.join('<th scope="col">' + esc(h) + '</th>' for h in headers) +
            '</tr></thead><tbody>' +
            ''.join('<tr>' + ''.join('<td>' + str(c) + '</td>' for c in r) + '</tr>' for r in rows) +
            '</tbody></table></div>')


def count_changed(summary, horizon):
    row = summary['token_horizons'][str(horizon)]
    return ratio(row['changed_pairs'], row['available_pairs'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preview', action='store_true')
    args = parser.parse_args()
    result = load('partial_results512.json' if args.preview else 'measured_results512.json')
    pairs = load('partial_pairs512.json' if args.preview else 'all_paired_continuations512.json')
    conditions = result['complete_conditions']
    if not conditions:
        raise RuntimeError('No fully measured direction is available to render.')
    if not args.preview:
        assert result['all_five_conditions_complete'] and len(conditions) == 5
        assert len(pairs['perturbation_pairs']) == 75
        assert len(pairs['independent_baseline_pairs']) == 5
    integrity = result['old_128_token_integrity_check']
    assert integrity['all_checks_passed']
    protocol = load('experiment_protocol512.json')
    norm = load('base_model_norm_audit.json')
    benchmark = load('run512/batch_benchmark.json', optional=True)
    execution = load('run512/execution_protocol.json', optional=True)
    manifest = load('base_model_manifest.json', optional=True)
    review = load('semantic_review512.json', optional=True)
    prompts = protocol['prompts_fixed_before_evaluation']
    prompt_map = {p['id']: p['text'] for p in prompts}
    modes = [('greedy', 'Greedy'),
             ('temperature_one_shared_noise', 'Temperature 1 · shared noise'),
             ('temperature_one_independent_baseline', 'Unchanged baseline · independent noise')]
    summaries = result['continuation_summary']
    greedy = summaries['greedy']
    sample = summaries['temperature_one_shared_noise']
    initial = result['initial_summary']['high']
    kl = result['trajectory_kl_and_reference_path_estimates']
    all_pairs = pairs['perturbation_pairs'] + pairs['independent_baseline_pairs']
    prefix_checks = []
    batches = []
    for condition in ['baseline'] + conditions:
        directory = ROOT / 'run512' / condition
        for path in sorted(directory.glob('prefix_checks_*.json')):
            prefix_checks.append({'file': f'{condition}/{path.name}', **json.loads(path.read_text())})
        generation_path = directory / 'generations.json'
        if generation_path.exists():
            rows = json.loads(generation_path.read_text())
            batches.append({'condition': condition,
                            'batch_sizes': sorted({r['extension_batch_size'] for r in rows}),
                            'generation_records': len(rows)})
    replay_actual = [r for r in prefix_checks if not r['tag'].startswith('benchmark') and r['all_compatible']]
    rejected = [r for r in prefix_checks if not r['all_compatible']]
    norms_match = all(r.get('exactly_matches_original_high_radius_audit') is True
                      for r in result['actual_parameter_displacements'])
    assert norms_match and len(result['actual_parameter_displacements']) == len(conditions)
    out = []
    status = ('PREVIEW · ' if args.preview else '') + f'{len(conditions)} of 5 directions complete'
    out.append('''<header><p class="eyebrow">A continuation of the controlled parameter experiment</p>
      <h1>What changes between 128 and 512 tokens?</h1>''')
    out.append('<p class="status' + (' preview' if args.preview else '') + '">' + esc(status) + '</p>')
    out.append('''<p class="lead">The same pretrained Qwen model, five prompts, five parameter directions, and matched sampling streams. Each parameter perturbation remains at <strong>0.09% global relative L2 distance</strong>. Every previously recorded token is retained; unfinished outputs continue to at most 512 tokens.</p>
      <nav><a href="#horizons">Longer horizons</a><a href="#late">New divergences</a><a href="#distributions">Probability distributions</a><a href="#method">Method and checks</a><a href="#words">Word horizons</a><a href="#viewer">Full paired text</a><a href="#downloads">Embedded data</a></nav></header>''')
    cards = [(count_changed(greedy, 512), 'Greedy pairs differing by token 512'),
             (ratio(greedy['after_128_tokens']['newly_divergent_at_tokens_129_to_512'], greedy['after_128_tokens']['identical_through_128_pairs']), 'New greedy differences among pairs identical through 128'),
             (count_changed(sample, 512), 'Shared-noise sample pairs differing by token 512'),
             (num(kl['sample']['horizons']['512']['mean_nats'], 4), 'Exploratory sampled-trajectory KL at 512, nats')]
    out.append('<section><h2>Measured overview</h2><div class="metric-grid">' + ''.join(
        '<div class="metric"><strong>' + esc(a) + '</strong><span>' + esc(b) + '</span></div>' for a, b in cards) + '</div>')
    out.append('<p>Greedy disagreement changes from <strong>' + count_changed(greedy, 128) + '</strong> pairs at 128 tokens to <strong>' + count_changed(greedy, 512) + '</strong> at 512. Shared-noise sampling changes from <strong>' + count_changed(sample, 128) + '</strong> to <strong>' + count_changed(sample, 512) + '</strong>.</p>')
    out.append('''<p class="callout"><strong>Three separate observations.</strong> Token-prefix disagreement measures whether a particular decoded path branches. Conditional TV measures how much the models disagree when given exactly the same prefix. Summed conditional KL, averaged over baseline samples, estimates trajectory-distribution change. These measurements answer different questions.</p></section>''')
    chart = ROOT / 'qwen_parameter_sensitivity_512.png'
    if chart.exists() and not args.preview:
        out.append('<figure><img class="summary-chart" alt="Identical-prefix survival and cumulative sampled trajectory KL through 512 tokens" src="data:image/png;base64,' + base64.b64encode(chart.read_bytes()).decode('ascii') + '"><figcaption>All curves use the same fixed prompts and directions. Individual-direction KL lines are descriptive; they are not confidence intervals.</figcaption></figure>')

    out.append('''<section id="horizons"><h2>1. How disagreement changes with horizon</h2>
      <p>Counts below compare generated token IDs. EOS is included and then treated as absorbing. Two identical terminated sequences remain identical at later horizons; the experiment does not force them to continue. Different EOS timing counts as a divergence.</p>''')
    rows = []
    for key, label in modes:
        s = summaries[key]
        for horizon in HORIZONS:
            t = s['token_horizons'][str(horizon)]
            rows.append([esc(label), horizon, ratio(t['changed_pairs'], t['available_pairs']),
                         t['identical_pairs'], ratio(t['available_pairs'], s['pairs']),
                         t['either_sequence_terminated_by_horizon']])
    out.append(table(['Comparison', 'Token horizon', 'Different / available', 'Identical', 'Available / all pairs', 'Pairs with an EOS by horizon'], rows))
    out.append('<h3>Where the first difference occurs</h3>')
    out.append(table(['Comparison', 'Tokens 1–128', '129–256', '257–384', '385–512', 'No difference through 512'], [
        [esc(label)] + [summaries[key]['first_divergence_histogram'][bin_] for bin_ in ['1-128', '129-256', '257-384', '385-512', 'none_through_512']]
        for key, label in modes]))
    out.append('''<p>Each pair appears in exactly one first-difference bin. The independent-baseline controls use identical weights with two independent sampling seeds; their differences show ordinary sampling variability. Shared-noise disagreement describes the chosen coupling and is not an estimate of trajectory total variation.</p>
      <h3>Variation across the five prompts</h3>''')
    out.append(table(['Prompt', 'Greedy different at 128', 'Greedy different at 512', 'New greedy differences after 128', 'Shared-noise different at 128', 'Shared-noise different at 512'], [
        ['<code>' + esc(q['prompt']) + '</code>', count_changed(q['greedy'], 128), count_changed(q['greedy'], 512),
         ratio(q['greedy']['after_128_tokens']['newly_divergent_at_tokens_129_to_512'], q['greedy']['after_128_tokens']['identical_through_128_pairs']),
         count_changed(q['sample'], 128), count_changed(q['sample'], 512)] for q in result['by_prompt']]))
    out.append('</section>')

    out.append('''<section id="late"><h2>2. Pairs that first diverge after token 128</h2>
      <p>This isolates the new information from the longer run. A pair that already differed at token 23 is not counted as a new divergence simply because its later text also differs. Token numbers are one-based: a first difference at token 129 means all first 128 tokens agree.</p>''')
    out.append(table(['Comparison', 'Identical through 128', 'Of these, both still active at 128', 'New differences at 129–512', 'Still identical through 512'], [
        [esc(label), s['after_128_tokens']['identical_through_128_pairs'], s['after_128_tokens']['identical_and_both_nonterminated_at_128_pairs'], s['after_128_tokens']['newly_divergent_at_tokens_129_to_512'], s['after_128_tokens']['still_identical_through_512']]
        for key, label in modes[:2] for s in [summaries[key]]]))
    new_greedy = [r for r in result['greedy_first_divergence_details'] if r['actual_first_divergent_token_index'] >= 128]
    if new_greedy:
        out.append('<h3>The newly changed greedy decisions</h3>')
        out.append(table(['Direction', 'Prompt', 'First changed token', 'Baseline token', 'Perturbed token', 'Baseline top-two logit gap', 'Perturbed top-two logit gap', 'Conditional TV', 'Conditional KL, nats'], [
            [esc(r['condition']), esc(r['prompt_id']), r['actual_first_divergent_token_index'] + 1,
             token(r['baseline_next_token']), token(r['perturbed_next_token']),
             num(r['first_divergence_details']['baseline_top1_top2_logit_margin'], 6),
             num(r['first_divergence_details']['perturbed_top1_top2_logit_margin'], 6),
             num(r['first_divergence_details']['total_variation'], 6), num(r['first_divergence_details']['forward_kl'], 7)] for r in new_greedy]))
        for row in new_greedy:
            out.append('<details><summary>' + esc(row['condition'] + ' · ' + row['prompt_id']) + ' — exact common text before the new branch</summary><p><strong>Prompt</strong></p><pre>' + esc(prompt_map[row['prompt_id']]) + '</pre><p><strong>Common generated prefix</strong></p><pre>' + esc(row['common_generated_prefix']) + '</pre></details>')
    else:
        out.append('<p>No additional greedy pair first diverges after token 128 in the completed directions shown here.</p>')
    out.append('<p>The two logit gaps compare each model’s own largest and second-largest logits at the common prefix. Once a greedy choice changes, subsequent freely generated histories can differ. The full-text viewer below permits direct inspection of whether the resulting change is wording, repetition, or a more substantial change of content.</p>')
    if review:
        covered = [v for k, v in review.get('conditions', {}).items() if k in conditions]
        coverage = sum(r['greedy_pair_count'] for r in covered)
        categories = Counter()
        for r in covered:
            categories.update(r['category_counts'])
        out.append('<h3>Qualitative inspection of the longer greedy continuations</h3><p>The saved review covers <strong>' + ratio(coverage, greedy['pairs']) + '</strong> greedy pairs. These are one reviewer’s descriptive judgments, with condition labels visible; they are not a validated semantic-distance metric. The five prompts and baseline outputs are reused. Sampling outputs are outside this review, and generated factual claims have not been independently checked.</p>')
        out.append(table(['Descriptive outcome', 'Reviewed pairs'], [
            [esc(label.replace('_', ' ')), count] for label, count in sorted(categories.items())]))
        for r in covered:
            out.append('<details><summary>' + esc(r['condition']) + ' — qualitative notes</summary><p>' + esc(r['conclusion']) + '</p>')
            for case in r['cases']:
                out.append('<p><strong>' + esc(case['prompt_id']) + ':</strong> ' + esc(case['note']) + '</p>')
            out.append('</details>')
    out.append('</section>')

    out.append('''<section id="distributions"><h2>3. Does same-prefix distribution change grow?</h2>
      <p>Each original baseline trace is replayed under the perturbed model. Both models receive the <strong>same baseline prefix</strong> at every comparison, even if their freely generated continuations would already differ. TV uses the complete vocabulary: one half of the sum of absolute probability differences, with range 0 to 1.</p>
      <h3>Conditional TV in successive 128-token segments</h3>''')
    tvrows = []
    for mode, label in [('greedy', 'Greedy reference paths'), ('sample', 'Sampled baseline reference paths')]:
        for seg in result['reference_conditional_tv_by_segment'][mode]['segments']:
            tvrows.append([esc(label), f"{seg['start_index_inclusive'] + 1}–{seg['end_index_exclusive']}",
                           ratio(seg['unique_references_surviving_at_segment_start'], seg['unique_reference_traces']),
                           seg['evaluated_nonabsorbed_prefix_positions'], seg['post_eos_absorbing_zero_positions'],
                           num(seg['mean_conditional_tv_among_surviving_prefix_positions'], 6),
                           num(seg['max_conditional_tv_among_surviving_prefix_positions'], 6),
                           num(seg['mean_conditional_tv_with_post_eos_zeros'], 6)])
    out.append(table(['Reference type', 'Token positions', 'Unique traces active at segment start', 'Evaluated active prefix positions', 'Post-EOS zero positions', 'Mean TV over active positions', 'Maximum active TV', 'Mean TV including post-EOS zeros'], tvrows))
    out.append('''<p>The prediction that emits EOS is active; later conditional TV is zero. The active-position mean excludes these later zeros. The all-position mean includes them. Traces can end at different times, so the surviving-prefix population can change between segments. Prefix counts include reuse across parameter directions and are not counts of independent trajectories.</p>
      <h3>Cumulative trajectory KL and greedy-reference KL</h3>
      <p>For a sampled baseline trajectory, sum D<sub>KL</sub>(baseline next-token distribution ∥ perturbed next-token distribution) over its prefixes. Averaging this sum over baseline samples estimates forward trajectory KL. Here there are <strong>only two sampled trajectories per prompt: ten unique baseline trajectories</strong>, reused for five parameter directions. Fifty direction–trajectory evaluations do not provide fifty independent samples.</p>''')
    klrows = []
    previous = None
    for horizon in HORIZONS:
        a = kl['sample']['horizons'][str(horizon)]
        b = kl['greedy']['horizons'][str(horizon)]
        klrows.append([horizon, num(a['mean_nats'], 7), '—' if previous is None else num(a['mean_nats'] - previous, 7),
                       num(min(q['mean_nats'] for q in a['per_direction'].values()), 7) + ' – ' + num(max(q['mean_nats'] for q in a['per_direction'].values()), 7),
                       num(b['mean_nats'], 7)])
        previous = a['mean_nats']
    out.append(table(['Token horizon', 'Mean sampled-trajectory KL estimate, nats', 'Added since preceding listed horizon', 'Range of direction means', 'Mean greedy-reference KL sum, nats'], klrows))
    out.append('''<p class="callout">The sampled KL values are exploratory Monte Carlo estimates from a very small sample. No confidence interval or certified distribution-distance bound is asserted. Greedy-reference sums are diagnostics along chosen paths; they are not estimates of the sampled trajectory-distribution KL. The step predicting EOS is included, and all later terms are zero.</p>''')
    out.append('<details><summary>Sampled-trajectory KL estimates by perturbation direction</summary>' + table(['Direction'] + [str(h) + ' tokens' for h in HORIZONS], [
        [esc(c)] + [num(kl['sample']['horizons'][str(h)]['per_direction'][c]['mean_nats'], 7) for h in HORIZONS] for c in conditions]) + '</details></section>')

    out.append('''<section id="method"><h2>4. What was held fixed, and how the extension resumes</h2>''')
    out.append(table(['Item', 'Specification'], [
        ['Model', '<a href="https://huggingface.co/' + esc(protocol['model']['repository']) + '">' + esc(protocol['model']['repository']) + '</a>'],
        ['Pinned revision', '<code>' + esc(protocol['model']['revision']) + '</code>'],
        ['Stage and format', 'Pretraining only; raw prompts; no chat template'],
        ['Parameters and global norm', f"{norm['unique_parameters']:,} unique parameters; ‖θ‖₂ = {norm['global_l2']:.9f}"],
        ['Distance', '‖δ‖₂ / ‖θ‖₂ = 0.0009 = 0.09%; all unique parameters, including normalization vectors; tied embedding/head counted once'],
        ['Parameter directions', 'The same five Gaussian directions and exact original scales; each condition restores the original checkpoint before adding its perturbation'],
        ['Precision', 'FP32 model and perturbation arithmetic; FP64 norm and probability diagnostics'],
        ['Decoding', 'Greedy argmax and unrestricted full-vocabulary temperature-1 sampling, with original seeds 71001 and 71002'],
        ['Horizon', 'At most 512 new tokens; stop at EOS; preserve every original token'],
        ['Extension scope', 'Requested after viewing the 128-token results; no new prompts, directions, or random streams were selected']]))
    matrix_percent = .09 * norm['global_l2'] / norm['groups']['matrices']['l2'] * (norm['groups']['matrices']['parameters'] / norm['unique_parameters']) ** .5
    out.append('<p>Normalization vectors account for ' + f"{100 * norm['groups']['vectors']['squared_norm_fraction']:.2f}%" + ' of the squared global norm. Under these isotropic directions, 0.09% global radius corresponds to approximately ' + f'{matrix_percent:.3f}%' + ' expected matrix-only relative displacement. The constraint does not separately bound each matrix by 0.09% of that matrix’s norm.</p>')
    out.append('''<p>The runner reconstructs each KV cache from the original prompt and recorded 128-token prefix, using explicit padding positions. Rows that already emitted EOS remain terminated. It restores each sampling generator, then replays exactly 128 separate float32 Gumbel draws of shape 5 × vocabulary, including finished rows. The next draw supplies token 129. Original prefix decisions are checked against the restored model and noise stream.</p>''')
    if benchmark:
        out.append('<p>The benchmark selected a model batch size of <strong>' + esc(benchmark['selected_batch_size']) + '</strong>. A combined 15-row batch still uses separate 5-row noise draws for each sampling seed. All historical 128 decisions are checked; the short cross-batch suffix comparison covers the five seed 71001 rows for 16 new tokens. It does not certify every future decision is bitwise identical between batch sizes.</p>')
        out.append(table(['Benchmark item', 'Observed value'], [
            ['Batch 5 seconds per decoding step', num(benchmark['batch5_seconds_per_step'], 4)],
            ['Batch 15 seconds per decoding step', num(benchmark['batch15_seconds_per_step'], 4)],
            ['Estimated full-workload speedup', num(benchmark['full_experiment_estimated_speedup'], 3)],
            ['Sampled 16-token extension exactly agrees', esc(benchmark['shared_sample_seed71001_extension16_tokens_exactly_agree'])],
            ['Prefix incompatibility in benchmark', esc(benchmark.get('prefix_problem') or 'None')]]))
    out.append(table(['Integrity check', 'Result'], [
        ['Original generated prefixes, prompt tokens, and early EOS', 'Passed for ' + str(integrity['generation_records_checked']) + ' generation records'],
        ['Original conditional diagnostics and divergence outcomes', 'Passed for ' + str(integrity['reference_records_checked']) + ' reference records'],
        ['Restored perturbation norm and Gaussian scale', 'Exact match to original audit for ' + str(len(result['actual_parameter_displacements'])) + ' directions'],
        ['Successful execution prefix replays', str(len(replay_actual)) + ' recorded batch checks'],
        ['Rejected candidate/benchmark prefix checks', str(len(rejected)) + ' (reported separately; rejected candidates are not used)']]))
    out.append('<details><summary>Actual execution batch sizes and prefix-replay checks</summary>' + table(['Condition', 'Batch size(s)', 'Generated records'], [
        [esc(r['condition']), ', '.join(map(str, r['batch_sizes'])), r['generation_records']] for r in batches]))
    out.append(table(['Check file', 'Recorded decisions checked', 'Mismatches', 'Compatible'], [
        [esc(r['file']), r['checked_recorded_decisions'], len(r['mismatches']), esc(r['all_compatible'])] for r in prefix_checks]) + '</details>')
    out.append('<h3>Initial next-token behavior is inherited unchanged</h3><p>Across ' + str(initial['comparisons']) + ' prompt–direction pairs, initial greedy-token changes remain <strong>' + str(initial['top1_flips']) + '</strong>. Maximum initial TV is <strong>' + num(initial['total_variation']['max'], 6) + '</strong>, and the largest change among the original top-five probabilities is <strong>' + f"{100 * initial['max_abs_change_in_baseline_top5_probability']['max']:.4f}" + ' percentage points</strong>. No additional 0.03% long-generation experiment is performed. The embedded summary retains the original top-five probability measurements.</p></section>')

    out.append('''<section id="words"><h2>5. Word-horizon comparisons and EOS</h2>
      <p>Word units are separated by whitespace. A short EOS-terminated output is complete and included; a token-capped output without enough complete units is unavailable. Language switching can make whitespace units differ substantially from linguistic words. Availability at 20 or 50 words can increase compared with the earlier run even when the first 128 tokens are unchanged.</p>''')
    wordrows = []
    for key, label in modes:
        s = summaries[key]
        for horizon in WORDS:
            w = s['word_horizons'][str(horizon)]
            d = w['normalized_word_edit_distance']
            wordrows.append([esc(label), horizon, ratio(w['available_pairs'], s['pairs']), w['unavailable_pairs'],
                             ratio(w['different_word_prefix_pairs'], w['available_pairs']),
                             num(d['mean'] if d else None, 4), w['early_eos_pairs']])
    out.append(table(['Comparison', 'Word horizon', 'Available / all pairs', 'Unavailable', 'Different / available', 'Mean normalized word edit distance', 'Early-EOS pairs'], wordrows))
    out.append('<p>Normalized word edit distance is the minimum number of word insertions, deletions, and substitutions divided by the longer word sequence. It is a text-distance measure, not a semantic-quality score.</p></section>')

    out.append('''<section id="viewer"><h2>6. Full paired continuations</h2>
      <p>The full view preserves exact decoded text, including leading spaces and line breaks. Each model stops at EOS or the 512-token limit. The late-divergence filter selects only pairs with identical first 128 tokens. Word views are derived excerpts; their availability is stated separately.</p>
      <div class="filters"><label>Comparison<select id="comparisonFilter"><option value="parameter_perturbation">Weight perturbations</option><option value="independent_baseline_sampling">Independent baseline controls</option><option value="all">All comparisons</option></select></label>
      <label>Prompt<select id="promptFilter"><option value="all">All prompts</option>''' + ''.join('<option value="' + esc(p['id']) + '">' + esc(p['id']) + '</option>' for p in prompts) + '''</select></label>
      <label>Direction<select id="directionFilter"><option value="all">All directions</option>''' + ''.join('<option value="' + esc(c) + '">' + esc(c) + '</option>' for c in conditions) + '''<option value="baseline">Baseline controls</option></select></label>
      <label>Decoding<select id="modeFilter"><option value="all">Both modes</option><option value="greedy">Greedy</option><option value="sample">Temperature 1</option></select></label>
      <label>First difference<select id="branchFilter"><option value="all">All pairs</option><option value="late">First differs after 128 tokens</option><option value="early">First differs by 128 tokens</option><option value="same">Identical through 512</option></select></label>
      <label>Output view<select id="horizonFilter"><option value="full">Full decoded continuation</option><option value="20">First 20 words</option><option value="50">First 50 words</option><option value="100">First 100 words</option><option value="200">First 200 words</option></select></label></div>
      <div class="viewer-actions"><button id="expandVisible" type="button">Expand visible pairs</button><button id="collapseAll" type="button">Collapse pairs</button><span id="pairCount" aria-live="polite"></span></div><div id="pairList">''')
    for i, p in enumerate(all_pairs):
        label = 'Greedy' if p['mode'] == 'greedy' else f"Temperature 1 · seed {p['baseline_sampling_seed']}"
        branch = 'same' if p['first_divergent_token_index'] is None else 'late' if p['first_divergent_token_index'] >= 128 else 'early'
        state = 'identical through 512' if branch == 'same' else f"first difference: token {p['first_divergent_token_index'] + 1}"
        left = 'Baseline weights' + (f" · seed {p['baseline_sampling_seed']}" if p['mode'] == 'sample' else '')
        right = 'Perturbed weights' if p['comparison'] == 'parameter_perturbation' else f"Same baseline weights · seed {p['comparison_sampling_seed']}"
        out.append(f'''<details class="pair" data-index="{i}" data-comparison="{esc(p['comparison'])}" data-prompt="{esc(p['prompt_id'])}" data-condition="{esc(p['condition'])}" data-mode="{esc(p['mode'])}" data-branch="{branch}">
          <summary><span>{esc(p['prompt_id'])} · {esc(p['condition'])} · {esc(label)}</span><span class="pair-state">{esc(state)}</span></summary>
          <p><strong>Prompt:</strong> <code>{esc(p['prompt'])}</code></p><p class="pair-note"></p>
          <div class="paired-columns"><div><h4>{esc(left)}</h4><pre class="baseline-output">{esc(p['baseline_text'])}</pre><p class="termination">{p['baseline_tokens']} generated tokens · {'EOS termination' if p['baseline_eos'] else '512-token cap'}</p></div>
          <div><h4>{esc(right)}</h4><pre class="comparison-output">{esc(p['comparison_text'])}</pre><p class="termination">{p['comparison_tokens']} generated tokens · {'EOS termination' if p['comparison_eos'] else '512-token cap'}</p></div></div></details>''')
    out.append('</div></section>')

    out.append('''<section><h2>7. What this extension can establish</h2>
      <p>This run directly measures how additional opportunities to branch affect selected continuations under fixed small parameter perturbations. A late near-tie can change a greedy path; shared sampling can also branch when probabilities shift. Long strings may become different even when local conditional distributions remain close.</p>
      <p>It remains one small pretrained model, five fixed prompts, and five random parameter directions. The original prompts and baseline traces are reused. It does not measure learned RL updates, establish a new capability, or prove that dynamical chaos causes small RL weight displacement. The generated texts can be repetitive, multilingual, inconsistent, or incorrect; their claims have not been independently fact-checked.</p></section>
      <section id="downloads"><h2>8. Download the embedded measurements</h2>
      <p>This report is self-contained and makes no network requests. The buttons save the data embedded in this file.</p>
      <div class="download-buttons"><button type="button" data-download="results">Measured 512-token summary JSON</button><button type="button" data-download="pairs">All paired 512-token continuations JSON</button><button type="button" data-download="protocol">Extension protocol JSON</button><button type="button" data-download="benchmark">Batch benchmark JSON</button><button type="button" data-download="execution_checks">Prefix and batch checks JSON</button><button type="button" data-download="qualitative_review">Qualitative review JSON</button></div></section>
      <footer>All numerical tables are generated from measured files. No output text is shortened in the full paired view. The earlier 128-token report remains a separate unchanged artifact.</footer>''')
    embedded = {'results': result, 'pairs': pairs, 'protocol': protocol, 'benchmark': benchmark,
                'execution': execution, 'model_manifest': manifest, 'model_norm_audit': norm,
                'qualitative_review': review,
                'execution_checks': {'prefix_replays': prefix_checks, 'actual_batches': batches}}
    payload = json.dumps(embedded, ensure_ascii=False, separators=(',', ':'), allow_nan=False).replace('<', '\\u003c').replace('&', '\\u0026')
    css = '''
      :root{color-scheme:light;--ink:#203449;--muted:#52677b;--line:#d5dfe8;--blue:#245f91;--pale:#f1f5f9}*{box-sizing:border-box}
      body{font:16px/1.6 system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;color:var(--ink);background:#fff;margin:0 auto;max-width:1220px;padding:38px 28px 60px}h1{font-size:clamp(28px,4vw,42px);line-height:1.16;letter-spacing:-.7px}h2{font-size:25px;line-height:1.25;margin-top:45px}h3{font-size:19px;margin-top:27px}h4{font-size:15px;margin:12px 0}.eyebrow{text-transform:uppercase;letter-spacing:1.4px;font-size:12px;color:var(--muted)}.lead{font-size:19px}.status{font-size:13px;font-weight:650;color:#265e47}.status.preview{color:#a44920}.metric-grid{display:grid;grid-template-columns:repeat(4,1fr);gap:14px}.metric{border:1px solid var(--line);border-radius:8px;padding:16px;background:var(--pale)}.metric strong{display:block;font-size:27px;line-height:1.2;color:var(--blue)}.metric span{display:block;font-size:13px;margin-top:8px;color:var(--muted)}nav{display:flex;flex-wrap:wrap;gap:8px 18px;font-size:14px;border-block:1px solid var(--line);padding:14px 0;margin-top:25px}a{color:var(--blue)}.callout{border-left:4px solid var(--blue);background:var(--pale);padding:16px 18px}.table-scroll{overflow:auto;margin:20px 0}table{border-collapse:collapse;width:100%;font-size:13px;line-height:1.45}th,td{text-align:left;vertical-align:top;border:1px solid var(--line);padding:9px 11px}th{background:#e8eff6}tr:nth-child(even){background:#f8fafc}td{font-variant-numeric:tabular-nums}code{font:13px/1.5 ui-monospace,SFMono-Regular,Consolas,monospace;overflow-wrap:anywhere}.token{white-space:pre-wrap}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f4f7fa;border:1px solid #e1e7ed;border-radius:4px;padding:15px;font:14px/1.7 ui-monospace,SFMono-Regular,Consolas,monospace;margin:10px 0}details{margin:12px 0;border:1px solid var(--line);border-radius:6px;padding:0 15px}details[open]{padding-bottom:14px}summary{cursor:pointer;font-weight:600;padding:13px 0}summary::marker{color:var(--blue)}details>p{margin:12px 0}.filters{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;background:var(--pale);border:1px solid var(--line);border-radius:7px;padding:17px}.filters label{font-size:12px;color:var(--muted);font-weight:600}select{display:block;width:100%;font:14px system-ui;margin-top:5px;border:1px solid #b8c8d6;background:#fff;color:var(--ink);border-radius:4px;padding:8px}button{font:13px system-ui;border:1px solid #aebfce;background:#fff;color:var(--blue);padding:9px 13px;border-radius:4px;cursor:pointer}button:hover{background:#eaf1f7}button:focus-visible,select:focus-visible,summary:focus-visible{outline:3px solid #83b3d9;outline-offset:3px}.viewer-actions,.download-buttons{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:15px 0}#pairCount{font-size:13px;color:var(--muted);margin-left:auto}.pair summary{display:flex;gap:12px;flex-wrap:wrap;justify-content:space-between;font-size:14px}.pair-state{font-size:12px;color:var(--muted);font-weight:400}.paired-columns{display:grid;grid-template-columns:1fr 1fr;gap:18px}.pair pre{min-height:110px}.pair-note{font-size:13px;color:var(--muted)}.termination{font-size:12px;color:var(--muted)}.pair[hidden]{display:none}figure{margin:28px 0}.summary-chart{display:block;width:100%;height:auto;border:1px solid var(--line);border-radius:5px}figcaption{font-size:13px;color:var(--muted);margin-top:8px}footer{margin-top:42px;padding-top:20px;border-top:1px solid var(--line);font-size:13px;color:var(--muted)}
      @media(max-width:750px){body{padding:24px 16px}.metric-grid,.filters{grid-template-columns:repeat(2,1fr)}.paired-columns{grid-template-columns:1fr}#pairCount{width:100%;margin-left:0}table{font-size:12px}th,td{padding:8px}h2{font-size:23px}}
      @media print{body{max-width:none;padding:0;font-size:11pt}nav,.filters,.viewer-actions,.download-buttons{display:none}.metric-grid{grid-template-columns:repeat(4,1fr)}details[hidden]{display:none}pre{font-size:9pt}h2,h3{break-after:avoid}.pair{break-inside:avoid}a{color:inherit}}
    '''
    script = '''
      const DATA=JSON.parse(document.getElementById('reportData').textContent);
      const PAIRS=DATA.pairs.perturbation_pairs.concat(DATA.pairs.independent_baseline_pairs);
      const cards=Array.from(document.querySelectorAll('details.pair'));
      const filters=['comparisonFilter','promptFilter','directionFilter','modeFilter','branchFilter'];
      function update(){
        const f=Object.fromEntries(filters.map(id=>[id,document.getElementById(id).value]));
        const horizon=document.getElementById('horizonFilter').value;let shown=0;
        for(const card of cards){
          const d=card.dataset;
          const visible=(f.comparisonFilter==='all'||d.comparison===f.comparisonFilter)&&
            (f.promptFilter==='all'||d.prompt===f.promptFilter)&&
            (f.directionFilter==='all'||d.condition===f.directionFilter)&&
            (f.modeFilter==='all'||d.mode===f.modeFilter)&&
            (f.branchFilter==='all'||d.branch===f.branchFilter);
          card.hidden=!visible;if(visible)shown++;
          const p=PAIRS[Number(d.index)];let a=p.baseline_text,b=p.comparison_text,note;
          if(horizon==='full'){
            note='Exact full decoded text. Shared generated-token prefix: '+p.common_token_prefix_length+'. '+
              (p.first_divergent_token_index===null?'Identical through token 512, with EOS absorbing.':
               p.first_divergence_after_128_tokens?'This pair first branches after the original 128-token limit.':'This pair already differs within the original 128-token interval.');
          }else{
            const w=p.word_horizons[horizon];a=w.baseline.text;b=w.comparison.text;
            note=(w.available?'Comparable '+horizon+'-word view. ':'Incomplete '+horizon+'-word view: a capped output lacks enough complete whitespace units. ')+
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
      const names={results:'measured_results512.json',pairs:'all_paired_continuations512.json',protocol:'experiment_protocol512.json',benchmark:'batch_benchmark.json',execution_checks:'report_execution_checks512.json',qualitative_review:'semantic_review512.json'};
      for(const button of document.querySelectorAll('[data-download]'))button.addEventListener('click',()=>{
        const key=button.dataset.download;const blob=new Blob([JSON.stringify(DATA[key],null,2)+'\\n'],{type:'application/json;charset=utf-8'});
        const url=URL.createObjectURL(blob);const a=document.createElement('a');a.href=url;a.download=names[key];a.click();setTimeout(()=>URL.revokeObjectURL(url),2000);
      });
      update();
    '''
    document = '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="color-scheme" content="light"><title>Qwen parameter sensitivity: 512-token extension</title><style>' + css + '</style></head><body>' + '\n'.join(out) + '<script type="application/json" id="reportData">' + payload + '</script><script>' + script + '</script></body></html>'
    OUTPUT.write_text(document, encoding='utf-8')
    print(json.dumps({'report': str(OUTPUT), 'preview': args.preview,
                      'complete_conditions': len(conditions),
                      'perturbation_pairs': len(pairs['perturbation_pairs']),
                      'independent_baseline_pairs': len(pairs['independent_baseline_pairs']),
                      'bytes': OUTPUT.stat().st_size}, indent=2))


if __name__ == '__main__':
    main()
