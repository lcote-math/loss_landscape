#!/usr/bin/env python3
"""Analyze the preserved-prefix 512-token extension, without loading a model.

Run normally after all five directions finish, or use --partial to summarize
only directions listed in run512/condition_summary.json. Original 128-token
artifacts are read for initial measurements and integrity checks, never edited.
"""
import argparse
import collections
import copy
import datetime
import hashlib
import json
import math
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TOKEN_HORIZONS = [1, 20, 50, 128, 256, 384, 512]
WORD_HORIZONS = [20, 50, 100, 200]
SEGMENTS = [(0, 128), (128, 256), (256, 384), (384, 512)]
MAX_TOKENS = 512
EOS_ID = 151643


def load(path):
    return json.loads(Path(path).read_text())


def dump(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False,
                                    allow_nan=False) + '\n')
    temporary.replace(path)


def describe(values):
    values = list(values)
    if not values:
        return None
    return {'n': len(values), 'mean': math.fsum(values) / len(values),
            'median': statistics.median(values), 'min': min(values),
            'max': max(values)}


def record_key(record):
    return record['mode'], record['sampling_seed'], record['prompt_id']


def reference_id(record):
    seed = record['sampling_seed']
    return f"{record['mode']}:{seed}:{record['prompt_id']}"


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def edit_distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        new = [i]
        for j, y in enumerate(b, 1):
            new.append(min(new[-1] + 1, row[j] + 1,
                           row[j - 1] + (x != y)))
        row = new
    return row[-1]


def token_view(record, horizon):
    """EOS itself is observed; repeated EOS symbols implement absorption."""
    ids = list(record['generated_token_ids'][:horizon])
    complete = len(ids) == horizon or bool(record['eos'])
    absorbed = max(0, horizon - len(ids)) if record['eos'] else 0
    if absorbed:
        ids.extend([EOS_ID] * absorbed)
    return {'available': complete, 'ids': ids,
            'absorbing_positions': absorbed,
            'terminated_by_horizon': bool(record['eos'] and
                                         len(record['generated_token_ids']) <= horizon)}


def word_view(record, horizon):
    text = record['text']
    matches = list(re.finditer(r'\S+', text))
    # A final whitespace unit cut by the token limit may be an incomplete word.
    complete = (record['eos'] or len(matches) > horizon or
                (len(matches) >= horizon and bool(text[-1:].isspace())))
    selected = matches[:horizon]
    return {'available': bool(complete),
            'early_eos': bool(record['eos'] and len(matches) < horizon),
            'words': [m.group() for m in selected],
            'text': text[:selected[-1].end()].strip() if selected else '',
            'word_count': len(selected), 'total_whitespace_units': len(matches),
            'reason': ('terminated_sequence_is_complete' if record['eos']
                       else 'enough_complete_whitespace_units' if complete
                       else 'token_cap_before_enough_complete_whitespace_units')}


def validate_record(record):
    ids = record['generated_token_ids']
    if len(ids) != record['new_tokens']:
        raise ValueError(f"Token count mismatch: {record_key(record)}")
    if record['eos']:
        if not ids or ids[-1] != EOS_ID or EOS_ID in ids[:-1]:
            raise ValueError(f"Unexpected EOS representation: {record_key(record)}")
    elif EOS_ID in ids:
        raise ValueError(f"Unmarked EOS: {record_key(record)}")
    if not record['eos'] and len(ids) < MAX_TOKENS:
        raise ValueError(f"Incomplete 512-token record: {record_key(record)}")
    if len(ids) > MAX_TOKENS:
        raise ValueError(f"Too many tokens: {record_key(record)}")


def pair_record(base, new, kind):
    a = token_view(base, MAX_TOKENS)
    b = token_view(new, MAX_TOKENS)
    diff = first_diff(a['ids'], b['ids'])
    if diff is not None and diff >= min(len(a['ids']), len(b['ids'])):
        diff = None  # Unknown after a cap is not an observed divergence.
    out = {'comparison': kind, 'condition': new['condition'],
           'prompt_id': base['prompt_id'], 'prompt': base['prompt'],
           'mode': base['mode'],
           'baseline_sampling_seed': base['sampling_seed'],
           'comparison_sampling_seed': new['sampling_seed'],
           'baseline_tokens': base['new_tokens'],
           'comparison_tokens': new['new_tokens'],
           'baseline_eos': base['eos'], 'comparison_eos': new['eos'],
           'baseline_generated_token_ids': base['generated_token_ids'],
           'comparison_generated_token_ids': new['generated_token_ids'],
           'first_divergent_token_index': diff,
           'first_divergent_token_number': diff + 1 if diff is not None else None,
           'first_divergence_after_128_tokens': diff is not None and diff >= 128,
           'common_token_prefix_length': diff if diff is not None else
                                         min(len(base['generated_token_ids']),
                                             len(new['generated_token_ids'])),
           'common_prefix_length_with_absorbing_eos': diff if diff is not None else
                                                    min(len(a['ids']), len(b['ids'])),
           'first_divergent_whitespace_word_index': first_diff(base['text'].split(),
                                                              new['text'].split()),
           'full_token_sequence_equal': base['generated_token_ids'] == new['generated_token_ids'],
           'identical_through_512_with_absorbing_eos': a['ids'] == b['ids'],
           'baseline_text': base['text'], 'comparison_text': new['text'],
           'token_horizons': {}, 'word_horizons': {}}
    for horizon in TOKEN_HORIZONS:
        av = token_view(base, horizon)
        bv = token_view(new, horizon)
        available = av['available'] and bv['available']
        out['token_horizons'][str(horizon)] = {
            'available': available,
            'token_sequence_equal': av['ids'] == bv['ids'] if available else None,
            'baseline_terminated_by_horizon': av['terminated_by_horizon'],
            'comparison_terminated_by_horizon': bv['terminated_by_horizon'],
            'baseline_absorbing_positions': av['absorbing_positions'],
            'comparison_absorbing_positions': bv['absorbing_positions']}
    for horizon in WORD_HORIZONS:
        av = word_view(base, horizon)
        bv = word_view(new, horizon)
        available = av['available'] and bv['available']
        dist = edit_distance(av['words'], bv['words']) if available else None
        out['word_horizons'][str(horizon)] = {
            'available': available, 'baseline': av, 'comparison': bv,
            'word_sequence_equal': av['words'] == bv['words'] if available else None,
            'word_edit_distance': dist,
            'normalized_word_edit_distance': dist / max(len(av['words']), len(bv['words']), 1)
            if available else None}
    return out


def summarize_pairs(pairs):
    out = {'pairs': len(pairs),
           'full_token_sequence_equal': sum(p['full_token_sequence_equal'] for p in pairs),
           'pairs_with_any_token_divergence': sum(p['first_divergent_token_index'] is not None
                                                for p in pairs),
           'common_token_prefix_length': describe(p['common_token_prefix_length'] for p in pairs),
           'first_divergence_token_number_among_divergent': describe(
               p['first_divergent_token_number'] for p in pairs
               if p['first_divergent_token_number'] is not None),
           'token_horizons': {}, 'word_horizons': {}, 'token_survival': [],
           'first_divergence_histogram': {}}
    for horizon in TOKEN_HORIZONS:
        rows = [p['token_horizons'][str(horizon)] for p in pairs]
        valid = [r for r in rows if r['available']]
        out['token_horizons'][str(horizon)] = {
            'available_pairs': len(valid), 'unavailable_pairs': len(rows) - len(valid),
            'identical_pairs': sum(r['token_sequence_equal'] for r in valid),
            'changed_pairs': sum(not r['token_sequence_equal'] for r in valid),
            'changed_fraction': (sum(not r['token_sequence_equal'] for r in valid) / len(valid)
                                 if valid else None),
            'either_sequence_terminated_by_horizon': sum(
                r['baseline_terminated_by_horizon'] or r['comparison_terminated_by_horizon']
                for r in valid),
            'both_sequences_terminated_by_horizon': sum(
                r['baseline_terminated_by_horizon'] and r['comparison_terminated_by_horizon']
                for r in valid)}
    same128 = [p for p in pairs if p['token_horizons']['128']['token_sequence_equal']]
    continuing128 = [p for p in same128 if not p['token_horizons']['128']['baseline_terminated_by_horizon']
                     and not p['token_horizons']['128']['comparison_terminated_by_horizon']]
    later = [p for p in pairs if p['first_divergence_after_128_tokens']]
    out['after_128_tokens'] = {
        'identical_through_128_pairs': len(same128),
        'identical_and_both_nonterminated_at_128_pairs': len(continuing128),
        'newly_divergent_at_tokens_129_to_512': len(later),
        'still_identical_through_512': sum(p['first_divergent_token_index'] is None for p in same128),
        'new_divergence_fraction_of_previously_identical': len(later) / len(same128)
        if same128 else None,
        'new_divergence_fraction_of_previously_identical_and_nonterminated': len(later) / len(continuing128)
        if continuing128 else None,
        'pairs': [{'condition': p['condition'], 'prompt_id': p['prompt_id'],
                   'sampling_seed': p['baseline_sampling_seed'],
                   'first_divergent_token_index': p['first_divergent_token_index'],
                   'first_divergent_token_number': p['first_divergent_token_number']} for p in later]}
    for lo, hi in SEGMENTS:
        out['first_divergence_histogram'][f'{lo + 1}-{hi}'] = sum(
            p['first_divergent_token_index'] is not None and
            lo <= p['first_divergent_token_index'] < hi for p in pairs)
    out['first_divergence_histogram']['none_through_512'] = sum(
        p['first_divergent_token_index'] is None for p in pairs)
    for horizon in WORD_HORIZONS:
        rows = [p['word_horizons'][str(horizon)] for p in pairs]
        valid = [r for r in rows if r['available']]
        out['word_horizons'][str(horizon)] = {
            'available_pairs': len(valid), 'unavailable_pairs': len(rows) - len(valid),
            'equal_word_prefix_pairs': sum(r['word_sequence_equal'] for r in valid),
            'different_word_prefix_pairs': sum(not r['word_sequence_equal'] for r in valid),
            'normalized_word_edit_distance': describe(r['normalized_word_edit_distance'] for r in valid),
            'early_eos_pairs': sum(r['baseline']['early_eos'] or r['comparison']['early_eos']
                                   for r in valid),
            'availability_convention': 'EOS-terminated short texts are complete and included; '
                                      'token-capped texts with insufficient complete whitespace '
                                      'units are unavailable. This is not a linguistic word segmentation.'}
    for horizon in range(MAX_TOKENS + 1):
        alive = sum(p['first_divergent_token_index'] is None or
                    p['first_divergent_token_index'] >= horizon for p in pairs)
        out['token_survival'].append({'horizon_tokens': horizon,
                                     'identical_so_far': alive,
                                     'fraction': alive / len(pairs) if pairs else None})
    return out


def path_sum(record, horizon):
    positions = record['positions']
    if len(positions) < horizon and not record['reference_eos']:
        raise ValueError(f"Insufficient reference positions: {reference_id(record)}")
    return math.fsum(p['forward_kl'] for p in positions[:horizon])


def kl_estimates(reference, conditions):
    summary = {}
    for mode in ['greedy', 'sample']:
        rows = [r for r in reference if r['mode'] == mode]
        ids = sorted({reference_id(r) for r in rows})
        horizons = {}
        for horizon in TOKEN_HORIZONS:
            evaluated = [{'condition': r['condition'], 'prompt_id': r['prompt_id'],
                          'reference_id': reference_id(r), 'sum_nats': path_sum(r, horizon)}
                         for r in rows]
            by_direction = {}
            for cond in conditions:
                values = [r['sum_nats'] for r in evaluated if r['condition'] == cond]
                by_direction[cond] = {'mean_nats': math.fsum(values) / len(values)
                                      if values else None,
                                      'unique_reference_traces': len(values)}
            by_ref = [{'reference_id': key,
                       'direction_averaged_nats': statistics.mean(
                           r['sum_nats'] for r in evaluated if r['reference_id'] == key),
                       'directions': len(conditions)} for key in ids]
            by_prompt = {}
            for pid in sorted({r['prompt_id'] for r in evaluated}):
                selected = [r for r in evaluated if r['prompt_id'] == pid]
                by_prompt[pid] = {'mean_nats': statistics.mean(r['sum_nats'] for r in selected),
                                  'unique_reference_traces': len({r['reference_id'] for r in selected}),
                                  'direction_reference_evaluations': len(selected)}
            horizons[str(horizon)] = {
                'mean_nats': statistics.mean(r['sum_nats'] for r in evaluated) if evaluated else None,
                'unique_baseline_reference_traces': len(ids),
                'direction_reference_evaluations': len(evaluated),
                'direction_count': len(conditions),
                'evaluation_distribution_descriptive_only': describe(r['sum_nats'] for r in evaluated),
                'per_direction': by_direction, 'per_prompt': by_prompt,
                'per_unique_reference_averaged_over_directions': by_ref}
        summary[mode] = {
            'interpretation': ('Monte Carlo estimate of forward trajectory-distribution KL from '
                               'baseline to each perturbed model. Two baseline samples for each '
                               'of five prompts give ten unique reference trajectories, reused '
                               'for every direction. With five directions there are fifty '
                               'direction-reference evaluations, not fifty independent samples. '
                               'No confidence interval or certified distribution-distance bound is asserted.'
                               if mode == 'sample' else
                               'Sums of conditional KL along fixed baseline greedy traces. '
                               'These are reference-path diagnostics, not trajectory-distribution KL.'),
            'eos_convention': 'The step predicting EOS is included; all subsequent conditional KL is zero.',
            'horizons': horizons}
    return summary


def segment_tv(reference):
    result = {}
    for mode in ['greedy', 'sample']:
        rows = [r for r in reference if r['mode'] == mode]
        segments = []
        for start, end in SEGMENTS:
            values = [p['total_variation'] for r in rows for p in r['positions'][start:end]]
            total_slots = len(rows) * (end - start)
            unique = {reference_id(r): r for r in rows}
            active_at_start = sum(len(r['positions']) > start for r in rows)
            unique_start = sum(len(r['positions']) > start for r in unique.values())
            unique_end = sum(not r['reference_eos'] or len(r['positions']) > end
                             for r in unique.values())
            segments.append({
                'start_index_inclusive': start, 'end_index_exclusive': end,
                'generated_token_numbers': [start + 1, end],
                'direction_reference_evaluations': len(rows),
                'unique_reference_traces': len(unique),
                'unique_references_surviving_at_segment_start': unique_start,
                'unique_references_nonterminated_after_segment_end': unique_end,
                'direction_reference_evaluations_surviving_at_segment_start': active_at_start,
                'evaluated_nonabsorbed_prefix_positions': len(values),
                'post_eos_absorbing_zero_positions': total_slots - len(values),
                'mean_conditional_tv_among_surviving_prefix_positions':
                    math.fsum(values) / len(values) if values else None,
                'mean_conditional_tv_with_post_eos_zeros':
                    math.fsum(values) / total_slots if total_slots else None,
                'max_conditional_tv_among_surviving_prefix_positions': max(values) if values else None,
                'mean_of_per_trace_active_position_means': describe(
                    statistics.mean(p['total_variation'] for p in r['positions'][start:end])
                    for r in rows if r['positions'][start:end])})
        result[mode] = {
            'convention': 'Teacher-forced baseline prefixes only. The prediction that generates '
                          'EOS is an active position; later positions are absorbing zeros. '
                          'The surviving-prefix mean divides by actual pre-EOS prediction '
                          'positions; the zero-padded mean divides by all trace-by-segment '
                          'positions. Survivor composition can change across segments. '
                          'Repeated reference use across directions does not add independent trajectories.',
            'segments': segments}
    return result


def prefix_integrity(original_run, baseline, generated, reference, conditions):
    generation_checks = []
    for cond, records in [('baseline', baseline)] + [(c, generated[c]) for c in conditions]:
        old = {record_key(r): r for r in load(original_run / cond / 'generations.json')}
        for new in records:
            prior = old[record_key(new)]
            prefix_equal = (prior['generated_token_ids'] ==
                            new['generated_token_ids'][:len(prior['generated_token_ids'])])
            early_eos_preserved = (not prior['eos'] or
                                   (new['eos'] and prior['generated_token_ids'] ==
                                    new['generated_token_ids']))
            generation_checks.append({'condition': cond, 'reference_id': reference_id(new),
                                      'old_recorded_tokens': len(prior['generated_token_ids']),
                                      'old_token_prefix_exact': prefix_equal,
                                      'old_early_eos_preserved': early_eos_preserved,
                                      'prompt_tokens_exact': prior['prompt_token_ids'] == new['prompt_token_ids']})
    diagnostic_checks = []
    for cond in conditions:
        old = {record_key(r): r for r in load(original_run / cond / 'reference_diagnostics.json')}
        for new in [r for r in reference if r['condition'] == cond]:
            prior = old[record_key(new)]
            n = len(prior['positions'])
            old_diff = prior['actual_first_divergent_token_index']
            new_diff = new['actual_first_divergent_token_index']
            preserved = (new_diff == old_diff if old_diff is not None else
                         new_diff is None or new_diff >= 128)
            diagnostic_checks.append({'condition': cond, 'reference_id': reference_id(new),
                                      'old_positions': n,
                                      'old_position_diagnostics_exact': prior['positions'] == new['positions'][:n],
                                      'old_actual_divergence_outcome_preserved': preserved})
    all_generation = all(r['old_token_prefix_exact'] and r['old_early_eos_preserved'] and
                         r['prompt_tokens_exact'] for r in generation_checks)
    all_diagnostics = all(r['old_position_diagnostics_exact'] and
                          r['old_actual_divergence_outcome_preserved'] for r in diagnostic_checks)
    return {'original_run': str(original_run), 'generation_records_checked': len(generation_checks),
            'reference_records_checked': len(diagnostic_checks),
            'all_old_generation_prefixes_and_early_eos_preserved': all_generation,
            'all_old_position_diagnostics_and_divergence_outcomes_preserved': all_diagnostics,
            'all_checks_passed': all_generation and all_diagnostics,
            'generation_checks': generation_checks, 'diagnostic_checks': diagnostic_checks}


def initial_measurements(original_run, spec, conditions):
    initials = []
    base = {r['prompt_id']: r for r in load(original_run / 'baseline/initial.json')}
    for cond in conditions:
        for label in ['low', 'high']:
            initials.extend({'condition': cond, 'radius_label': label, **r}
                            for r in load(original_run / cond / f'initial_{label}.json'))
    summary = {}
    for label in ['low', 'high']:
        rows = [r for r in initials if r['radius_label'] == label]
        summary[label] = {'comparisons': len(rows),
                          'total_variation': describe(r['total_variation'] for r in rows),
                          'forward_kl': describe(r['forward_kl'] for r in rows),
                          'max_abs_change_in_baseline_top5_probability': describe(
                              r['max_absolute_change_baseline_top5_probability'] for r in rows),
                          'top1_flips': sum(r['top1_changed'] for r in rows),
                          'top5_overlap_count': describe(r['top5_overlap_count'] for r in rows)}
    top5 = []
    for prompt in spec['prompts_fixed_before_evaluation']:
        pid = prompt['id']
        rows = [r for r in initials if r['radius_label'] == 'high' and r['prompt_id'] == pid]
        for token in base[pid]['top5']:
            probs = [next(t for t in r['baseline_top5_scored_here'] if t['id'] == token['id'])['probability']
                     for r in rows]
            top5.append({'prompt_id': pid, 'prompt': prompt['text'], 'token_id': token['id'],
                         'token': token['token'], 'baseline_probability': token['probability'],
                         'perturbed_min_probability': min(probs) if probs else None,
                         'perturbed_max_probability': max(probs) if probs else None,
                         'perturbed_probabilities': probs})
    return initials, summary, top5


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--partial', action='store_true')
    parser.add_argument('--run-dir', type=Path, default=ROOT / 'run512')
    parser.add_argument('--original-run-dir', type=Path, default=ROOT / 'run')
    args = parser.parse_args()
    run = args.run_dir.resolve()
    original = args.original_run_dir.resolve()
    baseline = load(run / 'baseline/generations.json')
    if len(baseline) != 15:
        raise RuntimeError('Baseline is not complete (expected 15 records).')
    for record in baseline:
        validate_record(record)
    bm = {record_key(r): r for r in baseline}
    if len(bm) != 15:
        raise RuntimeError('Duplicate baseline keys.')
    original_spec = load(ROOT / 'experiment_protocol.json')
    execution_path = run / 'execution_protocol.json'
    spec = copy.deepcopy(load(execution_path)['protocol'] if execution_path.exists()
                         else original_spec)
    spec['decoding']['max_new_tokens'] = MAX_TOKENS
    spec['decoding']['reported_word_horizons'] = WORD_HORIZONS
    spec['fixed_prefix_measurements']['token_horizons'] = TOKEN_HORIZONS
    spec['extension'] = {'original_max_new_tokens': 128,
                         'method': 'Preserve every original recorded token and continue unfinished sequences; '
                                   'never restart a sequence that already emitted EOS.',
                         'analysis_token_horizons': TOKEN_HORIZONS,
                         'analysis_optional_whitespace_word_horizons': WORD_HORIZONS,
                         'initial_measurements_source': str(original)}
    marker = load(run / 'condition_summary.json') if (run / 'condition_summary.json').exists() else []
    marked = {r['condition'] for r in marker}
    conditions, generated, reference, norms, pairs = [], {}, [], [], []
    for i in range(1, 6):
        cond = f'direction_{i:02d}'
        if cond not in marked:
            continue
        directory = run / cond
        gg = load(directory / 'generations.json')
        dd = load(directory / 'reference_diagnostics.json')
        if len(gg) != 15 or len(dd) != 15:
            raise RuntimeError(f'Completion marker exists but records are incomplete: {cond}')
        if len({record_key(r) for r in gg}) != 15 or len({record_key(r) for r in dd}) != 15:
            raise RuntimeError(f'Duplicate generation/reference keys: {cond}')
        for record in gg:
            validate_record(record)
            if record['condition'] != cond:
                raise RuntimeError('Condition label mismatch.')
            pairs.append(pair_record(bm[record_key(record)], record, 'parameter_perturbation'))
        for record in dd:
            base = bm[record_key(record)]
            positions = record['positions']
            if len(positions) != len(base['generated_token_ids']):
                raise RuntimeError(f'Reference length mismatch: {cond}, {record_key(record)}')
            if [p['index'] for p in positions] != list(range(len(positions))):
                raise RuntimeError('Noncontiguous reference positions.')
            if [p['recorded_token_id'] for p in positions] != base['generated_token_ids']:
                raise RuntimeError('Reference token mismatch.')
            if record['reference_eos'] != base['eos']:
                raise RuntimeError('Reference EOS mismatch.')
            for horizon in TOKEN_HORIZONS:
                reported = record['reference_path_kl_sums'].get(str(horizon))
                if reported is not None and not math.isclose(reported, path_sum(record, horizon),
                                                             abs_tol=1e-10, rel_tol=1e-9):
                    raise RuntimeError('Reported KL sum differs from position-level values.')
        conditions.append(cond)
        generated[cond] = gg
        reference.extend(dd)
        audit = load(directory / 'norm_audit.json')
        norms.extend(audit if isinstance(audit, list) else [audit])
    if not args.partial and len(conditions) != 5:
        raise RuntimeError(f'Only {len(conditions)} directions complete. Use --partial.')
    independent = []
    seed1, seed2 = spec['decoding']['sampling_seeds']
    for prompt in spec['prompts_fixed_before_evaluation']:
        independent.append(pair_record(bm[('sample', seed1, prompt['id'])],
                                       bm[('sample', seed2, prompt['id'])],
                                       'independent_baseline_sampling'))
    summaries = {
        'greedy': summarize_pairs([p for p in pairs if p['mode'] == 'greedy']),
        'temperature_one_shared_noise': summarize_pairs([p for p in pairs if p['mode'] == 'sample']),
        'temperature_one_independent_baseline': summarize_pairs(independent)}
    initials, initial_summary, top5 = initial_measurements(original, spec, conditions)
    by_prompt = []
    for prompt in spec['prompts_fixed_before_evaluation']:
        pid = prompt['id']
        rows = [r for r in initials if r['radius_label'] == 'high' and r['prompt_id'] == pid]
        by_prompt.append({'prompt_id': pid, 'prompt': prompt['text'],
                          'initial_tv': describe(r['total_variation'] for r in rows),
                          'greedy': summarize_pairs([p for p in pairs if p['prompt_id'] == pid and p['mode'] == 'greedy']),
                          'sample': summarize_pairs([p for p in pairs if p['prompt_id'] == pid and p['mode'] == 'sample'])})
    integrity = prefix_integrity(original, baseline, generated, reference, conditions)
    if not integrity['all_checks_passed']:
        raise RuntimeError('Original-prefix integrity check failed; inspect extension outputs.')
    kl = kl_estimates(reference, conditions)
    divergence_rows = []
    for record in reference:
        if record['mode'] == 'greedy' and record.get('first_divergence_details') is not None:
            divergence_rows.append({k: record[k] for k in [
                'condition', 'prompt_id', 'actual_first_divergent_token_index',
                'first_divergence_details', 'common_generated_prefix',
                'baseline_next_token', 'perturbed_next_token'] if k in record})
    norm = load(ROOT / 'base_model_norm_audit.json')
    optional_files = {}
    for name in ['execution_protocol.json', 'baseline_coupling_control.json',
                 'baseline_reference_checks.json', 'prefix_compatibility_checks.json',
                 'batch_benchmark.json']:
        path = run / name
        if path.exists():
            optional_files[name.removesuffix('.json')] = load(path)
    compatibility_artifacts = []
    for cond in ['baseline'] + conditions:
        for path in sorted((run / cond).glob('prefix_checks_*.json')):
            compatibility_artifacts.append({'source': str(path.relative_to(run)),
                                            'check': load(path)})
    optional_files['prefix_compatibility_artifacts'] = {
        'interpretation': 'These include benchmark candidates and possible rejected batch '
                          'configurations. A failed candidate is not a failure of saved outputs '
                          'if generation correctly fell back to a compatible configuration. '
                          'The old_128_token_integrity_check separately checks actual saved outputs.',
        'records': compatibility_artifacts}
    result = {
        'schema_version': '512-token-extension-v1',
        'created_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'protocol': spec, 'complete_conditions': conditions,
        'all_five_conditions_complete': len(conditions) == 5,
        'partial_analysis': args.partial,
        'model_norm_audit': {k: norm[k] for k in ['unique_parameters', 'unique_tensors', 'global_l2', 'norm_definition']},
        'actual_parameter_displacements': norms,
        'initial_measurements_source': 'Unchanged initial measurements from original run/.',
        'initial_summary': initial_summary,
        'continuation_summary': summaries, 'by_prompt': by_prompt,
        'baseline_top5_probability_ranges': top5,
        'reference_path_kl_summary': {mode: {str(h): kl[mode]['horizons'][str(h)]['evaluation_distribution_descriptive_only']
                                           for h in TOKEN_HORIZONS} for mode in ['greedy', 'sample']},
        'trajectory_kl_and_reference_path_estimates': kl,
        'reference_conditional_tv_by_segment': segment_tv(reference),
        'greedy_first_divergence_details': divergence_rows,
        'old_128_token_integrity_check': integrity,
        'token_horizon_eos_convention': 'EOS is included as a generated token and is absorbing. '
                                        'After termination the sequence is padded with EOS for '
                                        'token-horizon comparison; conditional TV and KL are zero. '
                                        'A difference in EOS timing counts as a token divergence.',
        'index_convention': 'Indices are zero-based; token numbers are one-based. A first-divergence '
                            'index of 128 means the first 128 tokens match and token 129 differs.',
        'sampling_coupling_interpretation': 'Shared-noise mismatch rates describe this coupling; '
                                            'they are not estimates of total variation between '
                                            'complete trajectory distributions.',
        'available_execution_checks': optional_files,
        'analysis_script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    dest = ROOT / ('partial_results512.json' if args.partial else 'measured_results512.json')
    pair_dest = ROOT / ('partial_pairs512.json' if args.partial else 'all_paired_continuations512.json')
    dump(dest, result)
    dump(pair_dest, {'schema_version': '512-token-extension-v1',
                     'complete_conditions': conditions,
                     'token_horizons': TOKEN_HORIZONS, 'word_horizons': WORD_HORIZONS,
                     'token_horizon_eos_convention': result['token_horizon_eos_convention'],
                     'perturbation_pairs': pairs, 'independent_baseline_pairs': independent})
    print(json.dumps({'complete_conditions': conditions, 'results': str(dest), 'pairs': str(pair_dest),
                      'old_prefix_integrity_passed': integrity['all_checks_passed'],
                      'continuations': {key: {'pairs': value['pairs'],
                                             'token_horizons': value['token_horizons'],
                                             'after_128_tokens': value['after_128_tokens']}
                                        for key, value in summaries.items()},
                      'sampled_trajectory_kl_estimate_by_horizon': {
                          h: row['mean_nats'] for h, row in kl['sample']['horizons'].items()}}, indent=2))


if __name__ == '__main__':
    main()
