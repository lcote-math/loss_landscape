#!/usr/bin/env python3
"""Extend the frozen 128-token perturbation experiment to 512 tokens.

Original prefixes and diagnostic positions 0:128 remain byte-for-byte unchanged.
Only suffix logits are cached; all RNG draws retain the original 5 x V shape.
"""
import copy
import gc
import hashlib
import importlib.util
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OLD = ROOT / 'run'
specmod = importlib.util.spec_from_file_location('original_experiment', OLD / 'experiment.py')
base = importlib.util.module_from_spec(specmod)
specmod.loader.exec_module(base)
base.HERE = HERE
dump, progress = base.dump, base.progress
EOS, PREFIX = base.EOS, 128
HORIZONS = [1, 20, 50, 128, 256, 384, 512]


def load(path):
    return json.loads(Path(path).read_text())


def groups_for(rows):
    groups = []
    for start in range(0, len(rows), 5):
        group = rows[start:start+5]
        assert len(group) == 5
        key = (group[0]['mode'], group[0]['sampling_seed'])
        assert all((r['mode'], r['sampling_seed']) == key for r in group)
        groups.append((key[0], key[1], start, start+5))
    return groups


def choose(logits, groups, rngs):
    chosen = torch.empty(logits.shape[0], dtype=torch.long)
    for mode, seed, start, end in groups:
        if mode == 'greedy':
            chosen[start:end] = logits[start:end].argmax(-1)
        else:
            # Never combine or resize these draws, even in a 15-row model batch.
            noise = torch.empty((5, logits.shape[-1]), dtype=torch.float32)
            noise.exponential_(1, generator=rngs[seed]).log_().neg_()
            chosen[start:end] = (logits[start:end] + noise).argmax(-1)
    return chosen


@torch.inference_mode()
def resume_batch(model, tok, old_rows, maximum, condition, tag, heartbeat=True):
    started = time.monotonic()
    count = len(old_rows)
    groups = groups_for(old_rows)
    rngs = {seed: torch.Generator(device='cpu').manual_seed(seed)
            for mode, seed, _, _ in groups if mode == 'sample'}
    enc = tok([r['prompt'] for r in old_rows], add_special_tokens=False,
              return_tensors='pt', padding=True)
    width = enc['input_ids'].shape[1]
    suffix = torch.full((count, PREFIX), EOS, dtype=torch.long)
    output = [list(r['generated_token_ids']) for r in old_rows]
    for i, row in enumerate(old_rows):
        ids = row['generated_token_ids']
        assert len(ids) <= PREFIX
        assert len(ids) == PREFIX or row['eos']
        assert bool(ids and ids[-1] == EOS) == row['eos']
        suffix[i, :len(ids)] = torch.tensor(ids)
    ids = torch.cat([enc['input_ids'], suffix], -1)
    mask = torch.cat([enc['attention_mask'], torch.ones_like(suffix)], -1)
    pos = mask.long().cumsum(-1)-1
    pos.masked_fill_(mask == 0, 1)
    out = model.model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=True)
    hidden, past = out.last_hidden_state, out.past_key_values
    del out

    # Validate all recorded decisions, and consume exactly 128 separate 5 x V
    # draws for each sampling seed. Terminated rows still consume noise.
    mismatches = []
    checked = 0
    for start in range(0, PREFIX, 16):
        z = model.lm_head(hidden[:, width-1+start:width-1+min(start+16, PREFIX)])
        for j in range(z.shape[1]):
            at = start+j
            picked = choose(z[:, j], groups, rngs)
            for i, row in enumerate(old_rows):
                if at < len(output[i]):
                    checked += 1
                    if int(picked[i]) != output[i][at]:
                        mismatches.append({'row': i, 'prompt_id': row['prompt_id'],
                          'mode': row['mode'], 'sampling_seed': row['sampling_seed'],
                          'index': at, 'recorded_id': output[i][at], 'recomputed_id': int(picked[i])})
        del z
    check = {'condition': condition, 'tag': tag, 'batch_size': count,
             'checked_recorded_decisions': checked, 'mismatches': mismatches,
             'all_compatible': not mismatches, 'sampling_draws_replayed_per_seed': PREFIX,
             'replay_draw_shape': [5, model.config.vocab_size]}
    dump(HERE/condition/f'prefix_checks_{tag}.json', check)
    if mismatches:
        del hidden, past
        gc.collect()
        raise ValueError(f'Prefix incompatibility: {condition}/{tag}: {mismatches[:3]}')
    logits = model.lm_head(hidden[:, -1])
    del hidden
    active = torch.tensor([not r['eos'] for r in old_rows], dtype=torch.bool)
    prefill_seconds = time.monotonic()-started
    decoding_started = time.monotonic()
    steps = 0
    for step in range(PREFIX, maximum):
        if not active.any():
            break
        picked = choose(logits, groups, rngs)
        for i in range(count):
            if active[i]:
                output[i].append(int(picked[i]))
        active &= picked.ne(EOS)
        steps += 1
        if heartbeat and (step+1) % 64 == 0:
            progress('generation_progress', condition=condition, tag=tag, batch_size=count,
                     token_step=step+1, active_rows=int(active.sum()),
                     decoding_seconds=time.monotonic()-decoding_started)
        if step+1 == maximum or not active.any():
            break
        next_ids = torch.where(active, picked, torch.full_like(picked, EOS))[:, None]
        mask = torch.cat([mask, torch.ones((count, 1), dtype=mask.dtype)], -1)
        pos = mask.sum(-1, keepdim=True)-1
        result = model.model(input_ids=next_ids, attention_mask=mask, position_ids=pos,
                             past_key_values=past, use_cache=True)
        past = result.past_key_values
        logits = model.lm_head(result.last_hidden_state[:, -1])
        del result
    decoding_seconds = time.monotonic()-decoding_started
    elapsed = time.monotonic()-started
    result_rows = []
    for old, seq in zip(old_rows, output):
        assert seq[:len(old['generated_token_ids'])] == old['generated_token_ids']
        if old['eos']:
            assert seq == old['generated_token_ids']
        text = tok.decode(seq, skip_special_tokens=True)
        record = {k: v for k, v in old.items() if not k.startswith('reference_cache')}
        record.update({'condition': condition, 'generated_token_ids': seq, 'text': text,
          'new_tokens': len(seq), 'eos': bool(seq and seq[-1] == EOS), 'max_new_tokens': maximum,
          'whitespace_words': len(text.split()), 'batch_seconds': elapsed,
          'extension_batch_size': count, 'extension_prefix_preserved_tokens': len(old['generated_token_ids']),
          'extension_decode_steps': steps, 'extension_decoding_seconds': decoding_seconds,
          'extension_prefill_and_validation_seconds': prefill_seconds})
        result_rows.append(record)
    del past, logits
    gc.collect()
    return result_rows, check


@torch.inference_mode()
def generate_condition(model, tok, old_rows, maximum, condition, preferred_batch):
    start = time.monotonic()
    chosen_batch = preferred_batch
    if preferred_batch == 15:
        try:
            rows, _ = resume_batch(model, tok, old_rows, maximum, condition, 'batch15')
        except ValueError as err:
            progress('batch_fallback', condition=condition, reason=str(err), batch_size=5)
            chosen_batch = 5
    if chosen_batch == 5:
        rows = []
        for j in range(0, 15, 5):
            rr, _ = resume_batch(model, tok, old_rows[j:j+5], maximum, condition, f'batch5_group{j//5}')
            rows.extend(rr)
            dump(HERE/condition/'generations.json', rows)
    dump(HERE/condition/'generations.json', rows)
    progress('generation_complete', condition=condition, selected_batch_size=chosen_batch,
             seconds=time.monotonic()-start, generated_lengths=[r['new_tokens'] for r in rows])
    return rows


@torch.inference_mode()
def cache_baseline_suffix(model, traces):
    cache = HERE/'cache'
    cache.mkdir(exist_ok=True)
    checks = []
    for ti, trace in enumerate(traces):
        h, positions, targets = base.reference_hidden(model, trace)
        count = max(0, len(targets)-PREFIX)
        trace['reference_cache_start_index'] = PREFIX
        trace['reference_cache_file'] = f'reference_{ti:02d}_suffix.npy' if count else None
        mismatches = []
        if count:
            mm = np.lib.format.open_memmap(cache/trace['reference_cache_file'], mode='w+',
                                          dtype=np.float32, shape=(count, model.config.vocab_size))
            for start in range(PREFIX, len(targets), 16):
                z = model.lm_head(h[positions[start:start+16]])
                mm[start-PREFIX:start-PREFIX+len(z)] = z.numpy()
                if trace['mode'] == 'greedy':
                    mismatches.extend(start+j for j, (a, b) in enumerate(zip(z.argmax(-1).tolist(), targets[start:start+len(z)].tolist())) if a != b)
                del z
            mm.flush()
            del mm
        if trace['mode'] == 'greedy':
            checks.append({'prompt_id': trace['prompt_id'],
                           'cached_generation_vs_teacher_forcing_argmax_mismatches': mismatches,
                           'checked_new_positions': count, 'original128_check_inherited': True})
            assert not mismatches, checks[-1]
        del h
        progress('baseline_reference_cached', reference_index=ti, tokens=len(targets), suffix_tokens=count)
    dump(HERE/'baseline_reference_checks.json', checks)
    return traces


@torch.inference_mode()
def score_references(model, tok, traces, actual_generations, condition):
    old_diagnostics = load(OLD/condition/'reference_diagnostics.json')
    allrows = []
    actual = {(q['mode'], q['sampling_seed'], q['prompt_id']): q for q in actual_generations}
    for ti, trace in enumerate(traces):
        old = old_diagnostics[ti]
        assert (old['prompt_id'], old['mode'], old['sampling_seed']) == (trace['prompt_id'], trace['mode'], trace['sampling_seed'])
        rows = copy.deepcopy(old['positions'])
        assert len(rows) == min(PREFIX, len(trace['generated_token_ids']))
        if len(trace['generated_token_ids']) > PREFIX:
            h, positions, targets = base.reference_hidden(model, trace)
            mm = np.load(HERE/'cache'/trace['reference_cache_file'], mmap_mode='r')
            for start in range(PREFIX, len(targets), 16):
                z = model.lm_head(h[positions[start:start+16]]).double()
                b = torch.from_numpy(np.array(mm[start-PREFIX:start-PREFIX+len(z)], copy=True)).double()
                lp, bl = z.log_softmax(-1), b.log_softmax(-1)
                p, q = bl.exp(), lp.exp()
                tv, kl = .5*(p-q).abs().sum(-1), (p*(bl-lp)).sum(-1)
                assert torch.isfinite(kl).all() and torch.isfinite(tv).all()
                assert float(kl.min()) > -1e-10
                assert float((q.sum(-1)-1).abs().max()) < 1e-10
                top2, btop2 = z.topk(2,-1), b.topk(2,-1)
                for j in range(len(z)):
                    tid, at = int(targets[start+j]), start+j
                    rows.append({'index': at, 'recorded_token_id': tid, 'recorded_token': tok.decode([tid]),
                      'total_variation': float(tv[j]), 'forward_kl': max(0.,float(kl[j])),
                      'baseline_argmax_id': int(btop2.indices[j,0]), 'perturbed_argmax_id': int(top2.indices[j,0]),
                      'baseline_top1_top2_logit_margin': float(btop2.values[j,0]-btop2.values[j,1]),
                      'perturbed_top1_top2_logit_margin': float(top2.values[j,0]-top2.values[j,1]),
                      'baseline_recorded_token_logprob': float(bl[j,tid]), 'perturbed_recorded_token_logprob': float(lp[j,tid]),
                      'perturbed_logit_of_baseline_argmax': float(z[j,int(btop2.indices[j,0])]),
                      'baseline_logit_of_perturbed_argmax': float(b[j,int(top2.indices[j,0])])})
                del z,b,lp,bl,p,q,tv,kl,top2,btop2
            del h,mm
        flags = [r['index'] for r in rows if r['perturbed_argmax_id'] != r['recorded_token_id']]
        totals = {str(H): math.fsum(r['forward_kl'] for r in rows[:H]) for H in HORIZONS}
        match = actual[(trace['mode'], trace['sampling_seed'], trace['prompt_id'])]
        divergence = base.first_difference(trace['generated_token_ids'], match['generated_token_ids'])
        rec = {'condition':condition, 'reference_index':ti, 'prompt_id':trace['prompt_id'],
          'mode':trace['mode'], 'sampling_seed':trace['sampling_seed'],
          'reference_tokens':len(rows), 'reference_eos':trace['eos'],
          'reference_path_kl_sums':totals, 'mean_conditional_tv':float(np.mean([r['total_variation'] for r in rows])),
          'max_conditional_tv':max(r['total_variation'] for r in rows),
          'actual_first_divergent_token_index':divergence,
          'first_reference_argmax_not_recorded_token':flags[0] if flags else None,
          'positions':rows, 'original128_positions_inherited_exactly':True}
        if trace['mode'] == 'greedy':
            predicted = flags[0] if flags else None
            rec['greedy_first_divergence_check_passed'] = predicted == divergence
            assert predicted == divergence, {'condition':condition,'prompt':trace['prompt_id'],'predicted':predicted,'actual':divergence}
            if divergence is not None:
                rec.update({'first_divergence_details':rows[divergence],
                  'common_generated_prefix':tok.decode(trace['generated_token_ids'][:divergence],skip_special_tokens=True),
                  'baseline_next_token':tok.decode([trace['generated_token_ids'][divergence]]),
                  'perturbed_next_token':tok.decode([match['generated_token_ids'][divergence]])})
        allrows.append(rec)
        dump(HERE/condition/'reference_diagnostics.json', allrows)
        if ti % 5 == 4:
            progress('reference_diagnostics_progress', condition=condition, completed_references=ti+1)
    return allrows


@torch.inference_mode()
def main():
    HERE.mkdir(exist_ok=True)
    torch.set_num_interop_threads(1)
    protocol = ROOT/'experiment_protocol512.json'
    spec, norm = load(protocol), load(ROOT/'base_model_norm_audit.json')
    frozen = {'protocol':spec, 'protocol_sha256':hashlib.sha256(protocol.read_bytes()).hexdigest(),
      'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
      'parent_runner_sha256':hashlib.sha256((OLD/'experiment.py').read_bytes()).hexdigest(),
      'created_at_utc':datetime.now(timezone.utc).isoformat(), 'cpu_threads':6, 'torch':torch.__version__,
      'baseline_logit_cache':'Suffix only, positions128 onward; scratch-only and excluded from deliverables.',
      'initial_measurements':'Inherited unchanged from original run/.',
      'old_fixed_prefix_diagnostics':'First128 positions copied exactly from original run/.'}
    dump(HERE/'execution_protocol.json', frozen)
    model,tok = base.load_model(6)
    progress('loaded', parameters=sum(p.numel() for p in model.parameters()))
    old_baseline = load(OLD/'baseline'/'generations.json')
    # One short comparison; benchmark traces are discarded after the decision.
    small, _ = resume_batch(model,tok,old_baseline[5:10],PREFIX+16,'baseline','benchmark5',False)
    large = None
    problem = None
    try:
        large, _ = resume_batch(model,tok,old_baseline,PREFIX+16,'baseline','benchmark15',False)
    except ValueError as err:
        problem = str(err)
    speed5 = small[0]['extension_decoding_seconds']/small[0]['extension_decode_steps']
    speed15 = None if large is None else large[0]['extension_decoding_seconds']/large[0]['extension_decode_steps']
    agreement = large is not None and all(a['generated_token_ids'] == b['generated_token_ids'] for a,b in zip(small,large[5:10]))
    selected = 15 if agreement and speed15 < 2.4*speed5 else 5
    benchmark = {'batch5_seconds_per_step':speed5,'batch15_seconds_per_step':speed15,
      'full_experiment_estimated_speedup':None if speed15 is None else 3*speed5/speed15,
      'shared_sample_seed71001_extension16_tokens_exactly_agree':agreement,
      'prefix_problem':problem,'selected_batch_size':selected,'benchmark_new_steps':16,
      'selection_rule':'Use15 if all prefix decisions and the16-token sampled extension agree, and throughput exceeds batch5 by at least25 percent.'}
    dump(HERE/'batch_benchmark.json',benchmark)
    frozen['selected_batch_size']=selected
    dump(HERE/'execution_protocol.json',frozen)
    progress('batch_selected',**benchmark)
    maximum=spec['decoding']['max_new_tokens']
    baseline=generate_condition(model,tok,old_baseline,maximum,'baseline',selected)
    baseline=cache_baseline_suffix(model,baseline)
    dump(HERE/'baseline'/'generations.json',baseline)
    coupling=load(OLD/'baseline_coupling_control.json')
    coupling['scope']='Original128-token exact repeat; extension16-token exact batch5/batch15 comparison recorded in batch_benchmark.json.'
    dump(HERE/'baseline_coupling_control.json',coupling)
    progress('baseline_complete',reference_traces=len(baseline))
    summary=[]
    with safe_open(str(base.MODEL/'model.safetensors'),framework='pt',device='cpu') as bf:
        for di,seed in enumerate(spec['perturbations']['direction_seeds'],1):
            condition=f'direction_{di:02d}'
            started=time.monotonic()
            rng=torch.Generator(device='cpu').manual_seed(seed)
            noise=torch.randn(norm['unique_parameters'],generator=rng,dtype=torch.float32)
            noise_norm=math.sqrt(base.l2sq(noise))
            scale=spec['perturbations']['primary_relative_radius']*norm['global_l2']/noise_norm
            audit=base.apply_noise(model,bf,noise,scale,norm['global_l2'])
            old_audit=next(a for a in load(OLD/condition/'norm_audit.json') if a['radius_label']=='high')
            assert audit['actual_delta_l2']==old_audit['actual_delta_l2']
            assert noise_norm==old_audit['gaussian_l2'] and scale==old_audit['gaussian_scale']
            audit.update({k:old_audit[k] for k in ['direction_seed','condition','radius_label','target_relative_radius','gaussian_l2','gaussian_scale']})
            audit['exactly_matches_original_high_radius_audit']=True
            dump(HERE/condition/'norm_audit.json',[audit])
            del noise
            gc.collect()
            progress('perturbation_restored',condition=condition,actual_relative_radius=audit['actual_relative_l2'])
            generated=generate_condition(model,tok,load(OLD/condition/'generations.json'),maximum,condition,selected)
            diagnostics=score_references(model,tok,baseline,generated,condition)
            sm={'condition':condition,'direction_seed':seed,'actual_relative_radius':audit['actual_relative_l2'],
              'greedy_first_divergences':{r['prompt_id']:r['actual_first_divergent_token_index'] for r in diagnostics if r['mode']=='greedy'},
              'sample_first_divergences':[{'prompt_id':r['prompt_id'],'seed':r['sampling_seed'],'index':r['actual_first_divergent_token_index']} for r in diagnostics if r['mode']=='sample'],
              'mc_trajectory_kl_mean_over_10_sampled_traces':{str(H):float(np.mean([r['reference_path_kl_sums'][str(H)] for r in diagnostics if r['mode']=='sample'])) for H in HORIZONS},
              'seconds':time.monotonic()-started}
            summary.append(sm)
            dump(HERE/'condition_summary.json',summary)
            progress('condition_complete',**sm)
    progress('finished',conditions=len(summary),primary_generations=15*(1+len(summary)))


if __name__=='__main__':
    main()
