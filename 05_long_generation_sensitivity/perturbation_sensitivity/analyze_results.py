#!/usr/bin/env python3
"""Summarize fixed-protocol outputs without changing any experimental choices."""
import argparse
import json
import math
import re
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
RUN=ROOT/'run'


def load(path):return json.loads(Path(path).read_text())
def dump(path,x):Path(path).write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n')


def first_diff(a,b):
    for i,(x,y) in enumerate(zip(a,b)):
        if x!=y:return i
    return None if len(a)==len(b) else min(len(a),len(b))


def edit_distance(a,b):
    row=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        new=[i]
        for j,y in enumerate(b,1):
            new.append(min(new[-1]+1,row[j]+1,row[j-1]+(x!=y)))
        row=new
    return row[-1]


def word_view(record,h):
    text=record['text']; matches=list(re.finditer(r'\S+',text))
    # A token-cap-truncated final whitespace unit may be an incomplete word.
    available=record['eos'] or len(matches)>h or (len(matches)>=h and bool(text[-1:].isspace()))
    selected=matches[:h]
    return {'available':available,'early_eos':bool(record['eos'] and len(matches)<h),
            'words':[m.group() for m in selected],
            'text':text[:selected[-1].end()].strip() if selected else '',
            'word_count':len(selected),'total_whitespace_units':len(matches)}


def pair_record(base,new,kind):
    diff=first_diff(base['generated_token_ids'],new['generated_token_ids'])
    words_a=base['text'].split();words_b=new['text'].split()
    wd=first_diff(words_a,words_b)
    out={'comparison':kind,'condition':new['condition'],'prompt_id':base['prompt_id'],
       'prompt':base['prompt'],'mode':base['mode'],
       'baseline_sampling_seed':base['sampling_seed'],'comparison_sampling_seed':new['sampling_seed'],
       'baseline_tokens':base['new_tokens'],'comparison_tokens':new['new_tokens'],
       'baseline_eos':base['eos'],'comparison_eos':new['eos'],
       'first_divergent_token_index':diff,'common_token_prefix_length':diff if diff is not None else len(base['generated_token_ids']),
       'first_divergent_whitespace_word_index':wd,
       'full_token_sequence_equal':base['generated_token_ids']==new['generated_token_ids'],
       'baseline_text':base['text'],'comparison_text':new['text'],'word_horizons':{}}
    for h in [20,50]:
        a=word_view(base,h);b=word_view(new,h)
        valid=a['available'] and b['available']
        d=edit_distance(a['words'],b['words']) if valid else None
        out['word_horizons'][str(h)]={'available':valid,'baseline':a,'comparison':b,
           'word_sequence_equal':a['words']==b['words'] if valid else None,
           'word_edit_distance':d,
           'normalized_word_edit_distance':d/max(len(a['words']),len(b['words']),1) if valid else None}
    return out


def describe(values):
    x=np.array(values,dtype=float)
    return None if not len(x) else {'n':len(x),'mean':float(x.mean()),'median':float(np.median(x)),
      'min':float(x.min()),'max':float(x.max())}


def summarize_pairs(pairs):
    out={'pairs':len(pairs),'full_token_sequence_equal':sum(p['full_token_sequence_equal'] for p in pairs),
         'pairs_with_any_token_divergence':sum(not p['full_token_sequence_equal'] for p in pairs),
         'common_token_prefix_length':describe([p['common_token_prefix_length'] for p in pairs]),
         'word_horizons':{},'token_survival':[]}
    for h in [20,50]:
        rows=[p['word_horizons'][str(h)] for p in pairs]
        usable=[x for x in rows if x['available']]
        out['word_horizons'][str(h)]={'available_pairs':len(usable),'unavailable_pairs':len(rows)-len(usable),
         'equal_word_prefix_pairs':sum(x['word_sequence_equal'] for x in usable),
         'different_word_prefix_pairs':sum(not x['word_sequence_equal'] for x in usable),
         'normalized_word_edit_distance':describe([x['normalized_word_edit_distance'] for x in usable]),
         'unavailable_reasons':'At least one token-capped continuation did not contain enough complete whitespace-delimited words.',
         'early_eos_pairs':sum(x['baseline']['early_eos'] or x['comparison']['early_eos'] for x in usable)}
    for h in range(129):
        alive=sum(p['first_divergent_token_index'] is None or p['first_divergent_token_index']>=h for p in pairs)
        out['token_survival'].append({'horizon_tokens':h,'identical_so_far':alive,'fraction':alive/len(pairs) if pairs else None})
    return out


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--partial',action='store_true');args=ap.parse_args()
    baseline=load(RUN/'baseline/generations.json')
    if len(baseline)<15:raise RuntimeError('Baseline is not complete')
    bm={(r['mode'],r['sampling_seed'],r['prompt_id']):r for r in baseline}
    initial_base={r['prompt_id']:r for r in load(RUN/'baseline/initial.json')}
    spec=load(ROOT/'experiment_protocol.json')
    conditions=[];initials=[];pairs=[];reference=[];norms=[]
    for i in range(1,6):
        cond=f'direction_{i:02d}';d=RUN/cond
        if not (d/'generations.json').exists():continue
        gg=load(d/'generations.json')
        if len(gg)!=15:continue
        if not (d/'reference_diagnostics.json').exists():continue
        dd=load(d/'reference_diagnostics.json')
        if len(dd)!=15:continue
        conditions.append(cond);norms.extend(load(d/'norm_audit.json'))
        for label in ['low','high']:
            for q in load(d/f'initial_{label}.json'):initials.append({'condition':cond,'radius_label':label,**q})
        for q in gg:pairs.append(pair_record(bm[(q['mode'],q['sampling_seed'],q['prompt_id'])],q,'parameter_perturbation'))
        reference.extend(dd)
    if not args.partial and len(conditions)!=5:raise RuntimeError(f'Only {len(conditions)} conditions complete')
    independent=[]
    s1,s2=spec['decoding']['sampling_seeds']
    for prompt in spec['prompts_fixed_before_evaluation']:
        independent.append(pair_record(bm[('sample',s1,prompt['id'])],bm[('sample',s2,prompt['id'])],'independent_baseline_sampling'))
    summaries={'greedy':summarize_pairs([p for p in pairs if p['mode']=='greedy']),
               'temperature_one_shared_noise':summarize_pairs([p for p in pairs if p['mode']=='sample']),
               'temperature_one_independent_baseline':summarize_pairs(independent)}
    init_summary={}
    for label in ['low','high']:
        rr=[r for r in initials if r['radius_label']==label]
        init_summary[label]={'comparisons':len(rr),'total_variation':describe([r['total_variation'] for r in rr]),
         'forward_kl':describe([r['forward_kl'] for r in rr]),
         'max_abs_change_in_baseline_top5_probability':describe([r['max_absolute_change_baseline_top5_probability'] for r in rr]),
         'top1_flips':sum(r['top1_changed'] for r in rr),'top5_overlap_count':describe([r['top5_overlap_count'] for r in rr])}
    byprompt=[];top5_table=[]
    for prompt in spec['prompts_fixed_before_evaluation']:
        pid=prompt['id'];rr=[r for r in initials if r['radius_label']=='high' and r['prompt_id']==pid]
        bp={'prompt_id':pid,'prompt':prompt['text'],'initial_tv':describe([r['total_variation'] for r in rr]),
         'initial_max_top5_probability_change':describe([r['max_absolute_change_baseline_top5_probability'] for r in rr]),
         'initial_top1_flips':sum(r['top1_changed'] for r in rr),
         'greedy':summarize_pairs([p for p in pairs if p['prompt_id']==pid and p['mode']=='greedy']),
         'sample':summarize_pairs([p for p in pairs if p['prompt_id']==pid and p['mode']=='sample'])}
        byprompt.append(bp)
        for token in initial_base[pid]['top5']:
            pp=[]
            for r in rr:
                t=next(t for t in r['baseline_top5_scored_here'] if t['id']==token['id']);pp.append(t['probability'])
            top5_table.append({'prompt_id':pid,'prompt':prompt['text'],'token_id':token['id'],'token':token['token'],
              'baseline_probability':token['probability'],'perturbed_min_probability':min(pp) if pp else None,
              'perturbed_max_probability':max(pp) if pp else None,'perturbed_probabilities':pp})
    kl_summary={};ref_tv={}
    for mode in ['greedy','sample']:
        rr=[r for r in reference if r['mode']==mode]
        kl_summary[mode]={str(H):describe([r['reference_path_kl_sums'][str(H)] for r in rr]) for H in [1,20,50,128]}
        ref_tv[mode]={'mean_conditional_tv_per_trace':describe([r['mean_conditional_tv'] for r in rr]),
                     'max_conditional_tv_per_trace':describe([r['max_conditional_tv'] for r in rr])}
    divergence_rows=[]
    for r in reference:
        if r['mode']=='greedy' and r.get('first_divergence_details') is not None:
            divergence_rows.append({k:r[k] for k in ['condition','prompt_id','actual_first_divergent_token_index',
               'first_divergence_details','common_generated_prefix','baseline_next_token','perturbed_next_token']})
    result={'protocol':spec,'complete_conditions':conditions,'all_five_conditions_complete':len(conditions)==5,
       'model_norm_audit':{k:load(ROOT/'base_model_norm_audit.json')[k] for k in ['unique_parameters','unique_tensors','global_l2','norm_definition']},
       'actual_parameter_displacements':norms,'initial_summary':init_summary,'continuation_summary':summaries,
       'by_prompt':byprompt,'baseline_top5_probability_ranges':top5_table,
       'reference_path_kl_summary':kl_summary,'reference_conditional_tv_summary':ref_tv,
       'trajectory_kl_interpretation':'For mode sample, averaging path sums estimates trajectory KL under baseline sampling, averaged over the5fixed prompts and5directions. Only2baseline samples perprompt, shared acrossdirections; no certified bound or confidenceinterval is asserted. For greedy, these are referencepathdiagnostics only.',
       'greedy_first_divergence_details':divergence_rows,
       'sampling_control':load(RUN/'baseline_coupling_control.json'),
       'baseline_generation_teacher_forcing_checks':load(RUN/'baseline_reference_checks.json')}
    dest=ROOT/('partial_results.json' if args.partial else 'measured_results.json')
    dump(dest,result)
    dump(ROOT/('partial_pairs.json' if args.partial else 'all_paired_continuations.json'),{'perturbation_pairs':pairs,'independent_baseline_pairs':independent})
    print(json.dumps({'complete_conditions':conditions,'initial_summary':init_summary,
      'continuations':{k:{kk:vv for kk,vv in v.items() if kk!='token_survival'} for k,v in summaries.items()},
      'kl':kl_summary},indent=2))


if __name__=='__main__':main()
