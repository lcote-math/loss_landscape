#!/usr/bin/env python3
"""Separate arithmetic digit competition from comma/newline formatting."""
import json
import math
from pathlib import Path

root=Path(__file__).resolve().parent/'results'
models={label:{r['case_id']:r for r in map(json.loads,(root/f'hard_{label}_scores.jsonl').read_text().splitlines())}
        for label in ['before','after']}
ranked=[]
for cid,b in models['before'].items():
    a=models['after'][cid]
    changes=[]
    for bs,as_ in zip(b['scores']['steps'],a['scores']['steps']):
        bdigits=[x for x in bs['tokens'] if x['token'].isdigit()]
        adigits=[x for x in as_['tokens'] if x['token'].isdigit()]
        assert len(bdigits)==len(adigits)
        digit_changes=[]
        for bt,at in zip(bdigits,adigits):
            assert bt['prefix']==at['prefix'] and bt['token_id']==at['token_id']
            row={'gold_digit':bt['token'],'prefix':bt['prefix']}
            for label,t in [('before',bt),('after',at)]:
                correct=next(x for x in t['digits'] if x['id']==t['token_id'])
                wrong=max((x for x in t['digits'] if x['id']!=t['token_id']),key=lambda x:x['logit'])
                digit_total=sum(x['probability'] for x in t['digits'])
                row[label]={'full_vocabulary_probability':correct['probability'],
                            'probability_conditional_on_digit':correct['probability']/digit_total,
                            'correct_logit':correct['logit'],'strongest_wrong_digit':wrong['token'],
                            'strongest_wrong_logit':wrong['logit'],
                            'margin_over_strongest_wrong_digit':correct['logit']-wrong['logit']}
            row['delta_digit_log_probability']=math.log(row['after']['probability_conditional_on_digit'])-math.log(row['before']['probability_conditional_on_digit'])
            row['positive_digit_flip']=row['before']['margin_over_strongest_wrong_digit']<0<=row['after']['margin_over_strongest_wrong_digit']
            row['negative_digit_flip']=row['after']['margin_over_strongest_wrong_digit']<0<=row['before']['margin_over_strongest_wrong_digit']
            digit_changes.append(row)
        changes.append({'operation':bs['operation'],'number':bs['correct_number'],
                        'delta_sum_digit_log_probability':sum(x['delta_digit_log_probability'] for x in digit_changes),
                        'positive_digit_flips':sum(x['positive_digit_flip'] for x in digit_changes),
                        'negative_digit_flips':sum(x['negative_digit_flip'] for x in digit_changes),
                        'digits':digit_changes})
    ranked.append({'case_id':cid,'question':b['question'],'gold':b['gold'],
                   'delta_sum_digit_log_probability':sum(x['delta_sum_digit_log_probability'] for x in changes),
                   'positive_digit_flips':sum(x['positive_digit_flips'] for x in changes),
                   'negative_digit_flips':sum(x['negative_digit_flips'] for x in changes),
                   'steps':changes})
ranked.sort(key=lambda x:x['delta_sum_digit_log_probability'],reverse=True)
dest=root/'hard_digit_analysis.json'
dest.write_text(json.dumps({'scope':'Arithmetic-digit comparison, explicitly conditioning on next token being one of digits0–9; diagnostic only, not unconstrained model success probability. This removes probability mass assigned to thousands commas and other punctuation.','ranking':ranked},indent=2)+'\n')
print(json.dumps([{'case':x['case_id'],'delta_lp_digits_conditional':x['delta_sum_digit_log_probability'],'positive_flips':x['positive_digit_flips'],'negative_flips':x['negative_digit_flips'],'operations':[(q['operation'],q['delta_sum_digit_log_probability']) for q in x['steps']]} for x in ranked],indent=2))
