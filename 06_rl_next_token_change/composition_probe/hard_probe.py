#!/usr/bin/env python3
"""Exploratory harder arithmetic extension; all cases frozen before scoring."""
import argparse
import hashlib
import json
import math
import random
from datetime import datetime, timezone
from pathlib import Path

import torch
from probe import ROOT, canonical_scores, dump, load


def prepare(out):
    rng=random.Random(20261202)
    cases=[]
    for i in range(12):
        a=rng.randint(111,997)
        b=rng.randint(21,99) if i<8 else rng.randint(111,397)
        product=a*b
        d=rng.choice([3,4,6,7,8,9,11,12,13,14,16,17])
        answer=rng.randint(max(101,product//(4*d)),product//d-1)
        remaining=d*answer
        c=product-remaining
        assert c>0 and remaining>0 and remaining%d==0
        q=(f'A bakery makes {a} trays of {b} rolls each. It sells {c} rolls. '
           f'It puts all the remaining rolls into bags containing {d} rolls each. '
           'How many bags does it fill?')
        user=('Solve this math problem. Show the three calculations concisely, '
              'then end with ANSWER: <number>.\n\n'+q)
        prefixes=[('multiply',f'Total rolls: {a} * {b} = ',product),
                  ('subtract',f'\nRemaining rolls: {product} - {c} = ',remaining),
                  ('divide',f'\nBags: {remaining} / {d} = ',answer)]
        text='';spans=[]
        for label,prefix,num in prefixes:
            text+=prefix;start=len(text);text+=str(num)
            spans.append({'name':label,'start':start,'end':len(text),'number':num})
        text+=f'\nANSWER: {answer}'
        cases.append({'id':f'hard_bakery_{i:02d}','question':q,'user_prompt':user,
                      'values':{'a':a,'b':b,'c':c,'d':d,'product':product,'remaining':remaining,'answer':answer},
                      'canonical_completion':text,'number_spans':spans})
    suitefile=out/'hard_suite.json'
    if suitefile.exists():raise RuntimeError('Refusing to overwrite an existing frozen suite')
    dump(suitefile,cases)
    dump(out/'hard_protocol.json',{
      'purpose':'Exploratory adaptive extension after the first bakery suite was too easy; not a held-out benchmark',
      'construction':'12 cases from Python random.Random(20261202); first 8 three-digit by two-digit products, last 4 three-digit by three-digit products; subtraction and exact integer division',
      'frozen_at_utc':datetime.now(timezone.utc).isoformat(),
      'suite_sha256':hashlib.sha256(suitefile.read_bytes()).hexdigest(),
      'selection':'Rank by increased sum of correct digit log probabilities, separately from newline formatting probability. Inspect before-false/after-true correct-digit argmax at identical prefixes.',
      'comparison':'Same prompt, same teacher-forced canonical reasoning prefixes; same original architecture configuration and published RL nonthinking chat template.',
      'dtype':'FP32 forward and FP64 log-softmax; 2 CPU threads; one checkpoint loaded at a time',
      'scope':'Only canonical scoring here, no new free generation. Digit sequence probability conditional on supplied textual prefixes is not unrestricted problem success.',
      'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    })
    print(json.dumps({'event':'prepared','suite_sha256':hashlib.sha256(suitefile.read_bytes()).hexdigest(),'cases':[c['values'] for c in cases]}),flush=True)


def summarize(scores):
    result=[]
    for step in scores['steps']:
        digit_tokens=[t for t in step['tokens'] if t['token'].isdigit()]
        assert ''.join(t['token'] for t in digit_tokens)==str(step['correct_number'])
        newline=[t for t in step['tokens'] if t['token']=='\n']
        assert len(newline)==1
        lp=sum(t['log_probability'] for t in digit_tokens)
        result.append({'operation':step['operation'],'number':step['correct_number'],
                       'digit_log_probability':lp,'digit_probability':math.exp(lp),
                       'newline_probability':newline[0]['probability'],
                       'all_gold_digit_top1_full_vocab':all(t['top'][0]['id']==t['token_id'] for t in digit_tokens),
                       'gold_digit_top1_full_vocab':[t['top'][0]['id']==t['token_id'] for t in digit_tokens],
                       'all_gold_digit_top1_among_digits':all(max(t['digits'],key=lambda x:x['probability'])['id']==t['token_id'] for t in digit_tokens)})
    return result


def rank(out):
    by_label={lab:{x['case_id']:x for x in map(json.loads,(out/f'hard_{lab}_scores.jsonl').read_text().splitlines())} for lab in ['before','after']}
    ranking=[]
    for cid,b in by_label['before'].items():
        a=by_label['after'][cid]
        steps=[]
        for bs,as_ in zip(b['digits_only'],a['digits_only']):
            steps.append({'operation':bs['operation'],'before':bs,'after':as_,
                          'delta_digit_log_probability':as_['digit_log_probability']-bs['digit_log_probability'],
                          'gold_digit_top1_flips':sum((not x) and y for x,y in zip(bs['gold_digit_top1_full_vocab'],as_['gold_digit_top1_full_vocab'])),
                          'gold_digit_top1_regressions':sum(x and (not y) for x,y in zip(bs['gold_digit_top1_full_vocab'],as_['gold_digit_top1_full_vocab']))})
        ranking.append({'case_id':cid,'question':b['question'],'gold':b['gold'],
                        'delta_sum_digit_log_probability':sum(s['delta_digit_log_probability'] for s in steps),
                        'positive_digit_flips':sum(s['gold_digit_top1_flips'] for s in steps),
                        'negative_digit_flips':sum(s['gold_digit_top1_regressions'] for s in steps),
                        'steps':steps})
    ranking.sort(key=lambda x:x['delta_sum_digit_log_probability'],reverse=True)
    dump(out/'hard_ranking.json',ranking)
    print(json.dumps([{'case':x['case_id'],'delta_lp':x['delta_sum_digit_log_probability'],'flips':x['positive_digit_flips'],'regressions':x['negative_digit_flips'],'probabilities':[(s['operation'],s['before']['digit_probability'],s['after']['digit_probability']) for s in x['steps']]} for x in ranking],indent=2),flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--label',choices=['prepare','before','after','rank'],required=True)
    ap.add_argument('--out',type=Path,default=ROOT/'results')
    args=ap.parse_args()
    if args.label=='prepare':prepare(args.out);return
    if args.label=='rank':rank(args.out);return
    torch.set_num_interop_threads(1)
    cases=json.loads((args.out/'hard_suite.json').read_text())
    model,tok=load(args.label,threads=2)
    print(json.dumps({'event':'loaded','label':args.label}),flush=True)
    with (args.out/f'hard_{args.label}_scores.jsonl').open('x') as f:
        for case in cases:
            scores=canonical_scores(model,tok,case)
            short=summarize(scores)
            result={'case_id':case['id'],'label':args.label,'question':case['question'],
                    'gold':case['values']['answer'],'scores':scores,'digits_only':short}
            f.write(json.dumps(result,ensure_ascii=False)+'\n');f.flush()
            print(json.dumps({'case':case['id'],'label':args.label,'digits_only':short}),flush=True)


if __name__=='__main__':main()
