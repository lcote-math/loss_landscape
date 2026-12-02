#!/usr/bin/env python3
"""Matched before/after math-RL probes; fixed prompts, FP32 CPU inference."""
import argparse
import hashlib
import json
import math
import re
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


ROOT=Path(__file__).resolve().parent
WORK=ROOT.parent
MODEL_DIRS={'before':WORK/'models/qwen3_06b_before','after':WORK/'models/qwen3_06b_after'}


def dump(path,obj):
    Path(path).write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n')


def suite():
    # Fixed before examining checkpoint outputs. Every gold is computed exactly.
    tuples=[(17,24,285,3),(23,18,126,6),(27,16,207,3),(19,28,259,7),
            (37,18,126,3),(26,35,190,8),(43,16,208,6),(29,24,156,9),
            (47,23,361,8),(38,27,246,12),(57,14,168,9),(34,29,206,12)]
    cases=[]
    for i,(a,b,c,d) in enumerate(tuples):
        product=a*b;remaining=product-c
        assert remaining%d==0
        answer=remaining//d
        q=(f'A bakery makes {a} trays of {b} rolls each. It sells {c} rolls. '
           f'It puts all the remaining rolls into bags containing {d} rolls each. '
           'How many bags does it fill?')
        user=('Solve this math problem. Show the three calculations concisely, '
              'then end with ANSWER: <number>.\n\n'+q)
        prefix1=f'Total rolls: {a} * {b} = '
        prefix2=f'\nRemaining rolls: {product} - {c} = '
        prefix3=f'\nBags: {remaining} / {d} = '
        text='';spans=[]
        for label,pre,num in [('multiply',prefix1,product),('subtract',prefix2,remaining),('divide',prefix3,answer)]:
            text+=pre;start=len(text);text+=str(num)
            spans.append({'name':label,'start':start,'end':len(text),'number':num})
        text+=f'\nANSWER: {answer}'
        cases.append({'id':f'bakery_{i:02d}','question':q,'user_prompt':user,
                      'values':{'a':a,'b':b,'c':c,'d':d,'product':product,'remaining':remaining,'answer':answer},
                      'canonical_completion':text,'number_spans':spans})
    return cases


def prepare(out):
    out.mkdir(parents=True,exist_ok=True)
    cases=suite();dump(out/'suite.json',cases)
    protocol={'purpose':'Exploratory concrete example, not a held-out benchmark estimate',
              'suite':'12 original three-operation bakery word problems, fixed before examining outputs',
              'selection':'Inspect all 12 results; select a before-wrong/after-correct case with interpretable arithmetic change; report complete screening results',
              'generation':{'do_sample':False,'max_new_tokens':220,'thinking':False},
              'comparison':'Identical encoded prompt and identical teacher-forced mathematical prefixes',
              'dtype':'float32 model forward; float64 log-softmax',
              'attention':'sdpa',
              'architecture_compatibility':'Use original Qwen3-0.6B architecture config for both, preserving rope_theta=1000000. The RL checkpoint was saved by a newer Transformers using rope_parameters.',
              'probability':'Full vocabulary at temperature 1, no top-k/top-p restriction',
              'interpretation':'Products of number-plus-newline probabilities describe a controlled clamped-format generation protocol, not unrestricted word-problem success probability',
              'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    dump(out/'protocol.json',protocol)
    return cases


def load(label,threads=6):
    torch.set_num_threads(threads)
    conf=AutoConfig.from_pretrained(MODEL_DIRS['before'],local_files_only=True)
    assert conf.rope_theta==1000000
    conf.use_cache=True
    model=AutoModelForCausalLM.from_pretrained(MODEL_DIRS[label],config=conf,
                    local_files_only=True,torch_dtype=torch.float32,
                    low_cpu_mem_usage=True,attn_implementation='sdpa').eval()
    model.requires_grad_(False)
    # The RL tokenizer config uses a newer serialization of extra_special_tokens.
    # Its vocabulary is identical; use the original tokenizer with the published
    # RL chat template, and check rendered IDs against the original nonthinking mode.
    tok=AutoTokenizer.from_pretrained(MODEL_DIRS['before'],local_files_only=True)
    probe=[{'role':'user','content':'Compute 2 + 3.'}]
    raw_base=tok.apply_chat_template(probe,tokenize=False,add_generation_prompt=True,enable_thinking=False)
    tok.chat_template=(MODEL_DIRS['after']/'chat_template.jinja').read_text()
    raw=tok.apply_chat_template(probe,tokenize=False,add_generation_prompt=True)
    assert raw==raw_base, 'Chat templates differ even with thinking disabled'
    assert '<think>\n\n</think>' in raw
    return model,tok


def rendered(tok,user):
    return tok.apply_chat_template([{'role':'user','content':user}],tokenize=False,add_generation_prompt=True)


@torch.inference_mode()
def canonical_scores(model,tok,case):
    prompt=rendered(tok,case['user_prompt']);whole=prompt+case['canonical_completion']
    enc=tok(whole,add_special_tokens=False,return_offsets_mapping=True,return_tensors='pt')
    offsets=enc.pop('offset_mapping')[0].tolist();ids=enc['input_ids'][0].tolist()
    positions=[];groups=[]
    for span in case['number_spans']:
        start=len(prompt)+span['start'];end=len(prompt)+span['end']+1
        assert whole[start:end]==str(span['number'])+'\n'
        inds=[i for i,(a,b) in enumerate(offsets) if a<end and b>start]
        assert inds and all(a>=start and b<=end for a,b in (offsets[i] for i in inds)), 'Numeric span crosses token boundary'
        groups.append((span,inds));positions.extend(inds)
    hidden=model.model(**enc,use_cache=False).last_hidden_state[0]
    logits=model.lm_head(hidden[torch.tensor([i-1 for i in positions])]).double()
    logp=logits.log_softmax(-1)
    rows={}
    digit_ids=[tok.encode(str(i),add_special_tokens=False) for i in range(10)]
    assert all(len(v)==1 for v in digit_ids)
    digit_ids=[v[0] for v in digit_ids]
    for row,i in enumerate(positions):
        vals,inds=logp[row].topk(6)
        rows[i]={'position':i,'token_id':ids[i],'token':tok.decode([ids[i]]),
                 'prefix':tok.decode(ids[:i]),'logit':float(logits[row,ids[i]]),
                 'log_probability':float(logp[row,ids[i]]),'probability':float(logp[row,ids[i]].exp()),
                 'digits':[{'token':str(d),'id':di,'logit':float(logits[row,di]),'probability':float(logp[row,di].exp())}
                           for d,di in enumerate(digit_ids)],
                 'top':[{'token':tok.decode([int(ix)]),'id':int(ix),'logit':float(logits[row,ix]),'probability':float(v.exp())}
                        for ix,v in zip(inds,vals)]}
    result=[]
    for span,inds in groups:
        lp=sum(rows[i]['log_probability'] for i in inds)
        result.append({'operation':span['name'],'correct_number':span['number'],'scored_text':str(span['number'])+'\n',
                       'log_probability_of_number':lp,'probability_of_number':math.exp(lp),
                       'tokens':[rows[i] for i in inds]})
    return {'prompt_ids':tok.encode(prompt,add_special_tokens=False),'steps':result,
            'controlled_joint_probability':math.exp(sum(x['log_probability_of_number'] for x in result))}


def parse_answer(text):
    m=re.findall(r'ANSWER:\s*\$?\s*(-?[\d,]+(?:\.\d+)?)',text,re.I)
    if not m:return None
    try:return float(m[-1].replace(',',''))
    except ValueError:return None


@torch.inference_mode()
def generate(model,tok,case,max_new=220):
    prompt=rendered(tok,case['user_prompt'])
    enc=tok(prompt,add_special_tokens=False,return_tensors='pt')
    start=time.monotonic()
    result=model.generate(**enc,do_sample=False,max_new_tokens=max_new,
                          use_cache=True,pad_token_id=tok.pad_token_id,
                          eos_token_id=tok.eos_token_id)
    seq=result[0,enc['input_ids'].shape[1]:].tolist()
    text=tok.decode(seq,skip_special_tokens=True)
    answer=parse_answer(text)
    return {'text':text,'token_ids':seq,'tokens':len(seq),
            'eos':bool(seq and seq[-1]==tok.eos_token_id),'parsed_answer':answer,
            'correct':None if answer is None else answer==case['values']['answer'],
            'seconds':time.monotonic()-start}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--label',choices=['prepare','before','after'],required=True)
    ap.add_argument('--out',type=Path,default=ROOT/'results')
    ap.add_argument('--threads',type=int,default=6)
    ap.add_argument('--start',type=int,default=0)
    ap.add_argument('--limit',type=int,default=12)
    ap.add_argument('--mode',choices=['both','scores','generation'],default='both')
    args=ap.parse_args()
    if args.label=='prepare':
        prepare(args.out);print('Frozen 12-case suite and protocol');return
    torch.set_num_interop_threads(1)
    cases=json.loads((args.out/'suite.json').read_text())
    model,tok=load(args.label,args.threads)
    print(json.dumps({'event':'loaded','label':args.label,'parameters':sum(p.numel() for p in model.parameters()),'rope_theta':model.config.rope_theta}),flush=True)
    dest=args.out/f'{args.label}_{args.mode}.jsonl'
    with dest.open('a') as f:
        for case in cases[args.start:args.start+args.limit]:
            result={'case_id':case['id'],'label':args.label,'question':case['question'],'gold':case['values']['answer']}
            if args.mode in ['both','scores']:result['scores']=canonical_scores(model,tok,case)
            if args.mode in ['both','generation']:result['generation']=generate(model,tok,case)
            f.write(json.dumps(result,ensure_ascii=False)+'\n');f.flush()
            brief={'label':args.label,'case':case['id'],'gold':case['values']['answer']}
            if 'scores' in result:brief['step_probabilities']=[q['probability_of_number'] for q in result['scores']['steps']]
            if 'generation' in result:brief.update(result['generation'])
            brief.pop('token_ids',None)
            print(json.dumps(brief,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
