#!/usr/bin/env python3
"""Read-only arithmetic-prefix interventions on the original before-RL model."""
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from probe import ROOT, dump, load, parse_answer, rendered


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@torch.inference_mode()
def generate_batch(model,tok,items,max_new):
    tok.padding_side='left'
    enc=tok([x['rendered_context'] for x in items],add_special_tokens=False,return_tensors='pt',padding=True)
    started=time.monotonic()
    output=model.generate(**enc,do_sample=False,max_new_tokens=max_new,use_cache=True,
                          pad_token_id=tok.pad_token_id,eos_token_id=[151645,151643])
    elapsed=time.monotonic()-started
    rows=[]
    for item,tokens in zip(items,output):
        new=tokens[enc['input_ids'].shape[1]:].tolist()
        end=next((k for k,t in enumerate(new) if t in [151645,151643]),None)
        if end is not None:new=new[:end+1]
        continuation=tok.decode(new,skip_special_tokens=True)
        complete=item['assistant_prefix']+continuation
        clean=complete.replace('**','').replace('<','').replace('>','')
        answer=parse_answer(clean)
        rows.append({**item,'continuation':continuation,'full_assistant_text':complete,
                     'generated_token_ids':new,'generated_tokens':len(new),'eos':end is not None,
                     'parsed_answer':answer,'gold_answer':1450,'correct':answer==1450 if answer is not None else None,
                     'max_new_tokens':max_new,'batch_seconds':elapsed,'batch_size':len(items)})
    return rows


def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    out=ROOT/'results'
    source_path=out/'hard_before_generation.jsonl'
    source=next(x for x in map(json.loads,source_path.read_text().splitlines()) if x['case_id']=='hard_bakery_06')
    original=source['generation']['text']
    occurrence='428 \\times 68 = '
    start=original.index(occurrence)+len(occurrence)
    assert original[start:start+6]=='28,984'
    prefix_actual=original[:start]+'2'
    prefix_full_patch=original[:start]+'29,104'
    prefix_digit_patch=original[:start]+'29'
    protocol={'recorded_at_utc':datetime.now(timezone.utc).isoformat(),
              'case_id':source['case_id'],'source_generation_sha256':sha(source_path),
              'script_sha256':sha(__file__),'checkpoint':'Unmodified before-RL checkpoint, loaded by probe.load',
              'experiment':'Compare exact actual generated prefix, then intervene only in the first multiplication result; freeze all model weights.',
              'measurement':'Full-vocabulary next-token logits and float64 probabilities at actual prefix ending in = 2.',
              'continuations':[{'name':'original_prefix','assistant_prefix':prefix_actual,'max_new_tokens':250},
                               {'name':'replace_full_product','assistant_prefix':prefix_full_patch,'max_new_tokens':300},
                               {'name':'force_next_digit_9','assistant_prefix':prefix_digit_patch,'max_new_tokens':300}],
              'generation':{'do_sample':False,'dtype':'float32','threads':2,'end_of_sequence_ids':[151645,151643]},
              'limitation':'A successful prefix intervention establishes sensitivity to the supplied intermediate result. It does not by itself prove the RL update acts only through that result or demonstrate generalization.'}
    dump(out/'intervention_before_protocol.json',protocol)
    model,tok=load('before',2)
    prompt=rendered(tok,source['user_prompt'])
    before_ids=tok.encode(prompt,add_special_tokens=False)
    prefix_ids=tok.encode(prompt+prefix_actual,add_special_tokens=False)
    generated_prefix=prefix_ids[len(before_ids):]
    assert prefix_ids[:len(before_ids)]==before_ids
    assert generated_prefix==source['generation']['token_ids'][:len(generated_prefix)], 'Actual generated prefix tokenization mismatch'
    enc=tok(prompt+prefix_actual,add_special_tokens=False,return_tensors='pt')
    with torch.inference_mode():
        hidden=model.model(**enc,use_cache=False).last_hidden_state[0,-1]
        z=model.lm_head(hidden).double()
        lp=z.log_softmax(-1);p=lp.exp()
        vals,inds=p.topk(10)
        digits=[]
        for d in range(10):
            tid=tok.encode(str(d),add_special_tokens=False)
            assert len(tid)==1
            tid=tid[0]
            digits.append({'digit':str(d),'id':tid,'logit':float(z[tid]),'log_probability':float(lp[tid]),'probability':float(p[tid])})
        measurement={'rendered_context':prompt+prefix_actual,'context_token_ids':prefix_ids,
                     'assistant_prefix':prefix_actual,'digit_probabilities':digits,
                     'top10':[{'token':tok.decode([int(i)]),'id':int(i),'logit':float(z[i]),'probability':float(q)} for q,i in zip(vals,inds)],
                     'correct_digit':'9','original_generated_digit':'8',
                     'margin_9_minus_8':digits[9]['logit']-digits[8]['logit'],
                     'actual_prefix_ids_verified_against_saved_generation':True}
        np.save(out/'intervention_before_logits.npy',z.float().cpu().numpy())
        np.save(out/'intervention_before_probabilities.npy',p.cpu().numpy())
    dump(out/'intervention_before_next_token.json',measurement)
    print(json.dumps({'event':'measured','margin_9_minus_8':measurement['margin_9_minus_8'],
                      'digit8':digits[8],'digit9':digits[9]}),flush=True)
    original_item={'name':'original_prefix','assistant_prefix':prefix_actual,'rendered_context':prompt+prefix_actual}
    original_result=generate_batch(model,tok,[original_item],250)[0]
    original_result['same_as_original_saved_completion']=original_result['full_assistant_text']==original
    dump(out/'intervention_before_original.json',original_result)
    print(json.dumps({'event':'original_continuation','result':original_result},ensure_ascii=False),flush=True)
    patches=[{'name':'replace_full_product','assistant_prefix':prefix_full_patch,'rendered_context':prompt+prefix_full_patch},
             {'name':'force_next_digit_9','assistant_prefix':prefix_digit_patch,'rendered_context':prompt+prefix_digit_patch}]
    patched=generate_batch(model,tok,patches,300)
    result={'protocol':protocol,'user_prompt':source['user_prompt'],'question':source['question'],
            'gold_answer':1450,'next_token':measurement,'continuations':[original_result]+patched}
    dump(out/'intervention_before.json',result)
    for p0 in patched:print(json.dumps({'event':'patched_continuation','result':p0},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
