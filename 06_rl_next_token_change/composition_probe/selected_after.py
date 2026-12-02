#!/usr/bin/env python3
"""Complete the four truncated examples and probe the selected actual prefix.

This is an exploratory follow-up. Case 06 was selected after inspecting
arithmetic errors and paired teacher-forced scores; it is not a benchmark.
"""
import json
import time
from pathlib import Path
import numpy as np
import torch
from probe import load, rendered, parse_answer

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results'


def rows(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


@torch.inference_mode()
def score(model, tok, prompt):
    enc = tok(prompt, add_special_tokens=False, return_tensors='pt')
    logits = model(**enc, use_cache=False).logits[0, -1].double()
    logp = logits.log_softmax(-1)
    np.save(RESULTS/'selected_after_logits.npy', logits.cpu().numpy())
    np.save(RESULTS/'selected_after_probabilities.npy', logp.exp().cpu().numpy())
    inds = logp.topk(12).indices.tolist()
    def item(i):
        return {'token_id':i, 'token':tok.decode([i]), 'logit':logits[i].item(),
                'probability':logp[i].exp().item(), 'log_probability':logp[i].item()}
    digit_ids = [tok.encode(str(i), add_special_tokens=False) for i in range(10)]
    assert all(len(x) == 1 for x in digit_ids)
    return {'prompt':prompt, 'prompt_token_ids':enc['input_ids'][0].tolist(),
            'top': [item(i) for i in inds],
            'digits': [item(x[0]) for x in digit_ids]}


@torch.inference_mode()
def continue_ids(model, tok, ids, max_new):
    enc = torch.tensor([ids], dtype=torch.long)
    start = time.monotonic()
    out = model.generate(input_ids=enc, attention_mask=torch.ones_like(enc),
                         do_sample=False, max_new_tokens=max_new, use_cache=True,
                         temperature=1, top_p=1, top_k=0,
                         eos_token_id=[151645,151643], pad_token_id=tok.pad_token_id)
    seq = out[0, len(ids):].tolist()
    return {'token_ids':seq, 'text':tok.decode(seq, skip_special_tokens=True),
            'eos':bool(seq and seq[-1] in [151645,151643]),
            'tokens':len(seq), 'seconds':time.monotonic()-start}


def main():
    torch.set_num_interop_threads(1)
    model,tok = load('after', 6)
    cases = {x['id']:x for x in json.loads((RESULTS/'hard_suite.json').read_text())}
    case = cases['hard_bakery_06']
    original = next(x for x in rows(RESULTS/'hard_before_generation.jsonl')
                    if x['case_id'] == case['id'])
    assistant_prefix = original['generation']['text'].split('28,984',1)[0] + '2'
    assert assistant_prefix.endswith('428 \\times 68 = 2')
    prompt = rendered(tok, case['user_prompt']) + assistant_prefix
    result = {'label':'after', 'case_id':case['id'], 'gold':1450,
              'actual_before_prefix':score(model,tok,prompt)}
    (RESULTS/'selected_after_probe.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'event':'prefix_scored','digits':result['actual_before_prefix']['digits']}),flush=True)
    continued = continue_ids(model,tok,result['actual_before_prefix']['prompt_token_ids'],300)
    result['same_prefix_continuation'] = continued
    result['same_prefix_full_assistant'] = assistant_prefix + continued['text']
    (RESULTS/'selected_after_probe.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'event':'same_prefix_continued','result':continued}),flush=True)

    # Finish each previously truncated natural generation using its exact token IDs.
    # Keep these separately from the subsequently verified unbatched full run.
    with (RESULTS/'hard_after_completed.jsonl').open('w') as f:
        initial = rows(RESULTS/'after_generation.jsonl')
        for r in initial:
            if not r['case_id'].startswith('hard_'):
                continue
            case_r = cases[r['case_id']]
            pids = tok.encode(rendered(tok,case_r['user_prompt']),add_special_tokens=False)
            old = r['generation']
            assert not old['eos']
            more = continue_ids(model,tok,pids+old['token_ids'],400)
            seq = old['token_ids']+more['token_ids']
            text = tok.decode(seq,skip_special_tokens=True)
            answer = parse_answer(text.replace('**','').replace('<','').replace('>',''))
            new = {'case_id':r['case_id'],'label':'after','gold':r['gold'],
                   'user_prompt':r['user_prompt'],
                   'generation':{'text':text,'token_ids':seq,'tokens':len(seq),
                     'eos':more['eos'],'parsed_answer':answer,
                     'correct':None if answer is None else answer==r['gold'],
                     'continuation_seconds':more['seconds'],
                     'method':'400-token batch output followed by exact-prefix continuation'}}
            f.write(json.dumps(new)+'\n');f.flush()
            print(json.dumps({'event':'completed','case_id':r['case_id'],
                 'answer':answer,'eos':more['eos'],'tokens':len(seq),'tail':text[-250:]}),flush=True)

    # Independent from the old batch: regenerate the selected natural answer,
    # with a sufficiently long common decoding budget and no left padding.
    natural = continue_ids(model,tok,tok.encode(rendered(tok,case['user_prompt']),add_special_tokens=False),800)
    natural['parsed_answer'] = parse_answer(natural['text'].replace('**','').replace('<','').replace('>',''))
    natural['correct'] = natural['parsed_answer'] == case['values']['answer']
    result['unbatched_natural_generation'] = natural
    result['user_prompt'] = case['user_prompt']
    result['method'] = {'dtype':'float32','temperature_for_probabilities':1,
                       'generation':'greedy; no top-k or top-p restriction',
                       'selection':'Exploratory: selected among 24 arithmetic prompts',
                       'max_new_tokens':800}
    (RESULTS/'selected_after_probe.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'event':'unbatched_verified','generation':natural}),flush=True)


if __name__ == '__main__':
    main()
