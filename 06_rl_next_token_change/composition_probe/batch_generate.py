#!/usr/bin/env python3
"""Generate short solutions in batches; retain the exact prompts and token IDs."""
import argparse,json,time
from pathlib import Path
import torch
from probe import load,rendered,parse_answer

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--label',required=True,choices=['before','after'])
    ap.add_argument('--suite',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--threads',type=int,default=6)
    ap.add_argument('--batch-size',type=int,default=4)
    ap.add_argument('--max-new',type=int,default=220)
    ap.add_argument('--ids',default='')
    args=ap.parse_args();torch.set_num_interop_threads(1)
    cases=json.loads(args.suite.read_text())
    if args.ids:cases=[x for x in cases if x['id'] in args.ids.split(',')]
    model,tok=load(args.label,args.threads);tok.padding_side='left'
    args.out.parent.mkdir(parents=True,exist_ok=True)
    print(json.dumps({'event':'loaded','label':args.label,'n_cases':len(cases)}),flush=True)
    with args.out.open('w') as f,torch.inference_mode():
        for i in range(0,len(cases),args.batch_size):
            batch=cases[i:i+args.batch_size]
            texts=[rendered(tok,x['user_prompt']) for x in batch]
            enc=tok(texts,add_special_tokens=False,return_tensors='pt',padding=True)
            start=time.monotonic()
            outputs=model.generate(**enc,do_sample=False,max_new_tokens=args.max_new,
                                   temperature=1,top_p=1,top_k=0,use_cache=True,
                                   pad_token_id=tok.pad_token_id,eos_token_id=[151645,151643])
            elapsed=time.monotonic()-start
            for case,output in zip(batch,outputs):
                seq=output[enc['input_ids'].shape[1]:].tolist()
                eos=next((k for k,t in enumerate(seq) if t in [151645,151643]),None)
                if eos is not None:seq=seq[:eos+1]
                text=tok.decode(seq,skip_special_tokens=True)
                clean=text.replace('**','').replace('<','').replace('>','')
                answer=parse_answer(clean)
                gold=case['values']['answer']
                r={'case_id':case['id'],'label':args.label,'question':case['question'],
                   'user_prompt':case['user_prompt'],'gold':gold,
                   'generation':{'text':text,'token_ids':seq,'tokens':len(seq),'eos':eos is not None,
                                 'parsed_answer':answer,'correct':None if answer is None else answer==gold,
                                 'batch_seconds':elapsed,'batch_size':len(batch)}}
                f.write(json.dumps(r,ensure_ascii=False)+'\n');f.flush()
                print(json.dumps({k:v for k,v in r.items() if k not in ['user_prompt']},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
