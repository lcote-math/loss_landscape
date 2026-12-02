#!/usr/bin/env python3
"""Execute the frozen random-parameter perturbation experiment on raw Qwen3."""
import gc
import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from inspect_base import load_model, MODEL
EOS=151643
CHUNK=1048576


def dump(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    tmp.replace(path)


def progress(event,**kw):
    r={'utc':datetime.now(timezone.utc).isoformat(),'event':event,**kw}
    dump(HERE/'progress.json',r)
    with (HERE/'progress.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
    print(json.dumps(r),flush=True)


def l2sq(t):
    f=t.reshape(-1);parts=[]
    for k in range(0,f.numel(),CHUNK):
        z=f[k:k+CHUNK].double();parts.append(float(torch.dot(z,z)))
    return math.fsum(parts)


def token_item(tok,idx,z,lp):
    return {'id':int(idx),'token':tok.decode([int(idx)]),'logit':float(z[idx]),
            'log_probability':float(lp[idx]),'probability':float(lp[idx].exp())}


@torch.inference_mode()
def first_logits(model,tok,prompts):
    enc=tok([p['text'] for p in prompts],add_special_tokens=False,return_tensors='pt',padding=True)
    pos=enc['attention_mask'].long().cumsum(-1)-1
    pos.masked_fill_(enc['attention_mask']==0,1)
    h=model.model(**enc,position_ids=pos,use_cache=False).last_hidden_state[:,-1]
    return model.lm_head(h).double()


def initial_rows(tok,prompts,logits,baseline=None):
    lp=logits.log_softmax(-1)
    rows=[]
    for i,prompt in enumerate(prompts):
        z=logits[i];l=lp[i];top=z.topk(5).indices.tolist()
        r={'prompt_id':prompt['id'],'prompt':prompt['text'],
           'top5':[token_item(tok,j,z,l) for j in top],
           'top1_id':top[0],'top1_top2_logit_margin':float(z[top[0]]-z[top[1]])}
        if baseline is not None:
            bz=baseline[i];bl=bz.log_softmax(-1);bp=bl.exp();q=l.exp()
            btop=bz.topk(5).indices.tolist()
            r.update({'baseline_top5_scored_here':[token_item(tok,j,z,l) for j in btop],
             'baseline_top1_id':btop[0],
             'top1_changed':top[0]!=btop[0],
             'top5_overlap_count':len(set(top)&set(btop)),
             'total_variation':float(.5*(bp-q).abs().sum()),
             'forward_kl':float((bp*(bl-l)).sum()),
             'max_absolute_change_baseline_top5_probability':float((bp[btop]-q[btop]).abs().max()),
             'baseline_top5_probability_changes':[{'id':j,'token':tok.decode([j]),'before':float(bp[j]),'after':float(q[j]),'difference':float(q[j]-bp[j])} for j in btop]})
        assert abs(float(l.exp().sum())-1)<1e-10
        rows.append(r)
    return rows


@torch.inference_mode()
def generate_batch(model,tok,prompts,mode,seed,maximum,condition):
    assert mode in ['greedy','sample']
    enc=tok([p['text'] for p in prompts],add_special_tokens=False,return_tensors='pt',padding=True)
    ids=enc['input_ids'];mask=enc['attention_mask']
    pos=mask.long().cumsum(-1)-1;pos.masked_fill_(mask==0,1)
    active=torch.ones(len(prompts),dtype=torch.bool)
    output=[[] for _ in prompts]
    rng=torch.Generator(device='cpu').manual_seed(seed) if mode=='sample' else None
    past=None;started=time.monotonic()
    for step in range(maximum):
        r=model.model(input_ids=ids,attention_mask=mask,position_ids=pos,
                      past_key_values=past,use_cache=True)
        past=r.past_key_values
        logits=model.lm_head(r.last_hidden_state[:,-1])
        if mode=='greedy':chosen=logits.argmax(-1)
        else:
            # A fixed5xV draw is made even for finished rows. The reset generator
            # therefore indexes the same noise by prompt,row,step,vocabulary.
            noise=torch.empty_like(logits).exponential_(1,generator=rng).log_().neg_()
            chosen=(logits+noise).argmax(-1)
            del noise
        for i in range(len(prompts)):
            if active[i]:output[i].append(int(chosen[i]))
        active &= chosen.ne(EOS)
        del r,logits
        if not active.any():break
        ids=torch.where(active,chosen,torch.full_like(chosen,EOS))[:,None]
        mask=torch.cat([mask,torch.ones((len(prompts),1),dtype=mask.dtype)],-1)
        pos=mask.sum(-1,keepdim=True)-1
    elapsed=time.monotonic()-started
    rows=[]
    for prompt,seq in zip(prompts,output):
        text=tok.decode(seq,skip_special_tokens=True)
        rows.append({'condition':condition,'prompt_id':prompt['id'],'prompt':prompt['text'],
          'mode':mode,'sampling_seed':seed if mode=='sample' else None,
          'prompt_token_ids':tok.encode(prompt['text'],add_special_tokens=False),
          'generated_token_ids':seq,'text':text,'new_tokens':len(seq),
          'eos':bool(seq and seq[-1]==EOS),'max_new_tokens':maximum,
          'whitespace_words':len(text.split()),'batch_seconds':elapsed})
    del past
    gc.collect()
    return rows


@torch.inference_mode()
def reference_hidden(model,trace):
    prompt=trace['prompt_token_ids'];target=trace['generated_token_ids']
    seq=prompt+target[:-1]
    enc=torch.tensor([seq],dtype=torch.long)
    h=model.model(input_ids=enc,attention_mask=torch.ones_like(enc),use_cache=False).last_hidden_state[0]
    return h,torch.arange(len(prompt)-1,len(prompt)+len(target)-1),torch.tensor(target,dtype=torch.long)


@torch.inference_mode()
def cache_baseline(model,traces):
    cache=HERE/'cache';cache.mkdir(exist_ok=True)
    checks=[]
    for ti,trace in enumerate(traces):
        h,positions,targets=reference_hidden(model,trace)
        path=cache/f'reference_{ti:02d}.npy'
        mm=np.lib.format.open_memmap(path,mode='w+',dtype=np.float32,shape=(len(targets),model.config.vocab_size))
        greedy=[]
        for k in range(0,len(targets),16):
            z=model.lm_head(h[positions[k:k+16]])
            mm[k:k+len(z)]=z.numpy();greedy.extend(z.argmax(-1).tolist())
            del z
        mm.flush();del mm,h
        trace['reference_cache_file']=path.name
        if trace['mode']=='greedy':
            mismatches=[i for i,(a,b) in enumerate(zip(greedy,targets.tolist())) if a!=b]
            checks.append({'prompt_id':trace['prompt_id'],'cached_generation_vs_teacher_forcing_argmax_mismatches':mismatches})
            assert not mismatches,checks[-1]
    dump(HERE/'baseline_reference_checks.json',checks)
    return traces


def first_difference(a,b):
    for i,(x,y) in enumerate(zip(a,b)):
        if x!=y:return i
    return None if len(a)==len(b) else min(len(a),len(b))


@torch.inference_mode()
def score_references(model,tok,traces,actual_generations,condition):
    allrows=[]
    actual={(q['mode'],q['sampling_seed'],q['prompt_id']):q for q in actual_generations}
    for ti,trace in enumerate(traces):
        h,positions,targets=reference_hidden(model,trace)
        mm=np.load(HERE/'cache'/trace['reference_cache_file'],mmap_mode='r')
        rows=[]
        for start in range(0,len(targets),16):
            z=model.lm_head(h[positions[start:start+16]]).double()
            b=torch.from_numpy(np.array(mm[start:start+len(z)],copy=True)).double()
            lp=z.log_softmax(-1);bl=b.log_softmax(-1);p=bl.exp();q=lp.exp()
            tv=.5*(p-q).abs().sum(-1);kl=(p*(bl-lp)).sum(-1)
            assert float(kl.min())>-1e-10
            assert float((q.sum(-1)-1).abs().max())<1e-10
            top2=z.topk(2,-1);btop2=b.topk(2,-1)
            for j in range(len(z)):
                tid=int(targets[start+j]);at=start+j
                row={'index':at,'recorded_token_id':tid,'recorded_token':tok.decode([tid]),
                     'total_variation':float(tv[j]),'forward_kl':max(0.,float(kl[j])),
                     'baseline_argmax_id':int(btop2.indices[j,0]),'perturbed_argmax_id':int(top2.indices[j,0]),
                     'baseline_top1_top2_logit_margin':float(btop2.values[j,0]-btop2.values[j,1]),
                     'perturbed_top1_top2_logit_margin':float(top2.values[j,0]-top2.values[j,1]),
                     'baseline_recorded_token_logprob':float(bl[j,tid]),
                     'perturbed_recorded_token_logprob':float(lp[j,tid]),
                     'perturbed_logit_of_baseline_argmax':float(z[j,int(btop2.indices[j,0])]),
                     'baseline_logit_of_perturbed_argmax':float(b[j,int(top2.indices[j,0])])}
                rows.append(row)
            del z,b,lp,bl,p,q,tv,kl,top2,btop2
        flags=[r['index'] for r in rows if r['perturbed_argmax_id']!=r['recorded_token_id']]
        totals={str(H):math.fsum(r['forward_kl'] for r in rows[:H]) for H in [1,20,50,128]}
        match=actual[(trace['mode'],trace['sampling_seed'],trace['prompt_id'])]
        divergence=first_difference(trace['generated_token_ids'],match['generated_token_ids'])
        rec={'condition':condition,'reference_index':ti,'prompt_id':trace['prompt_id'],
          'mode':trace['mode'],'sampling_seed':trace['sampling_seed'],
          'reference_tokens':len(rows),'reference_eos':trace['eos'],
          'reference_path_kl_sums':totals,
          'mean_conditional_tv':float(np.mean([r['total_variation'] for r in rows])),
          'max_conditional_tv':max(r['total_variation'] for r in rows),
          'actual_first_divergent_token_index':divergence,
          'first_reference_argmax_not_recorded_token':flags[0] if flags else None,
          'positions':rows}
        if trace['mode']=='greedy':
            predicted=flags[0] if flags else None
            rec['greedy_first_divergence_check_passed']=predicted==divergence
            assert predicted==divergence,{'condition':condition,'prompt':trace['prompt_id'],'predicted':predicted,'actual':divergence}
            if divergence is not None:
                rec['first_divergence_details']=rows[divergence]
                rec['common_generated_prefix']=tok.decode(trace['generated_token_ids'][:divergence],skip_special_tokens=True)
                rec['baseline_next_token']=tok.decode([trace['generated_token_ids'][divergence]])
                rec['perturbed_next_token']=tok.decode([match['generated_token_ids'][divergence]])
        allrows.append(rec)
        dump(HERE/condition/'reference_diagnostics.json',allrows)
        del h,mm
    return allrows


@torch.inference_mode()
def apply_noise(model,bf,noise,scale,base_norm):
    offset=0;parts=[];source_aliases=[];largest=0.
    for name,p in model.named_parameters():
        old=bf.get_tensor(name)
        if p.data_ptr()==old.data_ptr():source_aliases.append(name)
        n=p.numel();g=noise[offset:offset+n].view_as(p)
        p.copy_(old).add_(g,alpha=scale)
        fp=p.reshape(-1);fo=old.reshape(-1)
        for k in range(0,n,CHUNK):
            delta=fp[k:k+CHUNK].double()-fo[k:k+CHUNK].double()
            parts.append(float(torch.dot(delta,delta)))
            largest=max(largest,float(delta.abs().max()))
        offset+=n;del old,g
    assert offset==noise.numel();assert not source_aliases
    norm=math.sqrt(math.fsum(parts))
    assert norm/base_norm<.001
    return {'actual_delta_l2':norm,'actual_relative_l2':norm/base_norm,
      'actual_relative_l2_percent':100*norm/base_norm,'max_absolute_coordinate_change':largest,
      'source_storage_aliases':source_aliases}


@torch.inference_mode()
def main():
    HERE.mkdir(exist_ok=True)
    torch.set_num_interop_threads(1)
    spec=json.loads((ROOT/'experiment_protocol.json').read_text())
    norm=json.loads((ROOT/'base_model_norm_audit.json').read_text())
    base_norm=norm['global_l2'];nparam=norm['unique_parameters']
    prompts=spec['prompts_fixed_before_evaluation']
    seeds=spec['decoding']['sampling_seeds'];maximum=spec['decoding']['max_new_tokens']
    frozen={'protocol':spec,'protocol_sha256':hashlib.sha256((ROOT/'experiment_protocol.json').read_bytes()).hexdigest(),
      'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
      'created_at_utc':datetime.now(timezone.utc).isoformat(),
      'sampling_implementation':'Full-vocabulary Gumbel-max from shared iid exponential draws; noise arrays have fixed5xVshape at every step including finished rows.',
      'baseline_logit_cache':'Scratch-only FP32 arrays from teacher-forced full reference traces; excluded from deliverables.',
      'cpu_threads':6,'torch':torch.__version__}
    dump(HERE/'execution_protocol.json',frozen)
    model,tok=load_model(6)
    progress('loaded',parameters=sum(p.numel() for p in model.parameters()))
    bz=first_logits(model,tok,prompts)
    dump(HERE/'baseline'/'initial.json',initial_rows(tok,prompts,bz))
    np.save(HERE/'baseline'/'initial_logits.npy',bz.float().numpy())
    baseline=[]
    for mode,seed in [('greedy',0)]+[('sample',s) for s in seeds]:
        rr=generate_batch(model,tok,prompts,mode,seed,maximum,'baseline')
        baseline.extend(rr);dump(HERE/'baseline'/'generations.json',baseline)
        progress('baseline_generation',mode=mode,seed=seed,seconds=rr[0]['batch_seconds'],tokens=[r['new_tokens'] for r in rr])
    repeat=generate_batch(model,tok,prompts,'sample',seeds[0],maximum,'baseline_repeat')
    original=[r for r in baseline if r['mode']=='sample' and r['sampling_seed']==seeds[0]]
    same=[a['generated_token_ids']==b['generated_token_ids'] for a,b in zip(original,repeat)]
    dump(HERE/'baseline_coupling_control.json',{'all_five_exactly_identical':all(same),'per_prompt':same,'repeat_generations':repeat})
    assert all(same)
    baseline=cache_baseline(model,baseline)
    dump(HERE/'baseline'/'generations.json',baseline)
    progress('baseline_complete',coupling_control=all(same),reference_traces=len(baseline))
    summary=[]
    with safe_open(str(MODEL/'model.safetensors'),framework='pt',device='cpu') as bf:
      for di,seed in enumerate(spec['perturbations']['direction_seeds'],1):
        condition=f'direction_{di:02d}';start=time.monotonic()
        rng=torch.Generator(device='cpu').manual_seed(seed)
        noise=torch.randn(nparam,generator=rng,dtype=torch.float32)
        noise_norm=math.sqrt(l2sq(noise))
        audits=[]
        for eps,label in [(spec['perturbations']['secondary_relative_radius'],'low'),
                          (spec['perturbations']['primary_relative_radius'],'high')]:
            scale=eps*base_norm/noise_norm
            audit=apply_noise(model,bf,noise,scale,base_norm)
            audit.update({'direction_seed':seed,'condition':condition,'radius_label':label,
                          'target_relative_radius':eps,'gaussian_l2':noise_norm,'gaussian_scale':scale})
            audits.append(audit);dump(HERE/condition/'norm_audit.json',audits)
            z=first_logits(model,tok,prompts)
            ir=initial_rows(tok,prompts,z,bz)
            dump(HERE/condition/f'initial_{label}.json',ir)
            progress('initial_probes',condition=condition,radius=eps,actual_radius=audit['actual_relative_l2'],
              max_initial_tv=max(r['total_variation'] for r in ir),top1_flips=sum(r['top1_changed'] for r in ir))
        del noise;gc.collect()
        generated=[]
        for mode,ss in [('greedy',0)]+[('sample',s) for s in seeds]:
            rr=generate_batch(model,tok,prompts,mode,ss,maximum,condition)
            generated.extend(rr);dump(HERE/condition/'generations.json',generated)
            progress('perturbed_generation',condition=condition,mode=mode,seed=ss,seconds=rr[0]['batch_seconds'])
        diagnostics=score_references(model,tok,baseline,generated,condition)
        sm={'condition':condition,'direction_seed':seed,'actual_relative_radius':audits[-1]['actual_relative_l2'],
            'initial_max_tv':max(r['total_variation'] for r in ir),
            'initial_mean_tv':float(np.mean([r['total_variation'] for r in ir])),
            'greedy_first_divergences':{r['prompt_id']:r['actual_first_divergent_token_index'] for r in diagnostics if r['mode']=='greedy'},
            'sample_first_divergences':[{'prompt_id':r['prompt_id'],'seed':r['sampling_seed'],'index':r['actual_first_divergent_token_index']} for r in diagnostics if r['mode']=='sample'],
            'mc_trajectory_kl_mean_over_10_sampled_traces':{str(H):float(np.mean([r['reference_path_kl_sums'][str(H)] for r in diagnostics if r['mode']=='sample'])) for H in [1,20,50,128]},
            'seconds':time.monotonic()-start}
        summary.append(sm);dump(HERE/'condition_summary.json',summary)
        progress('condition_complete',**sm)
    progress('finished',conditions=len(summary),primary_generations=15*(1+len(summary)))


if __name__=='__main__':main()
