"""Reproducible, paired random-initialization ball-constrained pretraining.

Run with ordinary CPU PyTorch, or supply --device cuda for a later GPU study.
All accepted iterates are projected and audited before the next forward pass.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from model import Config, TinyTransformer
from projector import ParameterBall
from evaluation import load_splits, evaluation_windows

ROOT=Path(__file__).resolve().parent

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024**2),b''):h.update(b)
    return h.hexdigest()

def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)

def norm_groups(model,ball):
    sums={'normalization':0.,'embeddings':0.,'attention':0.,'mlp':0.}
    for name,n in zip(ball.names,ball.initial_tensor_norms):
        if 'norm' in name or '.ln_' in name:group='normalization'
        elif 'embedding' in name:group='embeddings'
        elif '.attn.' in name:group='attention'
        else:group='mlp'
        sums[group]+=n*n
    return {'squared_norm':sums,'fraction':{k:v/ball.initial_norm**2 for k,v in sums.items()}}

@torch.no_grad()
def evaluate(model,window,device,batch_size=16):
    model.eval()
    x,y,_=window
    losses=[]
    for k in range(0,len(x),batch_size):
        xx=torch.as_tensor(x[k:k+batch_size],dtype=torch.long,device=device)
        yy=torch.as_tensor(y[k:k+batch_size],dtype=torch.long,device=device)
        logits=model(xx)
        loss=F.cross_entropy(logits.reshape(-1,256),yy.reshape(-1),reduction='none').reshape(len(xx),-1)
        losses.extend(loss.double().mean(-1).cpu().tolist())
    model.train()
    return {'loss':float(np.mean(losses)),'bits_per_byte':float(np.mean(losses)/math.log(2)),
            'positions':int(x.size),'context_losses':losses}

def run(args):
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    device=torch.device(args.device)
    seed_all(args.seed)
    cfg=Config(width=args.width,depth=args.depth,heads=args.heads,context_length=args.context)
    model=TinyTransformer(cfg).to(device)
    ball=ParameterBall(model,args.epsilon,args.mode,audit_interval=1)
    if args.run_id:
        run_id=args.run_id
    else:
        e='free' if args.mode=='none' else f'{args.epsilon:g}'
        run_id=f'w{args.width}_s{args.seed}_{args.mode}_e{e}_lr{args.lr:g}_n{args.steps}'
    out=args.output_dir/run_id
    out.mkdir(parents=True,exist_ok=True)
    if (out/'result.json').exists() and not args.overwrite:
        print(json.dumps({'status':'already_completed','path':str(out)}),flush=True);return
    config={'run_id':run_id,'architecture':asdict(cfg),'parameter_count':ball.parameter_count,
            'initial_norm':ball.initial_norm,'initial_norm_groups':norm_groups(model,ball),
            'initial_tensor_norms':dict(zip(ball.names,ball.initial_tensor_norms)),
            'mode':args.mode,'epsilon':args.epsilon,'seed':args.seed,'data_seed':args.data_seed+args.seed,
            'steps':args.steps,'batch_size':args.batch_size,'tokens_per_step':args.batch_size*args.context,
            'training_bytes':args.steps*args.batch_size*args.context,'learning_rate':args.lr,
            'schedule':'linear warmup then cosine to0.1*peak','warmup_steps':args.warmup,
            'optimizer':'AdamW','betas':[.9,.95],'adam_epsilon':1e-8,'weight_decay':0.,
            'gradient_clip':1.,'dropout':0.,'device':str(device),'threads':args.threads,
            'torch':torch.__version__,'numpy':np.__version__,'exact_audit_every_step':True,
            'rounding_guard':ball.rounding_guard,'selection_role':args.role,
            'source_sha256':{name:sha256(ROOT/name) for name in ['train.py','model.py','projector.py','evaluation.py']}}
    (out/'config.json').write_text(json.dumps(config,indent=2))
    splits=load_splits(args.data_dir)
    windows=evaluation_windows(splits,context_length=args.context)
    train=torch.as_tensor(splits['train'].astype(np.int64),device=device)
    rng=torch.Generator(device='cpu');rng.manual_seed(config['data_seed'])
    time_axis=torch.arange(args.context,device=device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,betas=(.9,.95),eps=1e-8,weight_decay=0.,foreach=True)
    initial={split:evaluate(model,windows[split],device) for split in (['train','valid'] if args.role=='calibration' else ['train','valid','test'])}
    (out/'initial.json').write_text(json.dumps(initial,indent=2))
    print(json.dumps({'event':'start','run':run_id,'params':ball.parameter_count,'norm':ball.initial_norm,'initial_valid':initial['valid']['loss']}),flush=True)
    history=[];audit_rows=[];loss_sum=0.;grad_sum=0.;projected_steps=0;peak_raw=0.;start=time.time()
    for step in range(1,args.steps+1):
        if step<=args.warmup:mult=step/max(1,args.warmup)
        else:
            phase=(step-args.warmup)/max(1,args.steps-args.warmup)
            mult=.1+.9*.5*(1+math.cos(math.pi*phase))
        lr=args.lr*mult
        for group in optimizer.param_groups:group['lr']=lr
        offsets=torch.randint(0,len(train)-args.context,(args.batch_size,),generator=rng).to(device)
        ix=offsets[:,None]+time_axis[None,:]
        x=train[ix];y=train[ix+1]
        optimizer.zero_grad(set_to_none=True)
        loss=model(x,y)
        if not torch.isfinite(loss):raise FloatingPointError(f'Nonfinite loss at step{step}')
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        optimizer.step()
        audit=ball.project(exact=True)
        if args.mode!='none' and audit['max_bound_ratio']>1.+1e-12:
            raise RuntimeError(f'Accepted iterate violated constraint: {audit}')
        loss_sum+=float(loss.detach());grad_sum+=float(grad)
        projected_steps+=bool(audit['projected_tensors']);peak_raw=max(peak_raw,audit['raw_relative'])
        audit_rows.append([step,audit['raw_relative'],audit['post_relative'],audit['max_tensor_relative'],
                           np.nan if audit['max_bound_ratio'] is None else audit['max_bound_ratio'],
                           audit['projected_tensors'],audit['corrections']])
        if step%args.log_every==0 or step==args.steps:
            count=args.log_every if step%args.log_every==0 else step%args.log_every
            item={'step':step,'train_batch_loss':loss_sum/count,'mean_unclipped_gradient_norm':grad_sum/count,
                  'lr':lr,'relative_displacement':audit['post_relative'],
                  'max_tensor_relative':audit['max_tensor_relative'],'bound_ratio':audit['max_bound_ratio'],
                  'elapsed_seconds':time.time()-start}
            loss_sum=0.;grad_sum=0.
            if step%args.eval_every==0 or step==args.steps:
                item['validation_loss']=evaluate(model,windows['valid'],device)['loss']
            history.append(item)
            with (out/'history.jsonl').open('a') as f:f.write(json.dumps(item)+'\n')
            if 'validation_loss' in item:print(json.dumps({'event':'progress','run':run_id,**item}),flush=True)
    elapsed=time.time()-start
    final={split:evaluate(model,windows[split],device) for split in initial}
    exact=ball.audit(detail=True)
    np.savez_compressed(out/'constraint_audits.npz',values=np.asarray(audit_rows,dtype=np.float64),
                        columns=np.asarray(['step','raw_relative','post_relative','max_tensor_relative','bound_ratio','projected_tensors','corrections']))
    if args.save_checkpoint:
        torch.save({'architecture':asdict(cfg),'model':{k:v.detach().cpu() for k,v in model.state_dict().items()},
                    'config':config,'final_audit':exact},out/'checkpoint.pt')
    result={'config':config,'initial':initial,'final':final,'final_audit':exact,
            'max_exact_bound_ratio':ball.max_exact_bound_ratio,'max_post_bound_ratio':ball.max_post_bound_ratio,
            'projected_step_fraction':projected_steps/args.steps,'max_raw_proposal_relative':peak_raw,
            'elapsed_training_seconds':elapsed,'history':history}
    (out/'result.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({'event':'complete','run':run_id,'elapsed':elapsed,'valid':final['valid']['loss'],
                      'test':final.get('test',{}).get('loss'),'relative':exact['relative'],
                      'max_tensor_relative':exact['max_tensor_relative']}),flush=True)

def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--width',type=int,default=128);p.add_argument('--depth',type=int,default=2)
    p.add_argument('--heads',type=int,default=4);p.add_argument('--context',type=int,default=128)
    p.add_argument('--seed',type=int,default=1729);p.add_argument('--data-seed',type=int,default=7000)
    p.add_argument('--mode',choices=['none','global','tensorwise'],default='none')
    p.add_argument('--epsilon',type=float);p.add_argument('--lr',type=float,default=.001)
    p.add_argument('--steps',type=int,default=500);p.add_argument('--warmup',type=int,default=25)
    p.add_argument('--batch-size',type=int,default=16);p.add_argument('--threads',type=int,default=8)
    p.add_argument('--device',default='cpu');p.add_argument('--log-every',type=int,default=25)
    p.add_argument('--eval-every',type=int,default=100);p.add_argument('--role',default='main')
    p.add_argument('--data-dir',type=Path,default=ROOT/'data');p.add_argument('--output-dir',type=Path,default=ROOT/'runs')
    p.add_argument('--run-id');p.add_argument('--save-checkpoint',action='store_true');p.add_argument('--overwrite',action='store_true')
    return p

if __name__=='__main__':run(parser().parse_args())
