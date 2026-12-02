#!/usr/bin/env python3
"""Reproduce the small constrained-pretraining-by-stage experiment.

Run from this directory after installing PyTorch and placing the three raw
WikiText files in data/{train,valid,test}.raw. See README.md.
"""
from __future__ import annotations
import argparse, copy, hashlib, json, math, random, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from model import Config, TinyTransformer

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def norm_state(state):
    return math.sqrt(sum(float((v.double()**2).sum()) for v in state.values()))

def get_state(model):
    return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}

def load_model(cfg,state):
    m=TinyTransformer(cfg); m.load_state_dict(state); return m

def make_batches(raw, seed=8729, batch_size=16, context=128):
    span=context+1
    n=len(raw)//span
    blocks=np.frombuffer(raw[:n*span],dtype=np.uint8).reshape(n,span).copy()
    blocks=torch.as_tensor(blocks.astype(np.int64))
    rng=torch.Generator(device="cpu"); rng.manual_seed(seed)
    order=torch.empty(0,dtype=torch.long); cursor=0
    def nxt():
        nonlocal order,cursor
        if cursor>=len(order):
            order=torch.randperm(len(blocks),generator=rng); cursor=0
        ids=order[cursor:cursor+batch_size]; cursor+=batch_size
        return blocks[ids]
    return nxt,n

def eval_probe(model, raw, count, context=128, batch=16):
    span=context+1
    starts=np.linspace(0,len(raw)-span,count,dtype=np.int64)
    vals=[]
    model.eval()
    with torch.no_grad():
        for i in range(0,count,batch):
            ss=starts[i:i+batch]
            b=np.stack([np.frombuffer(raw[s:s+span],dtype=np.uint8) for s in ss]).astype(np.int64)
            t=torch.from_numpy(b)
            logits=model(t[:,:-1])
            loss=F.cross_entropy(logits.reshape(-1,256),t[:,1:].reshape(-1),
                                 reduction="none").reshape(len(t),-1).mean(1)
            vals.extend(loss.double().tolist())
    model.train()
    return float(np.mean(vals))

def eval_full(model, raw, context=128, batch=64):
    span=context+1
    blocks=np.frombuffer(raw[:(len(raw)//span)*span],
                         dtype=np.uint8).reshape(-1,span).copy()
    total=0.0; count=0; model.eval()
    with torch.no_grad():
        for i in range(0,len(blocks),batch):
            t=torch.from_numpy(blocks[i:i+batch].astype(np.int64,copy=False))
            logits=model(t[:,:-1])
            total+=float(F.cross_entropy(logits.reshape(-1,256),t[:,1:].reshape(-1),
                                         reduction="sum").double())
            count+=len(t)*context
    model.train()
    return {"loss":total/count,"positions":count,"windows":len(blocks)}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data-dir",type=Path,default=Path("data"))
    ap.add_argument("--out",type=Path,default=Path("runs"))
    ap.add_argument("--threads",type=int,default=5)
    args=ap.parse_args()
    torch.set_num_threads(args.threads); torch.set_num_interop_threads(1)
    raw={s:(args.data_dir/f"{s}.raw").read_bytes() for s in ("train","valid","test")}
    print("DATA", {s:{"bytes":len(b),"sha256":hashlib.sha256(b).hexdigest()} for s,b in raw.items()})
    cfg=Config(width=128,depth=2,heads=4,context_length=128,vocab_size=256)
    args.out.mkdir(parents=True,exist_ok=True)
    random.seed(1729); np.random.seed(1729); torch.manual_seed(1729)
    model=TinyTransformer(cfg)
    init=get_state(model)
    nxt,nwindows=make_batches(raw["train"])
    opt=torch.optim.AdamW(model.parameters(),lr=0.003,betas=(0.9,0.95),
                          eps=1e-8,weight_decay=0.0)
    anchors={0:init}
    start=time.time()
    for step in range(1,5001):
        b=nxt(); x=b[:,:-1]; y=b[:,1:]
        opt.zero_grad(set_to_none=True); loss=model(x,y); loss.backward()
        if step<=25: lr=0.003*step/25
        elif step<=2000:
            q=(step-25)/(2000-25)
            lr=0.003*(0.1+0.9*0.5*(1+math.cos(math.pi*q)))
        else:
            q=(step-2000)/(5000-2000)
            lr=0.0003*(0.1+0.9*0.5*(1+math.cos(math.pi*q)))
        for pg in opt.param_groups: pg["lr"]=lr
        opt.step()
        if step in (500,5000):
            anchors[step]=get_state(model)
            torch.save({"architecture":cfg.__dict__,"model":anchors[step],"step":step},
                       args.out/f"anchor_{step:05d}.pt")
            print("ANCHOR",step,"valid_probe",eval_probe(model,raw["valid"],64),
                  "elapsed",time.time()-start,flush=True)
    torch.save({"architecture":cfg.__dict__,"model":init,"step":0},args.out/"anchor_00000.pt")
    # Constrained candidates. Selection is by validation probe only.
    selected={}
    fractions={0:[0.1,0.02],500:[0.1,0.02],5000:[0.1,0.02,0.005,0.01]}
    for anchor_step in (0,500,5000):
        anchor=anchors[anchor_step]; a_norm=norm_state(anchor)
        for eps in (0.001,0.003,0.01):
            candidates=[]
            for sf in fractions[anchor_step]:
                m=load_model(cfg,anchor)
                params=list(m.parameters()); moments=[torch.zeros_like(p) for p in params]
                nxt2,_=make_batches(raw["train"],seed=8729)
                radius=eps*a_norm*(1-1e-5)
                max_rel=0.0
                for step in range(1,301):
                    b=nxt2(); x=b[:,:-1]; y=b[:,1:]
                    m.zero_grad(set_to_none=True); loss=m(x,y); loss.backward()
                    with torch.no_grad():
                        for mom,p in zip(moments,params):
                            mom.mul_(0.9).add_(p.grad,alpha=0.1)
                        mn=math.sqrt(sum(float((q.double()*q.double()).sum()) for q in moments))
                        if mn:
                            sched=step/25 if step<=25 else math.sqrt(25/step)
                            step_norm=sf*eps*a_norm*sched
                            for p,mom in zip(params,moments): p.add_(mom,alpha=-step_norm/mn)
                        d2=sum(float(((p.detach().double()-anchor[n].double())**2).sum())
                               for n,p in m.named_parameters())
                        dn=math.sqrt(d2)
                        if dn>radius:
                            scale=radius/dn
                            for n,p in m.named_parameters(): p.copy_(anchor[n]+(p-anchor[n])*scale)
                        d2=sum(float(((p.detach().double()-anchor[n].double())**2).sum())
                               for n,p in m.named_parameters())
                        rel=math.sqrt(d2)/a_norm
                        if rel>eps: raise RuntimeError(f"constraint violation {rel} > {eps}")
                        max_rel=max(max_rel,rel)
                val=eval_probe(m,raw["valid"],64)
                candidates.append((val,sf,get_state(m),rel,max_rel))
                print("CANDIDATE",anchor_step,eps,sf,"valid",val,"relative",rel,flush=True)
            best=min(candidates,key=lambda q:q[0])
            selected[(anchor_step,eps)]=best
            torch.save({"architecture":cfg.__dict__,"model":best[2],
                        "anchor_step":anchor_step,"epsilon":eps,"step_fraction":best[1],
                        "validation_probe_loss":best[0],"actual_relative":best[3],
                        "max_relative":best[4]},
                       args.out/f"constrained_{anchor_step}_{eps}.pt")
    # Unrestricted AdamW continuations, with a stage-appropriate starting LR.
    unrestricted={}
    for st,lr0 in [(0,0.003),(500,0.003),(5000,3e-5)]:
        m=load_model(cfg,anchors[st])
        opt=torch.optim.AdamW(m.parameters(),lr=lr0,betas=(0.9,0.95),eps=1e-8,weight_decay=0)
        nxt2,_=make_batches(raw["train"],seed=8729)
        for step in range(1,301):
            b=nxt2(); x=b[:,:-1]; y=b[:,1:]
            opt.zero_grad(set_to_none=True); loss=m(x,y); loss.backward()
            q=(step-1)/299
            lr=lr0*(0.1+0.9*0.5*(1+math.cos(math.pi*q)))
            for pg in opt.param_groups: pg["lr"]=lr
            opt.step()
        state=get_state(m); unrestricted[st]=state
        torch.save({"architecture":cfg.__dict__,"model":state,"anchor_step":st},
                   args.out/f"unrestricted_{st}.pt")
    # Full test evaluation.
    results={}
    for st in (0,500,5000):
        m=load_model(cfg,anchors[st])
        results[f"anchor_{st}"]=eval_full(m,raw["test"])
        m=load_model(cfg,unrestricted[st])
        results[f"unrestricted_{st}"]=eval_full(m,raw["test"])
        for eps in (0.001,0.003,0.01):
            m=load_model(cfg,selected[(st,eps)][2])
            results[f"constrained_{st}_{eps}"]=eval_full(m,raw["test"])
    (args.out/"full_test_results.json").write_text(json.dumps(results,indent=2))
    print("FULL_TEST",json.dumps(results,indent=2))

if __name__=="__main__": main()
