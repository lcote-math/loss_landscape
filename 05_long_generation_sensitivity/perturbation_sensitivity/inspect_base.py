#!/usr/bin/env python3
"""Audit the raw-base parameter norm and benchmark a dummy five-prompt batch."""
import json
import math
import time
from pathlib import Path
import torch
from transformers import AutoConfig,AutoModelForCausalLM,AutoTokenizer

HERE=Path(__file__).resolve().parent
MODEL=HERE.parent/'models/qwen3_06b_base'


def load_model(threads=6):
    torch.set_num_threads(threads)
    config=AutoConfig.from_pretrained(MODEL,local_files_only=True,trust_remote_code=False)
    assert config.rope_theta==1000000
    assert config.tie_word_embeddings
    model=AutoModelForCausalLM.from_pretrained(MODEL,config=config,local_files_only=True,
          trust_remote_code=False,torch_dtype=torch.float32,low_cpu_mem_usage=True,
          attn_implementation='sdpa').eval()
    model.requires_grad_(False)
    tokenizer=AutoTokenizer.from_pretrained(MODEL,local_files_only=True,trust_remote_code=False)
    tokenizer.padding_side='left'
    if tokenizer.pad_token_id is None:tokenizer.pad_token_id=151643
    assert tokenizer.eos_token_id==151643
    assert model.get_input_embeddings().weight.data_ptr()==model.get_output_embeddings().weight.data_ptr()
    return model,tokenizer


@torch.inference_mode()
def main():
    torch.set_num_interop_threads(1)
    start=time.monotonic()
    model,tok=load_model(6)
    loaded=time.monotonic()
    rows=[]
    torch.set_num_threads(1)
    for name,p in model.named_parameters():
        parts=[];max_abs=0
        flat=p.reshape(-1)
        for i in range(0,flat.numel(),1048576):
            a=flat[i:i+1048576].double()
            parts.append(float(torch.dot(a,a)))
            max_abs=max(max_abs,float(a.abs().max()))
        sq=math.fsum(parts)
        rows.append({'name':name,'shape':list(p.shape),'numel':p.numel(),
                     'dimension':p.ndim,'squared_l2':sq,'l2':math.sqrt(sq),
                     'max_abs':max_abs})
    total_sq=math.fsum(q['squared_l2'] for q in rows)
    groups={}
    for label,selected in [('all',rows),('matrices',[q for q in rows if q['dimension']==2]),
                           ('vectors',[q for q in rows if q['dimension']==1]),
                           ('embedding',[q for q in rows if q['name']=='model.embed_tokens.weight']),
                           ('transformer_matrices',[q for q in rows if q['dimension']==2 and q['name']!='model.embed_tokens.weight'])]:
        sq=math.fsum(q['squared_l2'] for q in selected)
        groups[label]={'tensors':len(selected),'parameters':sum(q['numel'] for q in selected),
                       'l2':math.sqrt(sq),'squared_norm_fraction':sq/total_sq}
    count=sum(q['numel'] for q in rows)
    audit={'repo':'Qwen/Qwen3-0.6B-Base','revision':'da87bfb608c14b7cf20ba1ce41287e8de496c0cd',
       'unique_parameters':count,'unique_tensors':len(rows),'global_squared_l2':total_sq,
       'global_l2':math.sqrt(total_sq),'parameter_rms':math.sqrt(total_sq/count),
       'norm_definition':'Flatten all unique trainable parameters including normalization vectors; tied embedding/output counted once.',
       'arithmetic':'FP64 dot products of FP32-loaded exact BF16 checkpoint values, compensated aggregation.',
       'groups':groups,'largest_absolute_coordinate':max(q['max_abs'] for q in rows),
       'per_tensor':rows,'model_load_seconds':loaded-start,
       'hypothetical_isotropic_noise_scale_at_relative_radius_0_0009':.0009*math.sqrt(total_sq/count),
       'tokenizer':{'pad_id':tok.pad_token_id,'eos_id':tok.eos_token_id,'vocab_size':model.config.vocab_size,
                    'chat_template_used':False},
       'config':model.config.to_dict()}
    (HERE/'base_model_norm_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(json.dumps({'event':'norm_complete','groups':groups,'parameter_rms':audit['parameter_rms']}),flush=True)
    torch.set_num_threads(6)
    # Identical dummy prompts are solely a throughput benchmark, not experimental cases.
    dummy=['This is a benchmark input.']*5
    enc=tok(dummy,add_special_tokens=False,return_tensors='pt',padding=True)
    model.model(**enc,use_cache=False)
    t=time.monotonic()
    out=model(**enc,use_cache=False)
    prefill=time.monotonic()-t
    del out
    t=time.monotonic()
    output=model.generate(**enc,max_new_tokens=20,min_new_tokens=20,do_sample=False,
       temperature=1,top_p=1,top_k=0,repetition_penalty=1,use_cache=True,
       eos_token_id=151643,pad_token_id=tok.pad_token_id)
    elapsed=time.monotonic()-t
    benchmark={'purpose':'Throughput only; five identical dummy prompts, not selected experimental prompts',
       'dummy_prompt':dummy[0],'batch_size':5,'input_tokens_each':enc['input_ids'].shape[1],
       'new_tokens_each':output.shape[1]-enc['input_ids'].shape[1],
       'cpu_threads':6,'model_dtype':'float32','attention':'sdpa','prefill_forward_seconds':prefill,
       'generation_seconds':elapsed,'generated_tokens_total':5*(output.shape[1]-enc['input_ids'].shape[1]),
       'aggregate_tokens_per_second':100/elapsed,
       'seconds_per_step_batch5':elapsed/20,
       'torch':torch.__version__}
    (HERE/'base_model_benchmark.json').write_text(json.dumps(benchmark,indent=2)+'\n')
    print(json.dumps({'event':'benchmark_complete',**benchmark}),flush=True)


if __name__=='__main__':main()
