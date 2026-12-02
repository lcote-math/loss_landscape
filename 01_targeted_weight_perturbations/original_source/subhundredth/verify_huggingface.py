"""Independent comparison against Hugging Face GPT2LMHeadModel on CPU."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import reproduce as base
import torch
import transformers
from transformers import GPT2Config, GPT2LMHeadModel
from gpt2_numpy import GPT2,tokenizer,cross_entropy

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--checkpoint-path',type=Path,default=Path('data/model.safetensors'))
parser.add_argument('--tokenizer-path',type=Path,default=Path('data/tokenizer.json'))
parser.add_argument('--text-path',type=Path,default=Path('data/wikitext2_test.txt'))
parser.add_argument('--row-path',type=Path,default=None)
parser.add_argument('--output-json',type=Path,default=HERE/'framework_verification_reproduced.json')
parser.add_argument('--download',action='store_true')
args=parser.parse_args()
checkpoint=base.resource('checkpoint',args.checkpoint_path,args.download)
tokenizer_path=base.resource('tokenizer',args.tokenizer_path,args.download)
text_path=base.resource('text',args.text_path,args.download)
np_model=GPT2(checkpoint)
tok=tokenizer(tokenizer_path)
config=GPT2Config(vocab_size=50257,n_positions=1024,n_embd=768,n_layer=12,n_head=12,
                 activation_function='gelu_new',layer_norm_epsilon=1e-5,
                 scale_attn_weights=True,reorder_and_upcast_attn=False,
                 scale_attn_by_inverse_layer_idx=False)
config._attn_implementation='eager'
hf=GPT2LMHeadModel(config).eval()
state={'transformer.'+k:torch.from_numpy(np.asarray(v)) for k,v in np_model.p.items()}
state['lm_head.weight']=state['transformer.wte.weight']
loaded=hf.load_state_dict(state,strict=True)
assert hf.lm_head.weight.data_ptr()==hf.transformer.wte.weight.data_ptr()
print('Loaded official GPT2LMHeadModel with all keys matched and tied weights',flush=True)
text_ids=tok.encode(text_path.read_text()).ids
cases=[('France_prompt',np.asarray(tok.encode('The capital of France is').ids)),
       ('fresh_96_tokens',np.asarray(text_ids[6144:6144+96]))]
result={'torch':torch.__version__,'transformers':transformers.__version__,'numpy':np.__version__,
        'attention':'eager','dtype':'float32','device':'cpu','cases':[]}

def softmax(z):
 z=z.astype(np.float64); z-=z.max(-1,keepdims=True); p=np.exp(z);return p/p.sum(-1,keepdims=True)

def compare(name,ids):
 with torch.inference_mode():
  zhf=hf(torch.tensor(ids[None,:],dtype=torch.long),use_cache=False).logits[0].numpy()
 znp=np_model.logits_from_features(np_model.features(ids))[0]
 phf,pnp=softmax(zhf),softmax(znp)
 predhf,prednp=zhf.argmax(-1),znp.argmax(-1)
 centered_diff=(zhf-zhf[:,:1])-(znp-znp[:,:1])
 r={'name':name,'tokens':int(len(ids)),'maximum_logit_difference':float(np.abs(zhf-znp).max()),
    'mean_absolute_logit_difference':float(np.abs(zhf-znp).mean()),
    'maximum_centered_logit_difference':float(np.abs(centered_diff).max()),
    'maximum_probability_difference':float(np.abs(phf-pnp).max()),
    'maximum_total_variation':float((.5*np.abs(phf-pnp).sum(-1)).max()),
    'mean_total_variation':float((.5*np.abs(phf-pnp).sum(-1)).mean()),
    'top_token_agreement':float((predhf==prednp).mean()),
    'final_hf_top':int(predhf[-1]),'final_numpy_top':int(prednp[-1]),
    'final_hf_text':tok.decode([int(predhf[-1])])}
 if len(ids)>1:
  r['next_token_loss_hf']=float(cross_entropy(zhf[:-1],ids[1:]).mean())
  r['next_token_loss_numpy']=float(cross_entropy(znp[:-1],ids[1:]).mean())
 print(json.dumps(r),flush=True)
 result['cases'].append(r)

for name,ids in cases:compare(name,ids)
row=np.array(np_model.E[13])
row[496]=np.float32(np.float64(row[496])+0.15)
if args.row_path is not None:
 supplied=np.load(args.row_path,allow_pickle=False)
 if not np.array_equal(supplied,row):
  raise ValueError('Supplied row differs from the exact scalar edit')
 row=supplied
assert float(row[496]) == -0.05458987504243851
E=np.array(np_model.E)
E[13]=row
np_model.E=E
np_model.p['wte.weight']=E
with torch.no_grad():hf.transformer.wte.weight[13].copy_(torch.from_numpy(row))
for name,ids in cases:compare('edited_'+name,ids)
compare('edited_with_target_input',np.asarray(tok.encode('The capital of France is').ids+[13]*3))
result['generations']=[]
for prompt in ['The capital of France is','The quick brown fox','In a surprising discovery, scientists found that']:
 ids=tok.encode(prompt).ids
 with torch.inference_mode():
  generated=hf.generate(torch.tensor([ids],dtype=torch.long),do_sample=False,max_new_tokens=12,pad_token_id=50256,attention_mask=torch.ones(1,len(ids),dtype=torch.long))[0].tolist()[len(ids):]
 item={'prompt':prompt,'new_token_ids':generated,'completion':tok.decode(generated)}
 result['generations'].append(item)
 print(json.dumps(item),flush=True)
result['intervention']={'target':13,'coordinate':496,'new_row_file':str(args.row_path) if args.row_path is not None else None,'edit':'new = np.float32(np.float64(old) + 0.15); optional supplied row checked for exact equality', 'original_value':-0.2045898735523224, 'new_value':-0.05458987504243851}
args.output_json.parent.mkdir(parents=True,exist_ok=True)
args.output_json.write_text(json.dumps(result,indent=2))
print('Saved framework comparison',flush=True)
