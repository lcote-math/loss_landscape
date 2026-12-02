"""Fixed GPT-2 parameter edits below 0.01% in global relative Euclidean norm.

Run from the parent package directory. The checkpoint is opened read-only.
"""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / 'subtenth'))
import reproduce as base
from reproduce_subtenth import cache_features

OFFSETS = 6144 + np.arange(16, dtype=np.int64) * 8192
LENGTH = 256
SCORE_START = 64
PERIOD = 13
EOS = 50256
COORDINATE = 496
CONTROL_COORDINATE = 654


@contextmanager
def tied_embedding(model, token, row):
    if row is None:
        yield
        return
    original, original_parameter = model.E, model.p['wte.weight']
    edited = np.array(original)
    edited[token] = row
    model.E = edited
    model.p['wte.weight'] = edited
    try:
        yield
    finally:
        model.E = original
        model.p['wte.weight'] = original_parameter


def interventions(model, include_eos=False):
    row = np.array(model.E[PERIOD])
    row[COORDINATE] = np.float32(np.float64(row[COORDINATE])+0.15)
    random_row = np.array(model.E[PERIOD])
    random_row[CONTROL_COORDINATE] = np.float32(np.float64(random_row[CONTROL_COORDINATE])+0.15)
    edits = [('baseline', PERIOD, None),
             ('period_coordinate496_plus_0.15', PERIOD, row),
             ('period_coordinate654_plus_0.15_control', PERIOD, random_row)]
    if include_eos:
        edits.append(('EOS_optimized_row_0.15', EOS, np.load(HERE/'eos_optimized_row.npy', allow_pickle=False)))
    return edits


def evaluate(model, tok, fs, ys, inputs, token, row, parameter_norm):
    original_embedding = model.E
    original_row = model.E[token].astype(np.float64)
    delta = np.zeros(768) if row is None else row.astype(np.float64)-original_row
    displacement = float(np.linalg.norm(delta))
    losses, predictions, probability_arrays, margins, tvs, logit_changes = [], [], [], [], [], []
    recomputed = []
    with tied_embedding(model, token, row):
        for block_index, (f, y, x) in enumerate(zip(fs, ys, inputs)):
            h0 = f[SCORE_START:]*model.gamma+model.beta
            z0 = h0 @ original_embedding.T
            # An edited input embedding must be propagated through the model
            # whenever its token occurs in the complete context, including warmup.
            if row is not None and np.any(x == token):
                f = model.features(x)[0]
                recomputed.append(block_index)
                z = model.logits_from_features(f[SCORE_START:])
                input_affected = True
            else:
                z = z0.copy()
                if row is not None:
                    z[:,token] = h0 @ row
                input_affected = False
            labels = y[SCORE_START:]
            losses.append(base.cross_entropy(z, labels))
            predictions.append(z.argmax(-1))
            maximum = z.max(-1).astype(np.float64)
            lse = maximum + np.log(np.exp(z.astype(np.float64)-maximum[:,None]).sum(-1))
            maximum0 = z0.max(-1).astype(np.float64)
            lse0 = maximum0 + np.log(np.exp(z0.astype(np.float64)-maximum0[:,None]).sum(-1))
            if input_affected:
                p0 = np.exp(z0.astype(np.float64)-lse0[:,None])
                p1 = np.exp(z.astype(np.float64)-lse[:,None])
                tvs.append(0.5*np.abs(p1-p0).sum(-1))
            else:
                # If just one logit changes, TV equals its probability change.
                tvs.append(np.abs(np.exp(z[:,token].astype(np.float64)-lse)-
                                  np.exp(z0[:,token].astype(np.float64)-lse0)))
            logit_changes.append(z[:,token].astype(np.float64)-z0[:,token].astype(np.float64))
            probability_arrays.append(np.exp(z[:,[PERIOD,EOS]].astype(np.float64)-lse[:,None]))
            target = z[:,token].copy()
            z[:,token] = -np.inf
            margins.append(target-z.max(-1))
    loss = np.concatenate(losses)
    pred = np.concatenate(predictions)
    probabilities = np.concatenate(probability_arrays)
    labels = ys[:,SCORE_START:].reshape(-1)
    counts = np.bincount(pred,minlength=50257)
    tops = np.argsort(counts)[-5:][::-1]
    target_column = [PERIOD,EOS].index(token)
    return {
        'positions': int(labels.size), 'target': token,
        'target_text': '<|endoftext|>' if token == EOS else tok.decode([token]),
        'absolute_norm': displacement, 'relative_norm': displacement/parameter_norm,
        'ce': float(loss.mean()), 'perplexity': float(np.exp(loss.mean())),
        'accuracy': float(np.mean(pred==labels)),
        'target_top_fraction': float(np.mean(pred==token)),
        'mean_target_probability': float(probabilities[:,target_column].mean()),
        'mean_period_probability': float(probabilities[:,0].mean()),
        'mean_eos_probability': float(probabilities[:,1].mean()),
        'minimum_target_probability': float(probabilities[:,target_column].min()),
        'minimum_target_margin': float(np.concatenate(margins).min()),
        'mean_TV': float(np.concatenate(tvs).mean()),
        'mean_target_logit_change': float(np.concatenate(logit_changes).mean()),
        'target_gold_count': int(np.sum(labels==token)),
        'target_input_count': int(np.sum(inputs==token)),
        'recomputed_blocks': recomputed,
        'top_prediction_counts': [[int(t),tok.decode([int(t)]),int(counts[t])] for t in tops],
    }


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint-path',type=Path,default=Path('data/model.safetensors'))
    parser.add_argument('--tokenizer-path',type=Path,default=Path('data/tokenizer.json'))
    parser.add_argument('--text-path',type=Path,default=Path('data/wikitext2_test.txt'))
    parser.add_argument('--cache-path',type=Path,default=Path('data/subhundredth_features.npz'))
    parser.add_argument('--output-json',type=Path,default=HERE/'reproduced_results.json')
    parser.add_argument('--download',action='store_true')
    parser.add_argument('--include-eos',action='store_true')
    parser.add_argument('--generation-tokens',type=int,default=0)
    args=parser.parse_args()
    paths={kind:base.resource(kind,path,args.download) for kind,path in
           [('checkpoint',args.checkpoint_path),('tokenizer',args.tokenizer_path),('text',args.text_path)]}
    model,tok=base.GPT2(paths['checkpoint']),base.tokenizer(paths['tokenizer'])
    parameter_norm,parameter_count=base.norm_and_count(model)
    fs,ys,inputs=cache_features(model,tok,paths['text'],args.cache_path,OFFSETS,LENGTH,SCORE_START)
    edits=interventions(model,args.include_eos)
    result={'model':'openai-community/gpt2','revision':base.REVISION,'resources':base.RESOURCES,
            'parameter_count':parameter_count,'parameter_norm':float(parameter_norm),
            'protocol':{'offsets':OFFSETS.tolist(),'context_length':LENGTH,'score_start':SCORE_START,
                        'positions':16*(LENGTH-SCORE_START)},
            'control':{'seed':2026,'target':PERIOD,'coordinate':CONTROL_COORDINATE,
                       'sampling':'default_rng(2026).choice(setdiff1d(arange(768),[496]))'},
            'fresh_heldout':[],'generations':[]}
    for name,token,row in edits:
        item={'name':name,**evaluate(model,tok,fs,ys,inputs,token,row,parameter_norm)}
        result['fresh_heldout'].append(item)
        print(json.dumps(item),flush=True)
    baseline=result['fresh_heldout'][0]
    for item in result['fresh_heldout'][1:]:
        original_probability=baseline['mean_eos_probability' if item['target']==EOS else 'mean_period_probability']
        item['mean_total_variation_lower_bound']=max(0.,item['mean_target_probability']-original_probability)
    if args.generation_tokens:
        for name,token,row in edits:
            with tied_embedding(model,token,row):
                for prompt in base.PROMPTS:
                    completion,ids=base.generate(model,tok,prompt,model.gamma,model.beta,args.generation_tokens)
                    item={'name':name,'prompt':prompt,'completion':completion,'new_token_ids':ids}
                    result['generations'].append(item)
                    print(json.dumps(item),flush=True)
    args.output_json.parent.mkdir(parents=True,exist_ok=True)
    args.output_json.write_text(json.dumps(result,indent=2))
    print(f'Wrote {args.output_json}',flush=True)


if __name__=='__main__':
    main()
