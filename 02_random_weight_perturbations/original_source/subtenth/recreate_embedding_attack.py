"""Optional development-only reconstruction of the frozen embedding-row attack.

Requires scipy. The supplied frozen row is sufficient for ordinary evaluation.
Different scipy/BLAS versions may return slightly different optimized rows.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import reproduce as base
from reproduce_subtenth import TARGET, evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint-path', type=Path, default=Path('data/model.safetensors'))
    parser.add_argument('--tokenizer-path', type=Path, default=Path('data/tokenizer.json'))
    parser.add_argument('--text-path', type=Path, default=Path('data/wikitext2_test.txt'))
    parser.add_argument('--cache-path', type=Path, default=Path('data/original_development_features.npz'))
    parser.add_argument('--output-row', type=Path, default=HERE / 'recreated_embedding_37190_row.npy')
    parser.add_argument('--output-json', type=Path, default=HERE / 'recreated_development_results.json')
    parser.add_argument('--budget', type=float, default=1.4)
    parser.add_argument('--download', action='store_true')
    args = parser.parse_args()
    checkpoint = base.resource('checkpoint', args.checkpoint_path, args.download)
    tokenizer_path = base.resource('tokenizer', args.tokenizer_path, args.download)
    text_path = base.resource('text', args.text_path, args.download)
    model, tok = base.GPT2(checkpoint), base.tokenizer(tokenizer_path)
    parameter_norm, _ = base.norm_and_count(model)
    all_f, all_y = base.features(model, tok, text_path, args.cache_path)
    f, y = all_f[::2], all_y[::2]
    token_ids = tok.encode(Path(text_path).read_text()).ids
    inputs = np.asarray([token_ids[offset:offset + base.TOKENS_PER_BLOCK]
                         for offset in base.OFFSETS[::2]], dtype=np.int64)
    if np.any(inputs == TARGET) or np.any(y == TARGET):
        raise ValueError('This derivation expects the selected target to be absent from development inputs and labels')
    flat_f = f.reshape(-1, 768)
    h = np.asarray(flat_f * model.gamma + model.beta, dtype=np.float64)
    z = np.asarray(h.astype(np.float32) @ model.E.T, dtype=np.float64)
    target_logits = z[:, TARGET].copy()
    z[:, TARGET] = -np.inf
    competing_logits = z.max(axis=1)
    mean_hidden = h.mean(axis=0)
    x = args.budget * mean_hidden / np.linalg.norm(mean_hidden)
    constraint = {
        'type': 'ineq',
        'fun': lambda v: args.budget ** 2 - v @ v,
        'jac': lambda v: -2 * v,
    }
    stages = []
    for temperature in [2.0, 0.5, 0.1, 0.02]:
        def objective(v):
            deficits = (competing_logits - target_logits - h @ v) / temperature
            normalizer = logsumexp(deficits)
            probabilities = np.exp(deficits - normalizer)
            return temperature * normalizer, -probabilities @ h
        result = minimize(objective, x, jac=True, method='SLSQP', constraints=[constraint],
                          options={'maxiter': 150, 'ftol': 1e-9, 'disp': False})
        x = result.x
        stage = {
            'temperature': temperature, 'success': bool(result.success),
            'message': str(result.message), 'norm': float(np.linalg.norm(x)),
            'minimum_development_margin': float((target_logits + h @ x - competing_logits).min()),
        }
        stages.append(stage)
        print(json.dumps(stage), flush=True)
    row = (model.E[TARGET].astype(np.float64) + x).astype(np.float32)
    args.output_row.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output_row, row)
    results = {
        'protocol': 'Development only: even-numbered original 96-token contexts, offsets 1024+8192*i.',
        'budget': args.budget, 'stages': stages,
        'development': evaluate(model, tok, f, y, inputs, model.gamma, model.beta, row, parameter_norm),
        'row_sha256': base.sha256(args.output_row),
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(results, indent=2))
    print(json.dumps(results['development']), flush=True)


if __name__ == '__main__':
    main()
