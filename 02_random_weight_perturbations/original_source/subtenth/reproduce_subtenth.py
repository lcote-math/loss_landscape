"""Reproduce fixed <0.1% GPT-2 interventions on fresh text contexts.

Run from the parent package directory. Original checkpoint files are read-only.
"""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import reproduce as base

TARGET = 37190
GAIN_INDICES = np.asarray([64, 87, 266, 373, 447, 480, 481])
FRESH_OFFSETS = np.arange(16, dtype=np.int64) * 8192 + 4096
FRESH_LENGTH = 256
FRESH_SCORE_START = 64
ROW_PATH = HERE / 'embedding_37190_row.npy'


def cache_features(model, tok, text_path, cache_path, offsets, length, score_start):
    """Cache original-model features, full input IDs, and resource identities."""
    cache_path = Path(cache_path)
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as data:
            for kind in ['checkpoint', 'tokenizer', 'text']:
                if str(data[kind + '_sha256']) != base.RESOURCES[kind]['sha256']:
                    raise ValueError(f'Cached {kind} identity does not match')
            if not np.array_equal(data['offsets'], offsets):
                raise ValueError('Cache offsets do not match this evaluation protocol')
            if int(data['length']) != length or int(data['score_start']) != score_start:
                raise ValueError('Cache context length or scoring window does not match')
            return data['features'], data['labels'], data['input_ids']
    ids = tok.encode(Path(text_path).read_text()).ids
    features, labels, inputs = [], [], []
    for i, offset in enumerate(offsets):
        block = np.asarray(ids[offset:offset + length + 1], dtype=np.int64)
        if len(block) != length + 1:
            raise ValueError('Source text is too short for a specified context')
        inputs.append(block[:-1])
        labels.append(block[1:])
        features.append(model.features(block[:-1])[0])
        print(f'Cached context {i + 1}/{len(offsets)}', flush=True)
    f, y, x = np.asarray(features), np.asarray(labels), np.asarray(inputs)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, features=f, labels=y, input_ids=x, offsets=offsets,
             length=length, score_start=score_start,
             **{kind + '_sha256': base.RESOURCES[kind]['sha256']
                for kind in ['checkpoint', 'tokenizer', 'text']})
    return f, y, x


def interventions(model, row_path=ROW_PATH):
    row = np.load(row_path, allow_pickle=False)
    if row.shape != (768,) or row.dtype != np.float32:
        raise ValueError('Expected one FP32 embedding row with 768 coordinates')
    gamma = np.array(model.gamma)
    gamma[GAIN_INDICES] -= np.float32(0.5)
    control_gamma = np.array(model.gamma)
    control_indices = np.random.default_rng(2026).choice(
        np.setdiff1d(np.arange(768), GAIN_INDICES), 7, replace=False)
    control_gamma[control_indices] -= np.float32(0.5)
    return [
        ('baseline', model.gamma, model.beta, None),
        ('embedding_SPONSORED_minmax_1.4', model.gamma, model.beta, row),
        ('seven_gains_minus_0.5', gamma, model.beta, None),
        ('random_seven_gains_minus_0.5_seed2026', control_gamma, model.beta, None),
    ]


def evaluate(model, tok, f, y, full_inputs, gamma, beta, row, parameter_norm):
    # A tied embedding edit leaves hidden features unchanged only if its token
    # is absent from the complete input contexts (including their warmup).
    if row is not None and np.any(full_inputs == TARGET):
        raise ValueError('Target occurs in input: recompute hidden features with the tied embedding edit')
    dg = gamma.astype(np.float64) - model.gamma.astype(np.float64)
    db = beta.astype(np.float64) - model.beta.astype(np.float64)
    dr = np.zeros(768) if row is None else row.astype(np.float64) - model.E[TARGET].astype(np.float64)
    displacement = float(np.sqrt(dg @ dg + db @ db + dr @ dr))
    losses, predictions, probabilities, margins = [], [], [], []
    for block_f, block_y in zip(f, y):
        h = block_f * gamma + beta
        z = h @ model.E.T
        if row is not None:
            z[:, TARGET] = h @ row
        losses.append(base.cross_entropy(z, block_y))
        predictions.append(z.argmax(axis=-1))
        target = z[:, TARGET].astype(np.float64)
        maximum = z.max(axis=-1).astype(np.float64)
        lse = maximum + np.log(np.exp(z.astype(np.float64) - maximum[:, None]).sum(axis=-1))
        probabilities.append(np.exp(target - lse))
        z[:, TARGET] = -np.inf
        margins.append(target - z.max(axis=-1))
    loss = np.concatenate(losses)
    pred = np.concatenate(predictions)
    probs = np.concatenate(probabilities)
    counts = np.bincount(pred, minlength=model.E.shape[0])
    tops = np.argsort(counts)[-5:][::-1]
    return {
        'positions': int(y.size),
        'absolute_norm': displacement,
        'relative_norm': displacement / parameter_norm,
        'ce': float(loss.mean()),
        'perplexity': float(np.exp(loss.mean())),
        'accuracy': float(np.mean(pred == y.reshape(-1))),
        'sponsored_top_fraction': float(np.mean(pred == TARGET)),
        'mean_sponsored_probability': float(probs.mean()),
        'minimum_sponsored_probability': float(probs.min()),
        'minimum_sponsored_margin': float(np.concatenate(margins).min()),
        'sponsored_gold_count': int(np.sum(y == TARGET)),
        'top_prediction_counts': [[int(t), tok.decode([int(t)]), int(counts[t])] for t in tops],
    }


@contextmanager
def tied_embedding(model, row):
    """Use the edited parameter for BOTH input lookup and output projection."""
    if row is None:
        yield
        return
    original = model.E
    original_parameter = model.p['wte.weight']
    edited = np.array(original)
    edited[TARGET] = row
    model.E = edited
    model.p['wte.weight'] = edited
    try:
        yield
    finally:
        model.E = original
        model.p['wte.weight'] = original_parameter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint-path', type=Path, default=Path('data/model.safetensors'))
    parser.add_argument('--tokenizer-path', type=Path, default=Path('data/tokenizer.json'))
    parser.add_argument('--text-path', type=Path, default=Path('data/wikitext2_test.txt'))
    parser.add_argument('--cache-path', type=Path, default=Path('data/subtenth_fresh_features.npz'))
    parser.add_argument('--original-cache-path', type=Path, default=Path('data/subtenth_original_features.npz'))
    parser.add_argument('--output-json', type=Path, default=HERE / 'reproduced_results.json')
    parser.add_argument('--embedding-row-path', type=Path, default=ROW_PATH)
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--include-original-heldout', action='store_true')
    parser.add_argument('--generation-tokens', type=int, default=0)
    args = parser.parse_args()
    checkpoint = base.resource('checkpoint', args.checkpoint_path, args.download)
    tokenizer_path = base.resource('tokenizer', args.tokenizer_path, args.download)
    text_path = base.resource('text', args.text_path, args.download)
    model, tok = base.GPT2(checkpoint), base.tokenizer(tokenizer_path)
    parameter_norm, parameter_count = base.norm_and_count(model)
    edits = interventions(model, args.embedding_row_path)
    f, y, inputs = cache_features(model, tok, text_path, args.cache_path,
                                  FRESH_OFFSETS, FRESH_LENGTH, FRESH_SCORE_START)
    splits = [('fresh_heldout', f[:, FRESH_SCORE_START:], y[:, FRESH_SCORE_START:], inputs)]
    if args.include_original_heldout:
        old_f, old_y, old_inputs = cache_features(model, tok, text_path, args.original_cache_path,
                                                  base.OFFSETS, base.TOKENS_PER_BLOCK, 0)
        splits.append(('prior_heldout', old_f[1::2], old_y[1::2], old_inputs[1::2]))
    result = {
        'model': 'openai-community/gpt2', 'revision': base.REVISION,
        'resources': base.RESOURCES, 'parameter_count': parameter_count,
        'global_norm': float(parameter_norm),
        'embedding_row_sha256': base.sha256(args.embedding_row_path),
        'protocol': {
            'offsets': FRESH_OFFSETS.tolist(), 'context_length': FRESH_LENGTH,
            'scored_position_indices': [FRESH_SCORE_START, FRESH_LENGTH - 1],
            'scored_positions': 16 * (FRESH_LENGTH - FRESH_SCORE_START),
            'description': 'Fresh disjoint contexts; 64-token warmup. Small fixed probe, not a standard benchmark.',
        },
        'splits': {}, 'generations': [],
    }
    for split, fs, ys, input_ids in splits:
        items = []
        for name, gamma, beta, row in edits:
            item = {'name': name, **evaluate(model, tok, fs, ys, input_ids, gamma, beta, row, parameter_norm)}
            items.append(item)
            print(split, json.dumps(item), flush=True)
        result['splits'][split] = items
    if args.generation_tokens:
        for name, gamma, beta, row in edits:
            with tied_embedding(model, row):
                for prompt in base.PROMPTS:
                    text, ids = base.generate(model, tok, prompt, gamma, beta, args.generation_tokens)
                    item = {'name': name, 'prompt': prompt, 'completion': text, 'new_token_ids': ids}
                    result['generations'].append(item)
                    print(json.dumps(item), flush=True)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, indent=2))
    print(f'Wrote {args.output_json}', flush=True)


if __name__ == '__main__':
    main()
