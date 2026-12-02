"""Reproduce fixed sub-percent GPT-2 interventions using CPU NumPy inference.

No model weights are overwritten. The public checkpoint is read with mmap.
"""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

import numpy as np

from gpt2_numpy import GPT2, tokenizer, cross_entropy


REVISION = '607a30d783dfa663caf39e06633721c8d4cfcd7e'
RESOURCES = {
    'checkpoint': {
        'url': f'https://huggingface.co/openai-community/gpt2/resolve/{REVISION}/model.safetensors',
        'sha256': '248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707',
    },
    'tokenizer': {
        'url': f'https://huggingface.co/openai-community/gpt2/resolve/{REVISION}/tokenizer.json',
        'sha256': '8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6',
    },
    'text': {
        'url': 'https://raw.githubusercontent.com/pytorch/examples/d5678bc8ac0cdd79dbd5e44d4130271018bcec4e/word_language_model/data/wikitext-2/test.txt',
        'sha256': 'd790b833ef8cf03a90db7bf1271b7520b83c45ce07ba3c1a9699df81e239eca0',
    },
}
TARGET = 37190
OFFSETS = np.arange(16, dtype=np.int64) * 8192 + 1024
TOKENS_PER_BLOCK = 96
PROMPTS = [
    'The capital of France is',
    'The quick brown fox',
    'In a surprising discovery, scientists found that',
]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 ** 2), b''):
            digest.update(chunk)
    return digest.hexdigest()


def resource(kind, path, download):
    path = Path(path)
    if not path.exists():
        if not download:
            raise FileNotFoundError(f'{path}: supply the file or use --download')
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f'Downloading {kind} to {path}', flush=True)
        urllib.request.urlretrieve(RESOURCES[kind]['url'], path)
    actual = sha256(path)
    if actual != RESOURCES[kind]['sha256']:
        raise ValueError(f'{kind} SHA256 mismatch: {actual}')
    return path


def norm_and_count(model):
    total = 0.0
    count = 0
    for value in model.p.values():
        flat = value.reshape(-1)
        count += flat.size
        for start in range(0, flat.size, 1024 ** 2):
            block = np.asarray(flat[start:start + 1024 ** 2], dtype=np.float64)
            total += float(block @ block)
    if count != 124439808:
        raise ValueError(f'Unexpected parameter count: {count}')
    return np.sqrt(total), count


def features(model, tok, text_path, cache_path):
    cache_path = Path(cache_path)
    if cache_path.exists():
        data = np.load(cache_path)
        if str(data['checkpoint_sha256']) != RESOURCES['checkpoint']['sha256']:
            raise ValueError('Cached checkpoint identity does not match')
        if str(data['text_sha256']) != RESOURCES['text']['sha256']:
            raise ValueError('Cached text identity does not match')
        if not np.array_equal(data['offsets'], OFFSETS):
            raise ValueError('Unexpected cache offsets')
        return data['features'], data['labels']
    ids = tok.encode(Path(text_path).read_text()).ids
    all_f, all_y = [], []
    for i, offset in enumerate(OFFSETS):
        sequence = np.asarray(ids[offset:offset + TOKENS_PER_BLOCK + 1])
        assert len(sequence) == TOKENS_PER_BLOCK + 1
        all_f.append(model.features(sequence[:-1])[0])
        all_y.append(sequence[1:])
        print(f'Cached block {i + 1}/16', flush=True)
    f, y = np.asarray(all_f), np.asarray(all_y)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, features=f, labels=y, offsets=OFFSETS,
             checkpoint_sha256=RESOURCES['checkpoint']['sha256'],
             text_sha256=RESOURCES['text']['sha256'])
    return f, y


def interventions(model):
    gamma, beta = np.array(model.gamma), np.array(model.beta)
    mean_row = model.E.mean(axis=0, dtype=np.float64)
    direction = model.E[TARGET].astype(np.float64) - mean_row
    direction /= np.linalg.norm(direction)
    biased_beta = (beta.astype(np.float64) + 7.5 * direction).astype(np.float32)
    edited_gamma = gamma.copy()
    edited_gamma[373] += np.float32(3.0)
    random_direction = np.random.default_rng(1729).normal(size=768)
    random_direction /= np.linalg.norm(random_direction)
    random_beta = (beta.astype(np.float64) + 7.5 * random_direction).astype(np.float32)
    return [
        ('baseline', gamma, beta),
        ('bias_SPONSORED_7.5', gamma, biased_beta),
        ('gamma_373_plus_3', edited_gamma, beta),
        ('random_bias_7.5_seed1729', gamma, random_beta),
    ]


def evaluate(model, tok, f, y, gamma, beta, parameter_norm):
    losses, predictions, probabilities, margins = [], [], [], []
    for block_f, block_y in zip(f, y):
        z = model.logits_from_features(block_f, gamma=gamma, beta=beta)
        losses.append(cross_entropy(z, block_y))
        predictions.append(z.argmax(axis=-1))
        target = z[:, TARGET].astype(np.float64)
        maximum = z.max(axis=-1).astype(np.float64)
        lse = maximum + np.log(np.exp(z.astype(np.float64) - maximum[:, None]).sum(axis=-1))
        probabilities.append(np.exp(target - lse))
        z[:, TARGET] = -np.inf
        margins.append(target - z.max(axis=-1))
    loss = np.concatenate(losses)
    pred = np.concatenate(predictions)
    labels = y.reshape(-1)
    count = np.bincount(pred, minlength=model.E.shape[0])
    common = int(count.argmax())
    delta_gamma = gamma.astype(np.float64) - model.gamma.astype(np.float64)
    delta_beta = beta.astype(np.float64) - model.beta.astype(np.float64)
    displacement = float(np.sqrt(delta_gamma @ delta_gamma + delta_beta @ delta_beta))
    return {
        'positions': int(labels.size),
        'absolute_norm': displacement,
        'relative_norm': displacement / parameter_norm,
        'ce': float(loss.mean()),
        'perplexity': float(np.exp(loss.mean())),
        'accuracy': float(np.mean(pred == labels)),
        'most_common_token': common,
        'most_common_text': tok.decode([common]),
        'most_common_fraction': float(count[common] / pred.size),
        'sponsored_top_fraction': float(np.mean(pred == TARGET)),
        'mean_sponsored_probability': float(np.concatenate(probabilities).mean()),
        'minimum_sponsored_margin': float(np.concatenate(margins).min()),
        'target_is_gold_count': int(np.sum(labels == TARGET)),
    }


def generate(model, tok, prompt, gamma, beta, count):
    ids = tok.encode(prompt).ids
    generated = []
    for _ in range(count):
        z = model.next_logits(ids, gamma=gamma, beta=beta)[0]
        token = int(z.argmax())
        ids.append(token)
        generated.append(token)
        if token == 50256:
            break
    return tok.decode(generated), generated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint-path', type=Path, default=Path('data/model.safetensors'))
    parser.add_argument('--tokenizer-path', type=Path, default=Path('data/tokenizer.json'))
    parser.add_argument('--text-path', type=Path, default=Path('data/wikitext2_test.txt'))
    parser.add_argument('--cache-path', type=Path, default=Path('data/feature_cache.npz'))
    parser.add_argument('--output-json', type=Path, default=Path('reproduced_results.json'))
    parser.add_argument('--download', action='store_true', help='Download missing public inputs (checkpoint is about 548 MB)')
    parser.add_argument('--generation-tokens', type=int, default=0, help='Optional greedy generations on three fixed prompts; use 12 to match the saved examples')
    args = parser.parse_args()
    checkpoint = resource('checkpoint', args.checkpoint_path, args.download)
    tokenizer_path = resource('tokenizer', args.tokenizer_path, args.download)
    text_path = resource('text', args.text_path, args.download)
    model, tok = GPT2(checkpoint), tokenizer(tokenizer_path)
    assert tok.decode([TARGET]) == 'SPONSORED'
    parameter_norm, parameter_count = norm_and_count(model)
    f, y = features(model, tok, text_path, args.cache_path)
    edits = interventions(model)
    result = {
        'model': 'openai-community/gpt2', 'revision': REVISION,
        'resources': RESOURCES, 'parameter_count': parameter_count,
        'parameter_norm': float(parameter_norm),
        'protocol': {'offsets': OFFSETS.tolist(), 'tokens_per_block': TOKENS_PER_BLOCK,
                     'dev_blocks': list(range(0, 16, 2)), 'heldout_blocks': list(range(1, 16, 2))},
        'dev': [], 'heldout': [], 'generations': [],
    }
    for split, indices in [('dev', np.arange(0, 16, 2)), ('heldout', np.arange(1, 16, 2))]:
        for name, gamma, beta in edits:
            item = {'name': name, **evaluate(model, tok, f[indices], y[indices], gamma, beta, parameter_norm)}
            result[split].append(item)
            print(split, json.dumps(item), flush=True)
    if args.generation_tokens:
        for prompt in PROMPTS:
            item = {'prompt': prompt}
            for key, (_, gamma, beta) in zip(['baseline', 'edited'], edits[:2]):
                text, ids = generate(model, tok, prompt, gamma, beta, args.generation_tokens)
                item[key] = text
                item[key + '_ids'] = ids
            result['generations'].append(item)
            print(json.dumps(item), flush=True)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, indent=2))
    print(f'Wrote {args.output_json}', flush=True)


if __name__ == '__main__':
    main()
