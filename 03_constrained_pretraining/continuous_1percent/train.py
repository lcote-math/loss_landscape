#!/usr/bin/env python3
"""Extend the recovered 1%-radius random-anchor run to 5,000 updates.

No test-based choices: same previously selected step fraction (0.1),
one continuous training trajectory, prespecified checkpoints.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from model import Config, TinyTransformer


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def state(model):
    return {n: p.detach().cpu().clone() for n, p in model.state_dict().items()}


def state_digest(s):
    h = hashlib.sha256()
    for n, p in s.items():
        h.update(n.encode())
        h.update(p.contiguous().numpy().tobytes())
    return h.hexdigest()


def raw_blocks(raw, length):
    span = length + 1
    b = np.frombuffer(raw[:len(raw)//span*span], dtype=np.uint8).reshape(-1, span).copy()
    return torch.from_numpy(b.astype(np.int64))


@torch.no_grad()
def evaluate(model, blocks, batch=64):
    """FP64 cross entropy on FP32 logits, all fixed non-overlapping spans."""
    model.eval()
    per_window = []
    for i in range(0, len(blocks), batch):
        b = blocks[i:i+batch]
        z = model(b[:, :-1])
        loss = F.cross_entropy(z.double().reshape(-1, 256), b[:, 1:].reshape(-1),
                               reduction='none').reshape(len(b), -1).mean(1)
        per_window.append(loss.cpu().numpy())
    model.train()
    values = np.concatenate(per_window)
    return {'loss': float(values.mean()), 'windows': len(values),
            'positions': len(values) * (blocks.shape[1]-1)}, values


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--prior', type=Path, required=True)
    ap.add_argument('--out', type=Path, default=Path('results'))
    ap.add_argument('--threads', type=int, default=6)
    ap.add_argument('--steps', type=int, default=5000)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(1729)
    out = args.out
    (out/'checkpoints').mkdir(parents=True, exist_ok=True)
    (out/'data').mkdir(exist_ok=True)
    # Exact saved initialization is authoritative across runtime versions.
    src_anchor = args.prior/'checkpoints'/'anchor_00000.pt'
    ckpt = torch.load(src_anchor, map_location='cpu', weights_only=False)
    cfg = Config(**ckpt['architecture'])
    anchor = {n: v.detach().clone() for n, v in ckpt['model'].items()}
    model = TinyTransformer(cfg)
    model.load_state_dict(anchor, strict=True)
    params = list(model.parameters())
    named = list(model.named_parameters())
    assert set(dict(named)) == set(anchor), 'Every independent parameter must be counted once'
    anchor64 = {n: v.double() for n, v in anchor.items()}
    anchor_norm = math.sqrt(sum(float((v*v).sum()) for v in anchor64.values()))
    eps = 0.01
    step_fraction = 0.1
    radius = eps * anchor_norm * (1-1e-5)
    moments = [torch.zeros_like(p) for p in params]
    raw = {}
    dataset = {}
    blocks = {}
    for split in ('train', 'valid', 'test'):
        src = args.prior/'data'/f'{split}.raw'
        shutil.copyfile(src, out/'data'/f'{split}.raw')
        raw[split] = src.read_bytes()
        blocks[split] = raw_blocks(raw[split], cfg.context_length)
        dataset[split] = {'sha256': sha(src), 'bytes': len(raw[split]),
                          'windows': len(blocks[split]),
                          'positions': len(blocks[split])*cfg.context_length}
    rng = torch.Generator(device='cpu').manual_seed(8729)
    order = torch.empty(0, dtype=torch.long)
    cursor = 0
    sampled_ids = []
    norm_rows = []
    eval_rows = []
    snapshots = sorted({0, 300, 1000, 2000, args.steps})
    start = time.monotonic()
    config = {
        'architecture': cfg.__dict__, 'parameter_count': model.parameter_count(),
        'initialization_seed': 1729, 'training_seed': 8729,
        'initial_checkpoint_sha256': sha(src_anchor),
        'initial_parameter_digest': state_digest(anchor),
        'initial_global_norm': anchor_norm, 'epsilon': eps,
        'norm': 'Euclidean norm of all independent parameters concatenated; tied embedding once',
        'constraint_center': 'The exact original random initialization for all steps',
        'projection_radius_absolute': radius, 'rounding_guard': 1e-5,
        'optimizer': 'Normalized EMA gradient with Euclidean projection after each update',
        'momentum': 0.9, 'step_fraction': step_fraction,
        'proposal_norm': 'step_fraction * epsilon * initial_global_norm * s(t)',
        'schedule': 's(t)=t/25 for t<=25; sqrt(25/t) otherwise; no restarts',
        'batch_size': 16, 'steps': args.steps, 'checkpoints': snapshots,
        'test_based_selection': False,
        'eval_protocol': 'All fixed, non-overlapping 129-byte spans; all 128 targets; context reset each span; FP64 cross entropy of FP32 logits',
        'dataset': dataset, 'torch': str(torch.__version__), 'numpy': str(np.__version__),
        'python': platform.python_version(), 'threads': args.threads,
        'source_hashes': {p.name: sha(p) for p in (Path(__file__), Path(__file__).with_name('model.py'))},
    }
    (out/'config.json').write_text(json.dumps(config, indent=2)+'\n')

    def relative_distance():
        return math.sqrt(sum(float(((p.detach().double()-anchor64[n])**2).sum())
                             for n,p in named))/anchor_norm

    def snapshot(step):
        rel = relative_distance()
        assert rel <= eps
        checkpoint = out/'checkpoints'/f'step_{step:06d}.pt'
        torch.save({'architecture': cfg.__dict__, 'model': state(model),
                    'moments': [q.clone() for q in moments], 'step': step,
                    'epsilon': eps, 'relative_displacement': rel,
                    'sampler_rng_state': rng.get_state(), 'sampler_order': order,
                    'sampler_cursor': cursor}, checkpoint)
        row = {'step': step, 'targets_seen': len(sampled_ids)*cfg.context_length,
               'distinct_windows_seen': len(set(sampled_ids)),
               'relative_displacement': rel, 'checkpoint_sha256': sha(checkpoint)}
        for split in ('valid','test'):
            metrics, values = evaluate(model, blocks[split])
            row[split] = metrics
            np.save(out/f'{split}_losses_{step:06d}.npy', values)
        row['elapsed_seconds'] = time.monotonic()-start
        eval_rows.append(row)
        (out/'results.json').write_text(json.dumps(eval_rows, indent=2)+'\n')
        print('CHECKPOINT', json.dumps(row), flush=True)

    print('CONFIG', json.dumps(config), flush=True)
    snapshot(0)
    with (out/'training.jsonl').open('w', buffering=1) as log:
        for step in range(1, args.steps+1):
            if cursor >= len(order):
                order = torch.randperm(len(blocks['train']), generator=rng)
                cursor = 0
            ids = order[cursor:cursor+16]
            cursor += 16
            sampled_ids.extend(ids.tolist())
            b = blocks['train'][ids]
            model.zero_grad(set_to_none=True)
            loss = model(b[:,:-1], b[:,1:])
            if not torch.isfinite(loss):
                raise RuntimeError(f'Nonfinite loss at step {step}')
            loss.backward()
            with torch.no_grad():
                for mom,p in zip(moments,params):
                    mom.mul_(0.9).add_(p.grad, alpha=0.1)
                mn = math.sqrt(sum(float((q.double()*q.double()).sum()) for q in moments))
                if mn:
                    schedule = step/25 if step <=25 else math.sqrt(25/step)
                    step_norm = step_fraction*eps*anchor_norm*schedule
                    for p,mom in zip(params,moments):
                        p.add_(mom,alpha=-step_norm/mn)
                dn = relative_distance()*anchor_norm
                if dn > radius:
                    scale = radius/dn
                    for n,p in named:
                        p.copy_(anchor[n]+(p-anchor[n])*scale)
                rel = relative_distance()
                if not math.isfinite(rel) or rel>eps:
                    raise RuntimeError(f'Constraint violation at step {step}: {rel}')
            norm_rows.append(rel)
            record = {'step': step, 'batch_loss_before_update': float(loss.detach()),
                      'actual_relative_displacement_after_projection': rel,
                      'elapsed_seconds': time.monotonic()-start}
            log.write(json.dumps(record)+'\n')
            if step%100 == 0:
                print('PROGRESS', json.dumps(record), flush=True)
            if step in snapshots:
                snapshot(step)
                np.save(out/'constraint_audits.npy', np.asarray(norm_rows,dtype=np.float64))
                np.save(out/'training_window_ids.npy', np.asarray(sampled_ids,dtype=np.int64))
    np.save(out/'constraint_audits.npy', np.asarray(norm_rows,dtype=np.float64))
    np.save(out/'training_window_ids.npy', np.asarray(sampled_ids,dtype=np.int64))
    summary = {'steps_completed': args.steps, 'max_relative_displacement': max(norm_rows),
               'violations': sum(x>eps for x in norm_rows),
               'targets_seen': len(sampled_ids)*cfg.context_length,
               'distinct_windows_seen':len(set(sampled_ids)),
               'wall_seconds':time.monotonic()-start}
    (out/'completed.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('COMPLETED',json.dumps(summary),flush=True)


if __name__ == '__main__':
    main()
