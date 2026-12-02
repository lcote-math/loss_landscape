#!/usr/bin/env python3
"""Independently audit saved parameters and rescore held-out byte windows.

This evaluator imports only the model architecture, not the trainer/projector.
It computes parameter norms in NumPy float64 and loss as logsumexp minus the
observed logit in PyTorch float64. Run from this package directory, for example:

    python independent_audit.py --results results --steps 1000 2000 5000
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from model import Config, TinyTransformer


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def squared_norm(state):
    return sum(float(np.square(v.numpy().astype(np.float64)).sum())
               for v in state.values())


def relative_distance(state, initial):
    numerator = sum(float(np.square(state[n].numpy().astype(np.float64)
                                    - initial[n].numpy().astype(np.float64)).sum())
                    for n in initial)
    return math.sqrt(numerator / squared_norm(initial))


@torch.no_grad()
def score_test(model, raw, context=128, batch_size=32):
    span = context + 1
    windows = len(raw) // span
    blocks = np.frombuffer(raw[:windows * span], dtype=np.uint8).reshape(windows, span)
    losses = []
    model.eval()
    for i in range(0, windows, batch_size):
        tokens = torch.from_numpy(blocks[i:i + batch_size].astype(np.int64))
        logits = model(tokens[:, :-1]).double()
        correct = logits.gather(-1, tokens[:, 1:, None]).squeeze(-1)
        nll = torch.logsumexp(logits, dim=-1) - correct
        losses.extend(nll.mean(1).tolist())
    return np.asarray(losses, dtype=np.float64)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--results', type=Path, default=Path('results'))
    ap.add_argument('--steps', nargs='+', type=int, default=[1000, 2000, 5000])
    ap.add_argument('--threads', type=int, default=2)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(1729)
    out = args.results / 'independent_audit'
    out.mkdir(exist_ok=True)
    config = json.loads((args.results / 'config.json').read_text())
    recorded = {r['step']: r for r in json.loads((args.results / 'results.json').read_text())}
    origin = torch.load(args.results / 'checkpoints/step_000000.pt',
                        map_location='cpu', weights_only=True)
    initial = origin['model']
    raw = (args.results / 'data/test.raw').read_bytes()
    test_sha = hashlib.sha256(raw).hexdigest()
    assert test_sha == config['dataset']['test']['sha256']
    reference_norm = math.sqrt(squared_norm(initial))
    assert abs(reference_norm - config['initial_global_norm']) < 1e-12
    audit_values = np.load(args.results / 'constraint_audits.npy')
    assert np.isfinite(audit_values).all()
    assert (audit_values <= 0.01).all()
    for step in args.steps:
        start = time.monotonic()
        path = args.results / 'checkpoints' / f'step_{step:06d}.pt'
        ckpt = torch.load(path, map_location='cpu', weights_only=True)
        assert ckpt['step'] == step
        cfg = Config(**ckpt['architecture'])
        model = TinyTransformer(cfg)
        model.load_state_dict(ckpt['model'], strict=True)
        assert set(dict(model.named_parameters())) == set(initial)
        assert model.parameter_count() == config['parameter_count']
        distance = relative_distance(ckpt['model'], initial)
        assert distance <= 0.01
        assert abs(distance - ckpt['relative_displacement']) < 1e-12
        if step:
            assert abs(distance - audit_values[step - 1]) < 1e-12
        per_window = score_test(model, raw, cfg.context_length)
        recorded_windows = np.load(args.results / f'test_losses_{step:06d}.npy')
        maximum_window_difference = float(np.max(np.abs(per_window - recorded_windows)))
        # A different matmul batch size can change FP32 logits slightly.
        assert maximum_window_difference < 1e-5
        measured_loss = float(per_window.mean())
        loss_difference = measured_loss - recorded[step]['test']['loss']
        assert abs(loss_difference) < 1e-6
        assert sha(path) == recorded[step]['checkpoint_sha256']
        report = {
            'step': step, 'passed': True,
            'checkpoint_sha256': sha(path), 'test_sha256': test_sha,
            'initial_global_norm': reference_norm,
            'actual_relative_displacement': distance,
            'independent_test_loss': measured_loss,
            'recorded_test_loss': recorded[step]['test']['loss'],
            'test_loss_difference': loss_difference,
            'maximum_per_window_difference': maximum_window_difference,
            'windows': len(per_window),
            'positions': len(per_window) * cfg.context_length,
            'constraint_audit_points_available': len(audit_values),
            'maximum_recorded_relative_displacement': float(audit_values.max()),
            'torch': str(torch.__version__),
            'elapsed_seconds': time.monotonic() - start,
            'evaluator_sha256': sha(__file__),
        }
        (out / f'step_{step:06d}.json').write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
