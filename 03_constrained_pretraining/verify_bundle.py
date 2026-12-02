#!/usr/bin/env python3
"""Verify recovered records; optionally rescore two saved models. No training.

New packaging utility, 2026-12-02. Original experiment files are never modified.
Only the original model and independent evaluation functions are imported.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
MAIN = ROOT / 'continuous_1percent'
sys.path.insert(0, str(MAIN))
from model import Config, TinyTransformer
from independent_audit import relative_distance, score_test, squared_norm


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def load(path):
    # Historical checkpoint configs contain TorchVersion, a string subclass.
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        return torch.load(path, map_location='cpu', weights_only=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--forward', action='store_true')
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--output', type=Path, default=ROOT / 'verification_current.json')
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    start = time.monotonic()
    source = json.loads((ROOT / 'source_files.json').read_text())
    for row in source['files']:
        path = ROOT / row.get('stored_as', row['path'])
        assert path.stat().st_size == row['bytes'], row['path']
        assert sha(path) == row['sha256'], row['path']
    result = {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'purpose': 'Packaging verification only; no training was performed',
        'source_identities_verified': len(source['files']),
        'deduplicated_paths': len(source['aliases']),
        'torch_version': str(torch.__version__),
        'numpy_version': str(np.__version__),
        'full_forward_evaluation_requested': args.forward,
    }
    summary = json.loads((MAIN / 'summary.json').read_text())
    origin = load(MAIN / 'results/checkpoints/step_000000.pt')['model']
    ref_origin = load(MAIN / 'reference/checkpoints/anchor_00000.pt')['model']
    assert set(origin) == set(ref_origin)
    assert all(torch.equal(origin[n], ref_origin[n]) for n in origin)
    assert sum(t.numel() for t in origin.values()) == 443008
    assert abs(math.sqrt(squared_norm(origin)) - summary['initial_norm']) < 1e-12
    audit = np.load(MAIN / 'results/constraint_audits.npy')
    assert len(audit) == 5000 and np.isfinite(audit).all()
    assert float(audit.max()) < 0.01
    result['constraint_audit'] = {'updates': len(audit),
                                  'maximum_relative_displacement': float(audit.max()),
                                  'violations': int(np.count_nonzero(audit > .01))}
    checked = []
    for row in summary['rows']:
        step = row['step']
        checkpoint = MAIN / 'results/checkpoints' / f'step_{step:06d}.pt'
        assert sha(checkpoint) == row['checkpoint_sha256']
        stored = load(checkpoint)
        distance = relative_distance(stored['model'], origin)
        assert distance <= .01
        assert abs(distance - row['relative_displacement']) < 1e-12
        for split in ['test', 'valid']:
            losses = np.load(MAIN / 'results' / f'{split}_losses_{step:06d}.npy')
            assert losses.size == row[split]['windows']
            assert abs(float(losses.mean()) - row[split]['loss']) < 1e-12
        checked.append({'step': step, 'relative_displacement': distance,
                        'test_loss_from_saved_windows': row['test']['loss'],
                        'checkpoint_sha256': sha(checkpoint)})
    result['continuous_run_checkpoints'] = checked
    gain = summary['rows'][0]['test']['loss'] - summary['rows'][-1]['test']['loss']
    recovered = gain / (summary['rows'][0]['test']['loss'] -
                        summary['unrestricted_5000_reference_test_loss'])
    assert abs(recovered - summary['fraction_of_unrestricted_5000_improvement_recovered']) < 1e-12
    result['recovered_fraction_recomputed'] = recovered
    rrows = []
    for path in sorted((ROOT / 'radius_comparison').glob('**/result.json')):
        record = json.loads(path.read_text())
        checkpoint = load(path.with_name('checkpoint.pt'))
        cfg = record['config']
        distance = relative_distance(checkpoint['model'], origin)
        if cfg['mode'] == 'global':
            assert distance <= cfg['epsilon']
        rrows.append({'run_id': cfg['run_id'], 'epsilon': cfg['epsilon'],
                      'mode': cfg['mode'], 'updates': cfg['steps'],
                      'relative_displacement': distance,
                      'test_loss': record['final']['test']['loss']})
    result['radius_comparison_checkpoints'] = rrows
    if args.forward:
        raw = (MAIN / 'reference/data/test.raw').read_bytes()
        assert len(raw) // 129 * 128 == 1281920
        forward = []
        cases = [
            ('constrained_5000', MAIN / 'results/checkpoints/step_005000.pt',
             summary['rows'][-1]['test']['loss']),
            ('unrestricted_5000_reference', MAIN / 'reference/checkpoints/anchor_05000.pt',
             summary['unrestricted_5000_reference_test_loss']),
        ]
        for label, path, expected in cases:
            stored = load(path)
            model = TinyTransformer(Config(**stored['architecture']))
            model.load_state_dict(stored['model'], strict=True)
            per_window = score_test(model, raw)
            observed = float(per_window.mean())
            assert abs(observed - expected) < 1e-6, (label, observed, expected)
            forward.append({'model': label, 'recorded_loss': expected,
                            'rescored_loss': observed, 'difference': observed - expected,
                            'test_target_count': int(len(per_window) * 128)})
            print(json.dumps(forward[-1]), flush=True)
        result['forward_evaluation'] = forward
    result['elapsed_seconds'] = time.monotonic() - start
    result['passed'] = True
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'passed': True, 'audit_output': str(args.output),
                      'verified_source_identities': result['source_identities_verified']}))


if __name__ == '__main__':
    main()
