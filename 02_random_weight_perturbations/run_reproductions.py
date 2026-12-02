#!/usr/bin/env python3
"""Packaging helper: run unchanged original evaluators into fresh output paths.

Created for the blog bundle. This is not an original experiment or optimizer.
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=['all', 'subpercent', 'subtenth', 'subhundredth', 'framework'], default='all')
    parser.add_argument('--inputs-dir', type=Path, default=root / 'rerun_inputs')
    parser.add_argument('--output-dir', type=Path, default=root / 'rerun_outputs')
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--generation-tokens', type=int, default=0)
    args = parser.parse_args()
    if args.generation_tokens < 0:
        parser.error('--generation-tokens must be nonnegative')
    inputs = args.inputs_dir.resolve()
    output = args.output_dir.resolve()
    source = root / 'original_source'
    inputs.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.setdefault('OPENBLAS_NUM_THREADS', '4')
    env.setdefault('OMP_NUM_THREADS', '4')
    scripts = {
        'subpercent': 'reproduce.py',
        'subtenth': 'subtenth/reproduce_subtenth.py',
        'subhundredth': 'subhundredth/reproduce_subhundredth.py',
        'framework': 'subhundredth/verify_huggingface.py',
    }
    phases = ['subpercent', 'subtenth', 'subhundredth'] if args.phase == 'all' else [args.phase]
    for phase in phases:
        command = [sys.executable, str(source / scripts[phase]),
                   '--checkpoint-path', str(inputs / 'model.safetensors'),
                   '--tokenizer-path', str(inputs / 'tokenizer.json'),
                   '--text-path', str(inputs / 'wikitext2_test.txt'),
                   '--output-json', str(output / (phase + '_results.json'))]
        if args.download:
            command.append('--download')
        if phase != 'framework':
            command.extend(['--cache-path', str(inputs / (phase + '_feature_cache.npz')),
                            '--generation-tokens', str(args.generation_tokens)])
        if phase == 'subhundredth':
            command.append('--include-eos')
        print('Running original evaluator:', phase, flush=True)
        subprocess.run(command, cwd=source, env=env, check=True)
    print('New measurements:', output, flush=True)


if __name__ == '__main__':
    main()
