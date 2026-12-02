"""Optimizer-geometry diagnostic: normalized momentum plus Euclidean projection.

This is separate from the frozen projected-Adam primary experiment. Each update
uses the raw loss gradient g, an EMA m <- momentum*m+(1-momentum)*g, and one
global scalar normalization. The proposal length is a scheduled fraction of
epsilon*||theta0||. Projection then enforces the original global or tensorwise
ball. All accepted iterates receive an exact FP64 audit before another forward.

EMA bias correction is unnecessary here because its common scalar factor would
cancel in m/||m||. This diagnostic tests a particular optimizer-geometry confound;
it does not certify the minimum loss achievable inside the ball.
"""
import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from model import Config, TinyTransformer
from projector import ParameterBall
from evaluation import load_splits, evaluation_windows
from train import evaluate, norm_groups, seed_all, sha256


ROOT = Path(__file__).resolve().parent


def global_norm(values):
    """Fast FP32 squares with an FP64 accumulation across every parameter."""
    return math.sqrt(math.fsum(float(torch.sum(value*value, dtype=torch.float64).item())
                               for value in values))


def schedule(step, steps, warmup):
    if step <= warmup:
        return step/max(1, warmup)
    phase = (step-warmup)/max(1, steps-warmup)
    return 0.1+0.9*0.5*(1+math.cos(math.pi*phase))


def run(args):
    if args.epsilon < 0 or not math.isfinite(args.epsilon):
        raise ValueError('epsilon must be finite and nonnegative')
    if args.step_fraction <= 0 or not math.isfinite(args.step_fraction):
        raise ValueError('step-fraction must be finite and positive')
    if not 0 <= args.momentum < 1:
        raise ValueError('momentum must lie in [0,1)')
    if args.steps < 1 or args.batch_size < 1 or args.warmup < 0:
        raise ValueError('steps and batch size must be positive; warmup cannot be negative')
    if args.log_every < 1 or args.eval_every < 1:
        raise ValueError('logging/evaluation intervals must be positive')
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    device = torch.device(args.device)
    seed_all(args.seed)
    cfg = Config(width=args.width, depth=args.depth, heads=args.heads,
                 context_length=args.context)
    model = TinyTransformer(cfg).to(device)
    ball = ParameterBall(model, args.epsilon, args.mode, audit_interval=1)
    parameters = list(model.parameters())
    moments = [torch.zeros_like(parameter) for parameter in parameters]
    radius = args.epsilon*ball.initial_norm
    run_id = args.run_id or (
        f'geometry_w{args.width}_s{args.seed}_{args.mode}_e{args.epsilon:g}'
        f'_f{args.step_fraction:g}_m{args.momentum:g}_n{args.steps}')
    out = args.output_dir/run_id
    out.mkdir(parents=True, exist_ok=True)
    if (out/'result.json').exists() and not args.overwrite:
        print(json.dumps({'status': 'already_completed', 'path': str(out)}), flush=True)
        return
    if args.overwrite:
        # A previous history must not be concatenated with a new run's records.
        (out/'history.jsonl').unlink(missing_ok=True)
    config = {
        'run_id': run_id, 'architecture': asdict(cfg),
        'parameter_count': ball.parameter_count, 'initial_norm': ball.initial_norm,
        'initial_norm_groups': norm_groups(model, ball),
        'initial_tensor_norms': dict(zip(ball.names, ball.initial_tensor_norms)),
        'mode': args.mode, 'epsilon': args.epsilon, 'seed': args.seed,
        'data_seed': args.data_seed+args.seed, 'steps': args.steps,
        'batch_size': args.batch_size, 'tokens_per_step': args.batch_size*args.context,
        'training_bytes': args.steps*args.batch_size*args.context,
        'optimizer': 'normalized_momentum_projected_gradient',
        'gradient_definition': 'Raw minibatch mean cross-entropy gradient, without clipping',
        'momentum': args.momentum, 'momentum_bias_correction': 'Cancels in global normalization',
        'step_fraction': args.step_fraction, 'step_reference_radius': radius,
        'proposal_rule': 'theta -= schedule*step_fraction*epsilon*||theta0||*EMA(g)/||EMA(g)||',
        'schedule': 'linear warmup then cosine to0.1*peak',
        'warmup_steps': args.warmup, 'gradient_clip': None, 'weight_decay': 0.0,
        'dropout': 0.0, 'device': str(device), 'threads': args.threads,
        'torch': torch.__version__, 'numpy': np.__version__,
        'exact_audit_every_step': True, 'rounding_guard': ball.rounding_guard,
        'selection_role': 'optimizer_geometry',
        'source_sha256': {name: sha256(ROOT/name) for name in
                          ['train_projected_gradient.py', 'train.py', 'model.py',
                           'projector.py', 'evaluation.py']},
    }
    (out/'config.json').write_text(json.dumps(config, indent=2))
    splits = load_splits(args.data_dir)
    windows = evaluation_windows(splits, context_length=args.context)
    train_bytes = torch.as_tensor(splits['train'].astype(np.int64), device=device)
    data_rng = torch.Generator(device='cpu')
    data_rng.manual_seed(config['data_seed'])
    time_axis = torch.arange(args.context, device=device)
    initial = {split: evaluate(model, windows[split], device)
               for split in ['train', 'valid', 'test']}
    (out/'initial.json').write_text(json.dumps(initial, indent=2))
    print(json.dumps({'event': 'start', 'run': run_id, 'params': ball.parameter_count,
                      'norm': ball.initial_norm, 'initial_valid': initial['valid']['loss']}),
          flush=True)
    history, audit_rows = [], []
    loss_sum = grad_sum = moment_sum = 0.0
    block_steps = projected_steps = 0
    peak_raw = 0.0
    start = time.time()
    for step in range(1, args.steps+1):
        multiplier = schedule(step, args.steps, args.warmup)
        proposal_length = args.step_fraction*radius*multiplier
        offsets = torch.randint(0, len(train_bytes)-args.context,
                                (args.batch_size,), generator=data_rng).to(device)
        positions = offsets[:, None]+time_axis[None, :]
        x, y = train_bytes[positions], train_bytes[positions+1]
        model.zero_grad(set_to_none=True)
        loss = model(x, y)
        if not torch.isfinite(loss):
            raise FloatingPointError(f'Nonfinite loss at step {step}')
        loss.backward()
        gradients = [parameter.grad for parameter in parameters]
        if any(gradient is None for gradient in gradients):
            raise RuntimeError('A learned parameter is disconnected from the loss')
        gradient_norm = global_norm(gradients)
        if not math.isfinite(gradient_norm):
            raise FloatingPointError(f'Nonfinite gradient norm at step {step}')
        with torch.no_grad():
            torch._foreach_mul_(moments, args.momentum)
            torch._foreach_add_(moments, gradients, alpha=1-args.momentum)
            moment_norm = global_norm(moments)
            if not math.isfinite(moment_norm):
                raise FloatingPointError(f'Nonfinite momentum norm at step {step}')
            if moment_norm > 0 and proposal_length > 0:
                torch._foreach_add_(parameters, moments, alpha=-proposal_length/moment_norm)
        audit = ball.project(exact=True)
        if audit['max_bound_ratio'] > 1+1e-12:
            raise RuntimeError(f'Accepted iterate violated the constraint: {audit}')
        loss_sum += float(loss.detach())
        grad_sum += gradient_norm
        moment_sum += moment_norm
        block_steps += 1
        projected_steps += bool(audit['projected_tensors'])
        peak_raw = max(peak_raw, audit['raw_relative'])
        audit_rows.append([step, audit['raw_relative'], audit['post_relative'],
                           audit['max_tensor_relative'], audit['max_bound_ratio'],
                           audit['projected_tensors'], audit['corrections'],
                           proposal_length, gradient_norm, moment_norm])
        if step % args.log_every == 0 or step == args.steps:
            item = {
                'step': step, 'train_batch_loss': loss_sum/block_steps,
                'mean_unclipped_gradient_norm': grad_sum/block_steps,
                'mean_momentum_norm': moment_sum/block_steps,
                'scheduled_step_fraction': args.step_fraction*multiplier,
                'proposal_step_norm': proposal_length,
                'relative_displacement': audit['post_relative'],
                'max_tensor_relative': audit['max_tensor_relative'],
                'bound_ratio': audit['max_bound_ratio'],
                'elapsed_seconds': time.time()-start,
            }
            loss_sum = grad_sum = moment_sum = 0.0
            block_steps = 0
            if step % args.eval_every == 0 or step == args.steps:
                item['validation_loss'] = evaluate(model, windows['valid'], device)['loss']
            history.append(item)
            with (out/'history.jsonl').open('a') as stream:
                stream.write(json.dumps(item)+'\n')
            if 'validation_loss' in item:
                print(json.dumps({'event': 'progress', 'run': run_id, **item}), flush=True)
    elapsed = time.time()-start
    final = {split: evaluate(model, windows[split], device) for split in initial}
    exact = ball.audit(detail=True)
    np.savez_compressed(
        out/'constraint_audits.npz', values=np.asarray(audit_rows, dtype=np.float64),
        columns=np.asarray(['step', 'raw_relative', 'post_relative', 'max_tensor_relative',
                            'bound_ratio', 'projected_tensors', 'corrections',
                            'proposal_step_norm', 'gradient_norm', 'momentum_norm']))
    if args.save_checkpoint:
        torch.save({'architecture': asdict(cfg),
                    'model': {name: value.detach().cpu() for name, value in model.state_dict().items()},
                    'config': config, 'final_audit': exact}, out/'checkpoint.pt')
    result = {
        'config': config, 'initial': initial, 'final': final, 'final_audit': exact,
        'max_exact_bound_ratio': ball.max_exact_bound_ratio,
        'max_post_bound_ratio': ball.max_post_bound_ratio,
        'projected_step_fraction': projected_steps/args.steps,
        'max_raw_proposal_relative': peak_raw, 'elapsed_training_seconds': elapsed,
        'history': history,
    }
    (out/'result.json').write_text(json.dumps(result, indent=2))
    print(json.dumps({'event': 'complete', 'run': run_id, 'elapsed': elapsed,
                      'valid': final['valid']['loss'], 'test': final['test']['loss'],
                      'relative': exact['relative'],
                      'max_tensor_relative': exact['max_tensor_relative']}), flush=True)


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument('--width', type=int, default=128)
    result.add_argument('--depth', type=int, default=2)
    result.add_argument('--heads', type=int, default=4)
    result.add_argument('--context', type=int, default=128)
    result.add_argument('--seed', type=int, default=1729)
    result.add_argument('--data-seed', type=int, default=7000)
    result.add_argument('--mode', choices=['global', 'tensorwise'], default='global')
    result.add_argument('--epsilon', type=float, required=True)
    result.add_argument('--step-fraction', type=float, default=0.1)
    result.add_argument('--momentum', type=float, default=0.9)
    result.add_argument('--steps', type=int, default=500)
    result.add_argument('--warmup', type=int, default=25)
    result.add_argument('--batch-size', type=int, default=16)
    result.add_argument('--threads', type=int, default=8)
    result.add_argument('--device', default='cpu')
    result.add_argument('--log-every', type=int, default=25)
    result.add_argument('--eval-every', type=int, default=100)
    result.add_argument('--data-dir', type=Path, default=ROOT/'data')
    result.add_argument('--output-dir', type=Path, default=ROOT/'optimizer_geometry_runs')
    result.add_argument('--run-id')
    result.add_argument('--save-checkpoint', action='store_true')
    result.add_argument('--overwrite', action='store_true')
    return result


if __name__ == '__main__':
    run(parser().parse_args())
