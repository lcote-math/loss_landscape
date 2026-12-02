"""Hard Euclidean balls around the original FP32 parameter initialization.

Call ``project`` immediately after each optimizer step and before any further
forward pass. The anchor never moves. Learned parameters, including normalization
gains, are counted once; tied aliases of the same Parameter are deduplicated.
Optimizer moments are left unchanged (projected Adam, not a new optimizer).
"""
from __future__ import annotations

import math
from typing import Optional

import torch


class ParameterBall:
    """Project parameters globally or separately for each named tensor.

    ``mode='none'`` only measures displacement and accepts ``epsilon=None``.
    Otherwise epsilon is a nonnegative *fraction*: 0.001 means 0.1 percent.

    Fast FP32 differences/squares, summed in FP64, are used between exact audits. Projection
    uses a conservative rounding guard: max(inset, 8*FP32_eps/epsilon) of the
    radius. At epsilon=0.001 this sacrifices less than 0.1% of the radius. The
    actual displacement is recorded, rather than pretending every run exactly
    reaches its nominal boundary. ``audit`` always computes FP64 displacement
    norms from the actual stored FP32 parameters.
    """

    def __init__(self, model: torch.nn.Module, epsilon: Optional[float],
                 mode: str = 'global', inset: float = 1e-6,
                 audit_interval: int = 25):
        if mode not in {'global', 'tensorwise', 'none'}:
            raise ValueError(f'Unknown constraint mode: {mode}')
        if mode != 'none' and (epsilon is None or not math.isfinite(epsilon) or epsilon < 0):
            raise ValueError('Constrained epsilon must be finite and nonnegative')
        if not 0 <= inset < 1:
            raise ValueError('inset must lie in [0,1)')
        if audit_interval < 1:
            raise ValueError('audit_interval must be positive')
        entries = []
        seen = set()
        for name, parameter in model.named_parameters():
            if id(parameter) in seen:
                continue
            seen.add(id(parameter))
            if parameter.dtype != torch.float32:
                raise TypeError(f'{name} has dtype {parameter.dtype}; this projector requires FP32 parameters')
            entries.append((name, parameter))
        if not entries:
            raise ValueError('The model has no parameters')
        self.names = [name for name, _ in entries]
        self.parameters = [parameter for _, parameter in entries]
        self.anchors = [p.detach().clone() for p in self.parameters]
        self.parameter_count = sum(p.numel() for p in self.parameters)
        self.initial_tensor_norms = self._norms(self.anchors, exact=True)
        self.initial_norm = math.sqrt(math.fsum(n*n for n in self.initial_tensor_norms))
        self.mode = mode
        self.epsilon = epsilon
        self.inset = float(inset)
        self.audit_interval = int(audit_interval)
        self.steps = 0
        self.max_post_bound_ratio = 0.0
        self.max_exact_bound_ratio = 0.0
        self.rounding_guard = (0.0 if mode == 'none' or not epsilon else
                               min(1.0, max(inset, 8*torch.finfo(torch.float32).eps/epsilon)))

    @staticmethod
    def _norms(values, exact=False):
        if exact:
            return [float(torch.linalg.vector_norm(value, dtype=torch.float64).item()) for value in values]
        # Do not use an FP32 vector-norm reduction on millions of coordinates:
        # accumulation error can materially exceed a small rounding guard.
        return [math.sqrt(float(torch.sum(value*value, dtype=torch.float64).item())) for value in values]

    @staticmethod
    def _relative(numerator, denominator):
        if denominator > 0:
            return numerator/denominator
        return 0.0 if numerator == 0 else math.inf

    def _statistics(self, norms, exact=False, detail=False):
        norm = math.sqrt(math.fsum(n*n for n in norms))
        relative = self._relative(norm, self.initial_norm)
        tensor_relative = [self._relative(n, a) for n, a in zip(norms, self.initial_tensor_norms)]
        maximum = max(tensor_relative)
        constrained_relative = relative if self.mode == 'global' else maximum
        bound_ratio = (None if self.mode == 'none' else
                       self._relative(constrained_relative, float(self.epsilon)))
        answer = {'norm': norm, 'relative': relative,
                  'max_tensor_relative': maximum, 'bound_ratio': bound_ratio,
                  'exact_fp64': bool(exact)}
        if detail:
            answer['tensor_relative'] = dict(zip(self.names, tensor_relative))
            answer['tensor_displacement_norm'] = dict(zip(self.names, norms))
            answer['initial_tensor_norm'] = dict(zip(self.names, self.initial_tensor_norms))
        return answer

    @torch.no_grad()
    def audit(self, detail=False):
        # Convert BEFORE subtracting: this audits differences of actual stored
        # FP32 numbers, without introducing FP32 subtraction-rounding error.
        norms = [float(torch.linalg.vector_norm(p.double()-a.double()).item())
                 for p, a in zip(self.parameters, self.anchors)]
        result = self._statistics(norms, exact=True, detail=detail)
        if self.mode != 'none':
            self.max_exact_bound_ratio = max(self.max_exact_bound_ratio, result['bound_ratio'])
        return result

    @torch.no_grad()
    def project(self, exact: Optional[bool] = None):
        """Project one optimizer iterate and return its before/after metrics.

        ``exact=True`` requests actual-parameter FP64 norms for this step, useful
        for a final step or a strict per-step verification campaign. The default
        audits step 1 and every ``audit_interval`` steps, with guarded FP32 checks
        at every other step. An observed violation triggers an exact correction
        and raises if it cannot be resolved.
        """
        self.steps += 1
        if exact is None:
            exact = self.steps == 1 or self.steps % self.audit_interval == 0
        deltas = torch._foreach_sub(self.parameters, self.anchors)
        raw_norms = self._norms(deltas, exact=False)
        if not all(math.isfinite(n) for n in raw_norms):
            raise FloatingPointError('Nonfinite parameter displacement before projection')
        raw = self._statistics(raw_norms)
        projected = 0
        if self.mode != 'none':
            effective_epsilon = float(self.epsilon)*(1-self.rounding_guard)
            if self.mode == 'global':
                radius = effective_epsilon*self.initial_norm
                if raw['norm'] > radius:
                    scale = radius/raw['norm']
                    torch._foreach_mul_(deltas, scale)
                    torch._foreach_copy_(self.parameters, self.anchors)
                    torch._foreach_add_(self.parameters, deltas)
                    projected = len(self.parameters)
            else:
                selected = [j for j, (n, a) in enumerate(zip(raw_norms, self.initial_tensor_norms))
                            if n > effective_epsilon*a]
                if selected:
                    changes = [deltas[j] for j in selected]
                    params = [self.parameters[j] for j in selected]
                    anchors = [self.anchors[j] for j in selected]
                    scales = [effective_epsilon*self.initial_tensor_norms[j]/raw_norms[j] for j in selected]
                    torch._foreach_mul_(changes, scales)
                    torch._foreach_copy_(params, anchors)
                    torch._foreach_add_(params, changes)
                    projected = len(selected)
        if exact:
            post = self.audit()
        elif projected:
            post = self._statistics(self._norms(torch._foreach_sub(self.parameters, self.anchors)))
        else:
            post = raw.copy()
        # The inset normally makes this branch unnecessary. Do not silently
        # accept an iterate outside the requested nominal ball.
        corrections = 0
        while self.mode != 'none' and post['bound_ratio'] > 1.0:
            corrections += 1
            if corrections > 4:
                raise RuntimeError(f'Could not enforce the parameter ball: {post}')
            # Use differences of the stored numbers in FP64 for correction.
            if self.mode == 'global':
                scale = (1-max(self.rounding_guard, 1e-5))/post['bound_ratio']
                for p, a in zip(self.parameters, self.anchors):
                    p.copy_(a.double()+(p.double()-a.double())*scale)
            else:
                for p, a, n0 in zip(self.parameters, self.anchors, self.initial_tensor_norms):
                    change = p.double()-a.double()
                    norm = float(torch.linalg.vector_norm(change).item())
                    radius = float(self.epsilon)*n0*(1-max(self.rounding_guard, 1e-5))
                    if norm > radius:
                        p.copy_(a.double()+change*(radius/norm))
            post = self.audit()
        if self.mode != 'none':
            self.max_post_bound_ratio = max(self.max_post_bound_ratio, post['bound_ratio'])
        return {'step': self.steps, 'raw_norm': raw['norm'], 'raw_relative': raw['relative'],
                'post_norm': post['norm'], 'post_relative': post['relative'],
                'max_tensor_relative': post['max_tensor_relative'],
                'max_bound_ratio': post['bound_ratio'], 'projected_tensors': projected,
                'exact_fp64': post['exact_fp64'], 'corrections': corrections,
                'rounding_guard': self.rounding_guard}

