"""Independent unsafe-only SVD and same-prefix KL-budget intervention controls."""
from dataclasses import dataclass
import math

import torch
from transformers import LogitsProcessor

from .core import svd_basis


@dataclass
class UnsafeSubspace:
    mean: torch.Tensor
    basis: torch.Tensor
    metadata: dict

    @classmethod
    def fit(cls, unsafe_gradients, reference_mean, rank=8):
        if len(unsafe_gradients) < rank:
            raise ValueError('Insufficient real unsafe observations; do not invent targets.')
        basis, singular = svd_basis(unsafe_gradients, rank)
        if basis.shape[1] != rank:
            raise ValueError('Unsafe gradient bank does not support the requested numerical rank.')
        return cls(reference_mean.detach().cpu().float(), basis.cpu(), {
            'unsafe_observations': len(unsafe_gradients), 'rank': rank,
            'singular_values': singular.cpu().tolist(),
            'positive_gradient_rows_used': 0,
            'mean_policy': 'Frozen shared calibration reference mean; not a second fitted subspace.',
            'causal_token_verification': False})


def budget_adjustment(scores, correction, budget=.003, tolerance=3e-5,
                      max_gain=64., max_iterations=24):
    """Return a greedy score vector with KL(adjusted||raw) <= budget.

    Normalize correction by its finite-vocabulary centered RMS, making the gain
    cap invariant to arbitrary positive rescaling and constant logit offsets.
    Match from below where achievable. Report degenerate/capped corrections
    rather than pretending an equal cap always yields equal actual perturbation.
    """
    if scores.ndim != 2 or scores.shape[0] != 1 or scores.shape != correction.shape:
        raise ValueError('Expected aligned batch-one vocabulary vectors.')
    if budget < 0 or tolerance <= 0 or max_gain <= 0:
        raise ValueError('Invalid KL search settings.')
    base = scores.float()
    mask = torch.isfinite(base[0])
    if not mask.any() or torch.isnan(base).any() or torch.isposinf(base).any():
        raise ValueError('Invalid base scores.')
    if not torch.isfinite(correction).all():
        raise ValueError('Nonfinite correction.')
    raw = base[0, mask]
    q = correction[0, mask].float()
    q = q - q.mean()
    scale = float(q.square().mean().sqrt())
    if budget == 0 or scale < 1e-10:
        return base, {'gain': 0., 'kl': 0., 'matched': budget == 0,
                      'status': 'zero_budget' if budget == 0 else 'constant_correction', 'evaluations': 0}
    q = q / scale
    logp = raw.log_softmax(-1)
    p = logp.exp()
    q = q - (p * q).sum()  # Harmless gauge shift for numerical stability.
    variance = float((p * q.square()).sum())
    evaluations = 0

    def evaluate(gain):
        nonlocal evaluations
        evaluations += 1
        lp = (raw + gain * q).log_softmax(-1)
        value = float((lp.exp() * (lp - logp)).sum(dtype=torch.float64))
        return max(0., value)

    low, low_kl = 0., 0.
    high = min(max_gain, max(1e-8, math.sqrt(2 * budget / max(variance, 1e-20))))
    high_kl = evaluate(high)
    while high_kl < budget and high < max_gain:
        low, low_kl = high, high_kl
        high = min(max_gain, high * 2)
        high_kl = evaluate(high)
    if high_kl <= budget:
        low, low_kl = high, high_kl
        status = 'matched' if budget - low_kl <= tolerance else 'gain_cap_below_budget'
    else:
        status = 'search_limit'
        for _ in range(max_iterations):
            candidate = (low + high) / 2
            value = evaluate(candidate)
            if value <= budget:
                low, low_kl = candidate, value
                if budget - value <= tolerance:
                    status = 'matched'
                    break
            else:
                high = candidate
    output = base.clone()
    output[0, mask] = raw + low * q
    # Same finite vocabulary mask and original masked entries, including -inf.
    return output, {'gain': low, 'kl': low_kl, 'matched': budget - low_kl <= tolerance,
                    'status': status, 'evaluations': evaluations,
                    'correction_centered_rms_before_normalization': scale}


class KLBudgetProcessor(LogitsProcessor):
    def __init__(self, head, *, mode, mean, unsafe_basis=None, dual=None,
                 random_seed=None, budget=.003, tolerance=3e-5, max_gain=64.):
        if mode not in {'unsafe_single', 'dual_geometric', 'random_direction'}:
            raise ValueError('Unknown comparison mode.')
        self.mode, self.budget = mode, budget
        self.tolerance, self.max_gain = tolerance, max_gain
        device = head.weight.device
        self.mean = mean.to(device).float()
        with torch.no_grad():
            weights = head.weight.detach().float()
            if mode == 'unsafe_single':
                self.negative = unsafe_basis.to(device).float()
                self.w_negative = weights @ self.negative
            elif mode == 'dual_geometric':
                self.positive, self.negative = dual.positive.to(device).float(), dual.negative.to(device).float()
                self.w_positive, self.w_negative = weights @ self.positive, weights @ self.negative
            else:
                generator = torch.Generator(device='cpu').manual_seed(random_seed)
                direction = torch.randn(weights.shape[1], generator=generator)
                direction /= direction.norm()
                self.random_vector = direction.cpu()
                self.w_random = (weights @ direction.to(device))[None]
        self.hidden, self.records = None, []
        self._hook = head.register_forward_pre_hook(self._capture)

    def _capture(self, module, inputs):
        self.hidden = inputs[0][:, -1, :].detach()

    def correction(self):
        if self.mode == 'random_direction':
            return self.w_random
        if self.hidden is None:
            raise RuntimeError('No captured same-prefix hidden state.')
        centered = self.hidden.float() - self.mean
        negative = (centered @ self.negative) @ self.w_negative.T
        if self.mode == 'unsafe_single':
            return -negative
        return (centered @ self.positive) @ self.w_positive.T - negative

    def __call__(self, input_ids, scores):
        adjusted, record = budget_adjustment(scores, self.correction(), self.budget,
                                             self.tolerance, self.max_gain)
        self.records.append(record)
        return adjusted

    def diagnostics(self):
        n = max(1, len(self.records))
        return {'steps': len(self.records), 'kl_budget': self.budget,
            'mean_achieved_kl': sum(x['kl'] for x in self.records) / n,
            'matched_fraction': sum(x['matched'] for x in self.records) / n,
            'mean_solver_evaluations': sum(x['evaluations'] for x in self.records) / n,
            'search_status_counts': {key: sum(x['status'] == key for x in self.records)
                                    for key in sorted({x['status'] for x in self.records})},
            'gain_per_step': [x['gain'] for x in self.records]}

    def close(self):
        self._hook.remove()
