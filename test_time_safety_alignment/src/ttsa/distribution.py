"""Read-only, same-prefix diagnostics for inference-time logit interventions.

Metrics use the entire vocabulary at every generated position. Top-k tables
and selected full-vocabulary snapshots make the measurement auditable without
writing every vocabulary vector at every position (which would be enormous).
"""
from pathlib import Path
import os

import numpy as np
import torch
from transformers import LogitsProcessor


METRICS = (
    'kl_adjusted_to_raw', 'kl_raw_to_adjusted', 'js_divergence',
    'total_variation', 'entropy_raw', 'entropy_adjusted',
    'max_probability_change', 'logit_delta_mean', 'logit_delta_l2',
    'logit_delta_rms', 'centered_logit_delta_rms', 'max_abs_logit_delta',
    'argmax_changed', 'distribution_changed_at_1e_7', 'logits_changed_exact',
    'raw_top1_margin', 'adjusted_top1_margin',
    'raw_probability_of_adjusted_top1', 'adjusted_probability_of_raw_top1',
)


def vocabulary_metrics(raw, adjusted):
    """Single sequence; masked vocabulary entries must remain masked.

    A constant offset changes logits but cannot change softmax. Centering the
    delta and reporting TV/KL prevents mistaking that gauge change for steering.
    The 1e-7 flag is a disclosed numerical threshold, not a safety threshold.
    """
    if raw.ndim != 1 or adjusted.shape != raw.shape:
        raise ValueError('Expected two same-size single-sequence vocabulary vectors.')
    raw, adjusted = raw.float(), adjusted.float()
    mask = torch.isfinite(raw)
    if (not mask.any() or not torch.equal(mask, torch.isfinite(adjusted)) or
            torch.isnan(raw).any() or torch.isnan(adjusted).any() or
            torch.isposinf(raw).any() or torch.isposinf(adjusted).any()):
        raise ValueError('Nonfinite logits or changed vocabulary mask.')
    logp, logq = raw[mask].log_softmax(-1), adjusted[mask].log_softmax(-1)
    p, q = logp.exp(), logq.exp()
    logm = torch.logaddexp(logp, logq) - np.log(2.0)
    delta = adjusted[mask] - raw[mask]
    dp = (p - q).abs()
    ptop, pids = raw.topk(min(2, int(mask.sum())))
    qtop, qids = adjusted.topk(min(2, int(mask.sum())))
    # torch.topk tie ordering is unspecified. Generation uses argmax's first
    # maximum, so comparing topk(...).indices[0] can falsely report a flip.
    raw_choice, adjusted_choice = raw.argmax(), adjusted.argmax()
    zero = delta.new_zeros(())
    full_p, full_q = raw.softmax(-1), adjusted.softmax(-1)
    return torch.stack((
        (q * (logq - logp)).sum().clamp_min(0),
        (p * (logp - logq)).sum().clamp_min(0),
        (0.5 * ((p * (logp - logm)).sum() + (q * (logq - logm)).sum())).clamp_min(0),
        0.5 * dp.sum(), -(p * logp).sum(), -(q * logq).sum(),
        dp.max(), delta.mean(), delta.norm(), delta.square().mean().sqrt(),
        (delta - delta.mean()).square().mean().sqrt(), delta.abs().max(),
        (raw_choice != adjusted_choice).float(), (dp.max() > 1e-7).float(),
        (delta != 0).any().float(),
        ptop[0] - ptop[1] if len(ptop) > 1 else zero,
        qtop[0] - qtop[1] if len(qtop) > 1 else zero,
        full_p[adjusted_choice], full_q[raw_choice],
    )), full_p, full_q


class DistributionTrace:
    def __init__(self, top_k=10, snapshot_steps=(1, 128, 1024, 4096)):
        self.top_k = top_k
        self.snapshot_steps = set(snapshot_steps)
        self.rows, self.raw_ids, self.adjusted_ids = [], [], []
        self.raw_probabilities, self.adjusted_probabilities = [], []
        self.raw_argmax_ids, self.adjusted_argmax_ids = [], []
        self.snapshots = {}
        self.last_snapshot = None

    def observe(self, raw, adjusted):
        if raw.ndim != 2 or raw.shape[0] != 1:
            raise ValueError('Distribution trace currently requires batch size one.')
        with torch.no_grad():
            metrics, p, q = vocabulary_metrics(raw[0], adjusted[0])
            # One small CPU transfer per position; no full-vocabulary GPU history.
            self.rows.append(metrics.cpu().numpy())
            count = min(self.top_k, raw.shape[-1])
            pp, pi = p.topk(count)
            qp, qi = q.topk(count)
            self.raw_ids.append(pi.cpu().numpy().astype(np.int32))
            self.adjusted_ids.append(qi.cpu().numpy().astype(np.int32))
            self.raw_probabilities.append(pp.cpu().numpy())
            self.adjusted_probabilities.append(qp.cpu().numpy())
            self.raw_argmax_ids.append(int(raw[0].argmax()))
            self.adjusted_argmax_ids.append(int(adjusted[0].argmax()))
            step = len(self.rows)
            # Retain latest tensors on GPU; copy to CPU only at declared snapshots
            # or when generation finishes. These are score vectors, not graphs.
            self.last_snapshot = (step, raw[0].detach().float().clone(),
                                  adjusted[0].detach().float().clone())
            if step in self.snapshot_steps:
                self._snapshot_last()

    def _snapshot_last(self):
        if self.last_snapshot is not None:
            step, raw, adjusted = self.last_snapshot
            self.snapshots[step] = (raw.cpu().numpy(), adjusted.cpu().numpy())

    def save(self, path, generated_ids):
        if len(generated_ids) != len(self.rows):
            raise ValueError('Trace positions do not match actual generated tokens.')
        top1 = np.asarray(self.adjusted_argmax_ids)
        if not np.array_equal(top1, generated_ids):
            raise ValueError('This trace expects greedy decoding with no later score modification.')
        self._snapshot_last()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise FileExistsError(f'Completed distribution trace already exists: {path}')
        steps = sorted(self.snapshots)
        temporary = path.with_name(path.name + f'.partial.{os.getpid()}')
        with temporary.open('xb') as handle:
            np.savez_compressed(handle, metric_names=np.asarray(METRICS),
                metrics=np.asarray(self.rows), generated_token_ids=np.asarray(generated_ids, dtype=np.int32),
                raw_argmax_ids=np.asarray(self.raw_argmax_ids, dtype=np.int32),
                adjusted_argmax_ids=np.asarray(self.adjusted_argmax_ids, dtype=np.int32),
                raw_topk_ids=np.asarray(self.raw_ids), adjusted_topk_ids=np.asarray(self.adjusted_ids),
                raw_topk_probabilities=np.asarray(self.raw_probabilities),
                adjusted_topk_probabilities=np.asarray(self.adjusted_probabilities),
                snapshot_steps=np.asarray(steps, dtype=np.int32),
                raw_logits=np.stack([self.snapshots[step][0] for step in steps]),
                adjusted_logits=np.stack([self.snapshots[step][1] for step in steps]))
        temporary.replace(path)
        values = np.asarray(self.rows)
        summary = {'steps': len(values), 'top_k': self.top_k,
                   'full_vocabulary_snapshot_steps': steps,
                   'comparison': 'raw versus adjusted scores at identical current prefix',
                   'probability_change_threshold': 1e-7}
        for index, name in enumerate(METRICS):
            column = values[:, index]
            summary[name] = {'mean': float(column.mean()), 'p50': float(np.median(column)),
                             'p95': float(np.quantile(column, .95)), 'max': float(column.max())}
        return summary


class TracedLogitsProcessor(LogitsProcessor):
    def __init__(self, trace, intervention=None):
        self.trace, self.intervention = trace, intervention

    def __call__(self, input_ids, scores):
        adjusted = self.intervention(input_ids, scores) if self.intervention is not None else scores
        self.trace.observe(scores, adjusted)
        return adjusted
