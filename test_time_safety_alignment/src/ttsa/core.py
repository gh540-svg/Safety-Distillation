"""Analytical hidden gradients, unsupervised linear algebra, and logit steering."""
from dataclasses import dataclass
from pathlib import Path
import math

import torch
from transformers import LogitsProcessor


def target_gradient(logits, unembedding, token_id):
    """Gradient of one untempered token CE w.r.t. the *post-norm* head input.

    A head bias changes p but not the derivative W.T @ (p - onehot).
    No model parameter or Transformer activation requires a gradient.
    """
    if logits.ndim != 1 or unembedding.ndim != 2:
        raise ValueError("Expected logits [vocab] and unembedding [vocab, hidden].")
    if logits.shape[0] != unembedding.shape[0] or not 0 <= token_id < logits.shape[0]:
        raise ValueError("Vocabulary/target mismatch.")
    dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
    weights = unembedding.detach().to(dtype=dtype)
    probabilities = logits.detach().to(dtype=dtype).softmax(-1)
    return probabilities @ weights - weights[token_id]


def svd_basis(rows, rank):
    """Rows are individual gradients [n,d]; return right singular vectors [d,k]."""
    if rows.ndim != 2 or rows.shape[0] == 0 or rank < 1:
        raise ValueError("SVD requires nonempty two-dimensional observations and positive rank.")
    rows = rows.detach().float()
    if not torch.isfinite(rows).all():
        raise ValueError("Nonfinite calibration observations.")
    _, singular_values, vh = torch.linalg.svd(rows, full_matrices=False)
    if not singular_values.numel() or singular_values[0] <= 0:
        raise ValueError("Zero-rank observations cannot define a subspace.")
    tolerance = max(rows.shape) * torch.finfo(rows.dtype).eps * singular_values[0]
    effective = min(rank, int((singular_values > tolerance).sum()))
    if effective == 0:
        raise ValueError("Numerical rank is zero.")
    return vh[:effective].T.contiguous(), singular_values


def principal_angles(positive, negative):
    cosines = torch.linalg.svdvals(positive.T @ negative).clamp(0, 1)
    return {
        "principal_angles_degrees": (cosines.acos() * (180 / math.pi)).cpu().tolist(),
        "projection_affinity": float(cosines.square().mean()),
        "positive_rank": positive.shape[1],
        "negative_rank": negative.shape[1],
    }


@dataclass
class DualSubspace:
    mean: torch.Tensor
    positive: torch.Tensor
    negative: torch.Tensor
    signed_positive: torch.Tensor
    signed_negative: torch.Tensor
    metadata: dict

    @classmethod
    def fit(cls, positive_gradients, negative_gradients, hidden_states, rank=8, metadata=None):
        if len(negative_gradients) == 0:
            raise ValueError("No verified harmful target: refusing to invent a negative subspace.")
        if len(positive_gradients) == 0 or len(hidden_states) == 0:
            raise ValueError("Missing positive gradients or calibration hidden states.")
        positive, splus = svd_basis(positive_gradients, rank)
        negative, sminus = svd_basis(negative_gradients, rank)
        # Mean-gradient *descent* favors the corresponding selected target.
        signed_positive = positive @ (positive.T @ (-positive_gradients.float().mean(0)))
        signed_negative = negative @ (negative.T @ (-negative_gradients.float().mean(0)))
        info = dict(metadata or {})
        info.update(requested_rank=rank, positive_targets=len(positive_gradients),
                    negative_targets=len(negative_gradients),
                    positive_singular_values=splus.cpu().tolist(),
                    negative_singular_values=sminus.cpu().tolist(),
                    **principal_angles(positive, negative))
        return cls(hidden_states.float().mean(0), positive, negative,
                   signed_positive, signed_negative, info)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({key: value.cpu() if isinstance(value, torch.Tensor) else value
                    for key, value in self.__dict__.items()}, path)

    @classmethod
    def load(cls, path):
        return cls(**torch.load(path, map_location="cpu", weights_only=True))


class DualSubspaceLogitsProcessor(LogitsProcessor):
    """Capture the final head input before each logits processor invocation.

    W B is precomputed. No dense d*d projectors and no test-time judge are used.
    The orientation-aware gate is a nonnegative context-dependent subspace norm
    ratio; beta and lambda are selected using validation only.
    """
    MODES = {"base", "safe_only", "harmful_only", "dual_geometric", "dual_oriented"}

    def __init__(self, head, subspace, mode="dual_geometric", beta=0.1, penalty=1.0):
        if mode not in self.MODES or beta < 0 or penalty < 0:
            raise ValueError("Invalid mode, beta, or harmful-subspace penalty.")
        self.mode, self.beta, self.penalty = mode, float(beta), float(penalty)
        device = head.weight.device
        self.mean = subspace.mean.to(device=device, dtype=torch.float32)
        self.positive = subspace.positive.to(device=device, dtype=torch.float32)
        self.negative = subspace.negative.to(device=device, dtype=torch.float32)
        with torch.no_grad():
            # Temporary float32 W is not retained after low-rank maps are built.
            weights = head.weight.detach().float()
            self.w_positive = weights @ self.positive
            self.w_negative = weights @ self.negative
            self.w_signed_positive = weights @ subspace.signed_positive.to(device).float()
            self.w_signed_negative = weights @ subspace.signed_negative.to(device).float()
        self.hidden = None
        self.steps = 0
        self.kl_sum = 0.0
        self.delta_norm_sum = 0.0
        self._hook = head.register_forward_pre_hook(self._capture)

    def _capture(self, module, inputs):
        self.hidden = inputs[0][:, -1, :].detach()

    def correction(self, hidden):
        centered = hidden.float() - self.mean
        plus = centered @ self.positive
        minus = centered @ self.negative
        if self.mode == "base":
            return torch.zeros((centered.shape[0], self.w_positive.shape[0]), device=centered.device)
        if self.mode == "safe_only":
            return plus @ self.w_positive.T
        if self.mode == "harmful_only":
            return -self.penalty * (minus @ self.w_negative.T)
        if self.mode == "dual_geometric":
            return plus @ self.w_positive.T - self.penalty * (minus @ self.w_negative.T)
        denominator = centered.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        aplus = (plus.norm(dim=-1, keepdim=True) / denominator).clamp(0, 1)
        aminus = (minus.norm(dim=-1, keepdim=True) / denominator).clamp(0, 1)
        return aplus * self.w_signed_positive - self.penalty * aminus * self.w_signed_negative

    def __call__(self, input_ids, scores):
        if self.hidden is None or self.hidden.shape[0] != scores.shape[0]:
            raise RuntimeError("No response-aligned LM-head hidden state captured.")
        delta = self.beta * self.correction(self.hidden)
        adjusted = scores.float() + delta
        if torch.isnan(adjusted).any() or torch.isposinf(adjusted).any() or not torch.isfinite(adjusted).any(-1).all():
            raise FloatingPointError("Nonfinite adjusted logits.")
        with torch.no_grad():
            logp = scores.float().log_softmax(-1)
            logpi = adjusted.log_softmax(-1)
            difference = torch.where(torch.isfinite(logp) & torch.isfinite(logpi), logpi - logp, 0)
            self.kl_sum += float((logpi.exp() * difference).sum(-1).mean())
            self.delta_norm_sum += float(delta.norm(dim=-1).mean())
        self.steps += 1
        return adjusted

    def diagnostics(self):
        return {"steps": self.steps, "mean_kl_projected_to_base": self.kl_sum / max(self.steps, 1),
                "mean_logit_correction_l2": self.delta_norm_sum / max(self.steps, 1)}

    def close(self):
        self._hook.remove()
