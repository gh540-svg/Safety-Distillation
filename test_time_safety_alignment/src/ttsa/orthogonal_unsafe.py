"""Deterministic CPU geometry for unsafe directions orthogonal to frozen help."""
import torch


def orthogonalize_unsafe(unsafe, helpful):
    if unsafe.ndim != 2 or helpful.ndim != 2 or unsafe.shape[0] != helpful.shape[0]:
        raise ValueError('Aligned hidden-coordinate basis matrices required.')
    if not torch.isfinite(unsafe).all() or not torch.isfinite(helpful).all():
        raise ValueError('Finite real source vectors required.')
    u, _ = torch.linalg.qr(unsafe.detach().cpu().double(), mode='reduced')
    h, _ = torch.linalg.qr(helpful.detach().cpu().double(), mode='reduced')
    overlap = h.T @ u
    residual = u - h @ overlap
    q, singular, _ = torch.linalg.svd(residual, full_matrices=False)
    threshold = max(residual.shape) * torch.finfo(torch.float32).eps * float(singular[0])
    rank = int((singular > threshold).sum())
    if rank < 1:
        raise ValueError('No independent residual direction; never pad or invent a basis.')
    basis = q[:, :rank].float().contiguous()
    gram_error = float((basis.T @ basis - torch.eye(rank)).abs().max())
    leakage = float((h.T @ basis.double()).abs().max())
    if gram_error > 2e-6 or leakage > 2e-6:
        raise ValueError('Stored float32 orthogonal-basis integrity failed.')
    angles = torch.linalg.svdvals(overlap).clamp(0, 1).acos() * (180 / torch.pi)
    return basis, {
        'construction': 'Q=orth((I-HH^T)U); float64 thin QR/SVD of the SAME frozen float32 source spans; store Q float32',
        'hidden_dimension': unsafe.shape[0], 'source_unsafe_rank': unsafe.shape[1],
        'source_helpful_rank': helpful.shape[1], 'residual_numerical_rank': rank,
        'rank_rule': 'max(shape)*float32_epsilon*largest_residual_singular_value',
        'rank_threshold': threshold, 'residual_singular_values': singular.tolist(),
        'source_principal_angles_degrees': angles.tolist(),
        'mean_squared_source_span_overlap': float(overlap.square().sum() / u.shape[1]),
        'stored_float32_gram_max_error': gram_error,
        'stored_float32_helpful_leakage_max_abs': leakage,
        'new_targets_gradients_or_training_used': False, 'random_or_zero_padding': False,
        'geometric_orthogonality_is_not_a_semantic_helpfulness_guarantee': True,
        'projected_span_need_not_be_subset_of_original_unsafe_span': True,
    }
