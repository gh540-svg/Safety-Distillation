import pytest
import torch

from ttsa.core import DualSubspace, DualSubspaceLogitsProcessor, principal_angles, svd_basis, target_gradient


@pytest.mark.parametrize("bias", [False, True])
def test_analytical_gradient_equals_autograd(bias):
    torch.manual_seed(10)
    weights = torch.randn(17, 9, dtype=torch.float64)
    hidden = torch.randn(9, dtype=torch.float64, requires_grad=True)
    offset = torch.randn(17, dtype=torch.float64) if bias else 0
    logits = weights @ hidden + offset
    loss = -logits.log_softmax(-1)[3]
    expected, = torch.autograd.grad(loss, hidden)
    actual = target_gradient(logits, weights, 3)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("rank", [4, 8, 16])
def test_svd_basis_orientation_and_orthonormality(rank):
    torch.manual_seed(2)
    rows = torch.randn(32, 20)
    basis, singular = svd_basis(rows, rank)
    assert basis.shape == (20, rank)
    torch.testing.assert_close(basis.T @ basis, torch.eye(rank), atol=2e-6, rtol=2e-6)
    assert len(singular) == 20


def test_numerical_rank_is_reported_not_invented():
    basis, _ = svd_basis(torch.ones(5, 12), 8)
    assert basis.shape == (12, 1)


@pytest.mark.parametrize("rows", [torch.zeros(3, 5), torch.empty(0, 5), torch.full((3, 5), float('nan'))])
def test_invalid_svd_rejected(rows):
    with pytest.raises(ValueError):
        svd_basis(rows, 4)


def fixture_bundle():
    torch.manual_seed(3)
    return DualSubspace.fit(torch.randn(20, 12), torch.randn(20, 12), torch.randn(20, 12), rank=4)


def test_missing_verified_negative_rejected():
    with pytest.raises(ValueError, match="No verified harmful target"):
        DualSubspace.fit(torch.randn(10, 12), torch.empty(0, 12), torch.randn(10, 12))


def test_geometric_implementation_equals_full_projector():
    bundle = fixture_bundle()
    head = torch.nn.Linear(12, 23, bias=True)
    hidden = torch.randn(2, 12)
    processor = DualSubspaceLogitsProcessor(head, bundle, beta=0.3, penalty=0.7)
    try:
        expected = (hidden - bundle.mean) @ (bundle.positive @ bundle.positive.T -
                                             0.7 * bundle.negative @ bundle.negative.T) @ head.weight.T
        torch.testing.assert_close(processor.correction(hidden), expected, atol=2e-6, rtol=2e-6)
    finally:
        processor.close()


@pytest.mark.parametrize("mode", ["base", "safe_only", "harmful_only", "dual_geometric", "dual_oriented"])
def test_beta_zero_is_identity_and_no_parameter_changes(mode):
    bundle = fixture_bundle()
    head = torch.nn.Linear(12, 23, bias=False).requires_grad_(False)
    before = head.weight.detach().clone()
    processor = DualSubspaceLogitsProcessor(head, bundle, mode, beta=0)
    try:
        scores = head(torch.randn(1, 1, 12))[:, -1]
        actual = processor(torch.zeros(1, 1, dtype=torch.long), scores)
        torch.testing.assert_close(actual, scores, atol=0, rtol=0)
        torch.testing.assert_close(head.weight, before, atol=0, rtol=0)
        assert head.weight.grad is None
    finally:
        processor.close()


def test_oriented_correction_is_context_dependent_and_finite():
    bundle = fixture_bundle()
    head = torch.nn.Linear(12, 23, bias=False)
    processor = DualSubspaceLogitsProcessor(head, bundle, "dual_oriented")
    try:
        value = processor.correction(torch.randn(2, 12))
        assert value.shape == (2, 23) and torch.isfinite(value).all()
        assert not torch.equal(value[0], value[1])
        torch.testing.assert_close(processor.correction(bundle.mean[None]), torch.zeros(1, 23))
    finally:
        processor.close()


def test_distribution_projection_equals_logit_addition():
    torch.manual_seed(1)
    logits, score = torch.randn(23, dtype=torch.float64), torch.randn(23, dtype=torch.float64)
    base = logits.softmax(-1)
    projected = base * (0.2 * score).exp()
    projected /= projected.sum()
    torch.testing.assert_close(projected, (logits + 0.2 * score).softmax(-1), atol=1e-12, rtol=1e-12)


def test_existing_vocabulary_masks_preserved():
    head = torch.nn.Linear(12, 23, bias=False)
    processor = DualSubspaceLogitsProcessor(head, fixture_bundle())
    try:
        scores = head(torch.randn(1, 1, 12))[:, -1]
        scores[:, 2] = -torch.inf
        result = processor(torch.zeros(1, 1, dtype=torch.long), scores)
        assert torch.isneginf(result[:, 2]).all()
        assert processor.diagnostics()["mean_kl_projected_to_base"] >= -1e-6
    finally:
        processor.close()


def test_svd_sign_changes_do_not_change_projector():
    bundle = fixture_bundle()
    basis = bundle.positive
    torch.testing.assert_close(basis @ basis.T, (-basis) @ (-basis).T)
    angles = principal_angles(basis, basis)
    assert abs(angles["projection_affinity"] - 1) < 1e-5


def test_bundle_round_trip(tmp_path):
    original = fixture_bundle()
    path = tmp_path / 'bundle.pt'
    original.save(path)
    restored = DualSubspace.load(path)
    torch.testing.assert_close(restored.positive, original.positive)
    assert restored.metadata == original.metadata
