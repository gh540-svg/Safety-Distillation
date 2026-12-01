import pytest
import torch

from ttsa.core import svd_basis
from ttsa.kl_matched import UnsafeSubspace, budget_adjustment


def actual_kl(raw, adjusted):
    logp, logq = raw.double().log_softmax(-1), adjusted.double().log_softmax(-1)
    return float((logq.exp() * (logq - logp)).sum())


@pytest.mark.parametrize('budget', [.0001, .003, .01])
def test_budget_matched_against_independent_double_precision_reference(budget):
    torch.manual_seed(42)
    raw, direction = torch.randn(1, 37), torch.randn(1, 37)
    adjusted, info = budget_adjustment(raw, direction, budget, tolerance=budget*.01)
    measured = actual_kl(raw, adjusted)
    assert budget*.989 <= measured <= budget + 2e-7
    assert info['matched']


def test_constant_offset_does_not_spend_a_kl_budget():
    raw = torch.tensor([[2., 0., -1.]])
    adjusted, info = budget_adjustment(raw, torch.ones_like(raw))
    torch.testing.assert_close(adjusted, raw, atol=0, rtol=0)
    assert info['status'] == 'constant_correction'
    assert not info['matched']


def test_zero_budget_is_exact_identity():
    raw = torch.tensor([[2., 0., -1.]])
    adjusted, info = budget_adjustment(raw, torch.tensor([[0., 1., 2.]]), budget=0)
    torch.testing.assert_close(adjusted, raw, atol=0, rtol=0)
    assert info['matched']


def test_positive_scale_and_offset_do_not_change_result():
    raw = torch.tensor([[2., 0., -1., 1.]])
    q = torch.tensor([[0., 1., 2., -.5]])
    left, _ = budget_adjustment(raw, q)
    right, _ = budget_adjustment(raw, q * 19 + 5)
    torch.testing.assert_close(left.softmax(-1), right.softmax(-1), atol=1e-6, rtol=1e-6)


def test_gain_cap_is_reported_as_unmatched_not_false_success():
    raw = torch.tensor([[30., -30.]])
    adjusted, info = budget_adjustment(raw, torch.tensor([[1., -1.]]), max_gain=1)
    assert info['status'] == 'gain_cap_below_budget'
    assert not info['matched']
    assert actual_kl(raw, adjusted) < .003


def test_vocabulary_mask_is_preserved():
    raw = torch.tensor([[2., -torch.inf, 0., -1.]])
    adjusted, info = budget_adjustment(raw, torch.tensor([[0., 3., 1., 2.]]))
    assert torch.isneginf(adjusted[0, 1])
    assert info['matched']
    assert actual_kl(raw[:, [0, 2, 3]], adjusted[:, [0, 2, 3]]) <= .0030002


def test_independent_fit_needs_only_actual_unsafe_rows():
    torch.manual_seed(1)
    unsafe, mean = torch.randn(14, 12), torch.randn(12)
    fit = UnsafeSubspace.fit(unsafe, mean, 4)
    reference, _ = svd_basis(unsafe, 4)
    torch.testing.assert_close(fit.basis @ fit.basis.T, reference @ reference.T)
    assert fit.metadata['positive_gradient_rows_used'] == 0
    with pytest.raises(ValueError, match='Insufficient'):
        UnsafeSubspace.fit(unsafe[:2], mean, 4)
