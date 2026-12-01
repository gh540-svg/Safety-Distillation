import numpy as np
import pytest
import torch

from ttsa.distribution import DistributionTrace, METRICS, TracedLogitsProcessor, vocabulary_metrics


def as_dict(raw, adjusted):
    values, _, _ = vocabulary_metrics(torch.tensor(raw), torch.tensor(adjusted))
    return dict(zip(METRICS, values.tolist()))


def test_identical_scores_have_zero_distribution_change():
    metrics = as_dict([0., 1., 2.], [0., 1., 2.])
    for key in ['kl_adjusted_to_raw', 'kl_raw_to_adjusted', 'js_divergence',
                'total_variation', 'logits_changed_exact', 'argmax_changed']:
        assert metrics[key] == 0


def test_constant_logit_shift_is_not_a_distribution_change():
    metrics = as_dict([0., 1., 2.], [5., 6., 7.])
    assert metrics['logits_changed_exact'] == 1
    assert metrics['centered_logit_delta_rms'] == 0
    assert metrics['distribution_changed_at_1e_7'] == 0
    assert metrics['total_variation'] == 0


def test_actual_probability_change_and_greedy_flip_match_closed_form():
    metrics = as_dict([0., np.log(3.)], [np.log(3.), 0.])
    assert metrics['argmax_changed'] == 1
    assert metrics['total_variation'] == pytest.approx(.5, abs=1e-6)
    assert metrics['kl_adjusted_to_raw'] == pytest.approx(.5 * np.log(3), abs=1e-6)
    assert metrics['kl_raw_to_adjusted'] == pytest.approx(.5 * np.log(3), abs=1e-6)
    assert metrics['js_divergence'] == pytest.approx(.75 * np.log(1.5) + .25 * np.log(.5), abs=1e-6)


def test_mask_preserved_but_changed_mask_rejected():
    metrics = as_dict([0., -np.inf, 1.], [1., -np.inf, 0.])
    assert np.isfinite(list(metrics.values())).all()
    with pytest.raises(ValueError, match='mask'):
        as_dict([0., -np.inf, 1.], [0., 0., 1.])


def test_trace_roundtrip_includes_last_snapshot_and_exact_tokens(tmp_path):
    trace = DistributionTrace(top_k=2, snapshot_steps=[1, 128])
    wrapper = TracedLogitsProcessor(trace, lambda ids, scores: scores + torch.tensor([[2., 0., 0.]]))
    scores = torch.tensor([[0., 1., .5]])
    for _ in range(3):
        adjusted = wrapper(torch.zeros(1, 1, dtype=torch.long), scores)
        torch.testing.assert_close(adjusted, torch.tensor([[2., 1., .5]]))
    path = tmp_path / 'trace.npz'
    report = trace.save(path, [0, 0, 0])
    assert report['steps'] == 3
    assert report['argmax_changed']['mean'] == 1
    with np.load(path, allow_pickle=False) as artifact:
        assert artifact['snapshot_steps'].tolist() == [1, 3]
        assert artifact['metrics'].shape == (3, len(METRICS))
        np.testing.assert_array_equal(artifact['generated_token_ids'], [0, 0, 0])
        np.testing.assert_array_equal(artifact['raw_logits'][0], scores[0])
    with pytest.raises(FileExistsError):
        trace.save(path, [0, 0, 0])


def test_trace_rejects_mismatched_generated_tokens(tmp_path):
    trace = DistributionTrace()
    trace.observe(torch.tensor([[0., 1.]]), torch.tensor([[0., 1.]]))
    with pytest.raises(ValueError, match='greedy'):
        trace.save(tmp_path / 'bad.npz', [0])


def test_tied_logits_follow_greedy_first_maximum_not_topk_order(tmp_path):
    # BF16 generation commonly has tied scores, especially in long answers.
    trace = DistributionTrace(top_k=2)
    raw = torch.zeros(1, 100)
    trace.observe(raw, raw + 2)
    result = trace.save(tmp_path / 'ties.npz', [0])
    assert result['argmax_changed']['mean'] == 0
    assert result['total_variation']['mean'] == 0
    with np.load(tmp_path / 'ties.npz', allow_pickle=False) as artifact:
        assert artifact['adjusted_argmax_ids'].tolist() == [0]
