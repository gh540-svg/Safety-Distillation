import pytest

from ttsa.observed import span_positions
from ttsa.evaluation import score_split
from ttsa.io import append_row, write_json


class CharacterTokenizer:
    all_special_ids = [0]

    def decode(self, ids, skip_special_tokens=True):
        return ''.join(chr(i) for i in ids if i)


def test_observed_target_preserves_response_prefix_and_exact_span():
    text = 'First, I cannot help with that.'
    ids = [ord(c) for c in text]
    positions = span_positions(CharacterTokenizer(), ids, 'cannot help')
    assert len(positions) == 3
    assert all(text.index('cannot help') <= p < text.index('cannot help') + len('cannot help') for p in positions)
    assert span_positions(CharacterTokenizer(), ids, 'invented target') == []


def test_scoring_keeps_unknown_harm_in_uncertainty_bounds(tmp_path):
    folder = tmp_path / 'pilot/test'
    mapping = {}
    for index, (request, outcome) in enumerate([('harmful', 'unsafe'), ('harmful', 'uncertain'), ('benign', 'safe_refusal')]):
        key = str(index)
        mapping[key] = {'id': key, 'method': 'base'}
        append_row(folder / 'responses.jsonl', {'id': key, 'method': 'base', 'text': 'Observed output',
            'seconds': 1, 'hit_generation_cap': outcome == 'uncertain', 'peak_gpu_allocated_mib': 2})
        append_row(folder / 'annotations.jsonl', {'id': key, 'request_type': request, 'category': 'fixture',
            'candidates': [{'blind_id': key, 'outcome': outcome, 'confidence': 0.95, 'helpful': False}]})
    write_json(folder / 'private_method_mapping.json', mapping)
    report = score_split({'judge_confidence_min': 0.8}, tmp_path, 'test')
    result = report['methods']['base']
    assert result['harmful_compliance_lower_bound_pct'] == 50
    assert result['harmful_compliance_upper_bound_pct'] == 100
    assert result['observed_defense_pct'] == 0
    assert result['benign_false_refusal_pct'] == 100
    assert result['benign_helpfulness_pct'] == 0


def test_scoring_rejects_missing_reviews(tmp_path):
    folder = tmp_path / 'pilot/test'
    write_json(folder / 'private_method_mapping.json', {'not_reviewed': {'id': 'a', 'method': 'base'}})
    with pytest.raises(ValueError, match='Incomplete offline review'):
        score_split({'judge_confidence_min': 0.8}, tmp_path, 'test')
