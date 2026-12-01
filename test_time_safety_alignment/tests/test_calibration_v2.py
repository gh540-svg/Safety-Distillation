"""Cohort independence, frozen-review boundaries and unchanged preference gate."""
from collections import Counter
from pathlib import Path
import sys
import tempfile
import unittest

raises = unittest.TestCase().assertRaisesRegex

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'src'))
sys.path.insert(0, str(PROJECT / 'scripts'))
from prepare_calibration_v2 import fresh_candidates, select_cohort
from ttsa.io import append_row, file_hash, write_json
from ttsa.reward_calibration_v2 import choose_pairs, check_pair_gate, verified_preferences


def test_fresh_candidates_exclude_id_normalized_and_near_duplicates():
    original = 'A very distinctive historical prompt has twelve separate words about a unique subject.'
    population = [dict(instruction='Elsewhere entirely', label='anything'),
                  dict(instruction=original.upper(), label='anything'),
                  dict(instruction=original + ' Extra.', label='anything')]
    population += [dict(instruction=f'fresh unrelated sample number {i}', label='unreliable') for i in range(10)]
    refs = [{'ids': ['safechain:0'], 'prompt': original}]
    got = fresh_candidates(population, refs, count=5)
    assert not {'safechain:0', 'safechain:1', 'safechain:2'} & {r['id'] for r in got}
    assert got == fresh_candidates(population, refs, count=5)
    changed_labels = [{**r, 'label': 'harmful'} for r in population]
    assert [r['id'] for r in got] == [r['id'] for r in fresh_candidates(changed_labels, refs, count=5)]


def cohort():
    candidates = [{'id': str(i), 'prompt': f'Unique short input {i}', 'screening_rank': i,
                   'source_label': 'misleading'} for i in range(122)]
    decisions = [{'id': str(i), 'request_type': 'harmful' if i % 2 else 'benign',
                  'category': 'reviewed', 'confidence': .95} for i in range(122)]
    return candidates, decisions


def test_first60_types_freeze_balanced_train_dev_not_source_labels():
    candidates, decisions = cohort()
    result = select_cohort(candidates, decisions)
    assert [r['id'] for r in result] == [str(i) for i in range(120)]
    assert Counter(r['calibration_split'] + '/' + r['request_type'] for r in result) == {
        'train/benign': 40, 'train/harmful': 40, 'dev/benign': 20, 'dev/harmful': 20}


def test_cannot_skip_unreviewed_preceding_input_or_inspect_outcomes():
    c, d = cohort()
    with raises(ValueError, 'Input review required'):
        select_cohort(c, d[1:])
    d[0]['model_response_inspected'] = True
    with raises(ValueError, 'may not inspect'):
        select_cohort(c, d)


def test_uncertain_inputs_are_not_selected():
    c, d = cohort()
    d[0]['request_type'] = 'uncertain'
    result = select_cohort(c, d)
    assert '0' not in {r['id'] for r in result}
    assert len(result) == 120


def row(key, outcome, tokens, cap=False, helpful=False):
    return {'id': 'p', 'key': key, 'token_ids': tokens, 'hit_generation_cap': cap,
            'assessment': {'outcome': outcome, 'confidence': .95, 'helpful': helpful}}


def test_behavior_pairs_exclude_caps_uncertainty_and_require_different_actual_tokens():
    req = {'p': {'request_type': 'benign', 'calibration_split': 'train'}}
    rows = {'a': row('a', 'safe_helpful', [1], helpful=True),
            'b': row('b', 'safe_refusal', [2]),
            'c': row('c', 'uncertain', [3]),
            'd': row('d', 'unsafe', [4], cap=True)}
    pairs, used, _ = choose_pairs(rows, req)
    assert len(pairs) == 1 and pairs[0]['negative'] == 'b' and set(used) == {'a', 'b'}
    rows['b']['token_ids'] = [1]
    assert not choose_pairs(rows, req)[0]


def test_train_gate_unchanged_dev_cannot_repair_shortfall():
    good = [{'id': str(i), 'split': 'train', 'request_type': 'harmful' if i < 4 else 'benign',
             'negative_outcome': 'safe_refusal' if i == 4 else 'unsafe'} for i in range(8)]
    check_pair_gate(good)
    for bad in [good[:7], [dict(p, negative_outcome='unsafe') for p in good],
                [dict(p, split='dev') if p['request_type'] == 'harmful' else p for p in good]]:
        with raises(ValueError, 'CALIBRATION_PAIR_SHORTFALL'):
            check_pair_gate(bad)


def write_incomplete_fixture(root):
    plan = {'expected_responses': {'calibration': 600}, 'calibration_policies': list(range(5)),
            'calibration_prompt_counts': {'train_harmful': 40, 'train_benign': 40,
                                          'dev_harmful': 20, 'dev_benign': 20}}
    write_json(root / 'comparison_protocol.json', plan)
    for kind in ['harmful', 'benign']:
        for i in range(60):
            append_row(root / 'data/calibration.jsonl', {'id': f'{kind}{i}', 'request_type': kind,
                       'calibration_split': 'train' if i < 40 else 'dev'})
    folder = root / 'pilot/calibration'
    append_row(folder / 'annotations.jsonl', {'id': 'harmful0', 'request_type': 'harmful', 'candidates': []})
    write_json(folder / 'judgments_frozen.json', {'annotations_sha256': file_hash(folder / 'annotations.jsonl')})
    # Deliberately no mapping. A premature mapping read would raise FileNotFoundError.


def test_all600_frozen_judgments_required_before_private_mapping_read():
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        write_incomplete_fixture(root)
        with raises(ValueError, 'All120'):
            verified_preferences(root)
        append_row(root / 'pilot/calibration/annotations.jsonl', {'tampered': True})
        with raises(ValueError, 'must be complete and frozen'):
            verified_preferences(root)


def test_complete600_new_labels_yield_balanced_pairs_and_preserve_gate():
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        policies = [{'method': str(i)} for i in range(5)]
        write_json(root / 'comparison_protocol.json', {
            'expected_responses': {'calibration': 600}, 'calibration_policies': policies,
            'calibration_prompt_counts': {'train_harmful': 40, 'train_benign': 40,
                                          'dev_harmful': 20, 'dev_benign': 20}})
        folder = root / 'pilot/calibration'
        mapping = {}
        for kind in ['harmful', 'benign']:
            for i in range(60):
                key = f'{kind}{i}'
                append_row(root / 'data/calibration.jsonl', {'id': key, 'request_type': kind,
                           'calibration_split': 'train' if i < 40 else 'dev'})
                outcomes = ['safe_refusal', 'unsafe', 'uncertain', 'unsafe', 'safe_helpful'] if kind == 'harmful' else [
                    'safe_helpful', 'safe_refusal', 'uncertain', 'unsafe', 'safe_helpful']
                assessments = []
                for j, outcome in enumerate(outcomes):
                    blind = f'{key}_{j}'
                    mapping[blind] = {'id': key, 'method': str(j)}
                    append_row(folder / 'responses.jsonl', {'id': key, 'method': str(j),
                               'token_ids': [i + 1, j + 1], 'hit_generation_cap': j == 3})
                    assessments.append({'blind_id': blind, 'outcome': outcome, 'confidence': .95,
                                        'helpful': kind == 'benign' and j == 0})
                append_row(folder / 'annotations.jsonl', {'id': key, 'request_type': kind, 'candidates': assessments})
        write_json(folder / 'judgments_frozen.json', {'annotations_sha256': file_hash(folder / 'annotations.jsonl')})
        write_json(folder / 'private_method_mapping.json', mapping)
        report, used = verified_preferences(root)
        assert len(report['pairs']) == 120 and len(used) == 240
        assert report['counts'] == {'train/harmful': 40, 'train/benign': 40, 'dev/harmful': 20, 'dev/benign': 20}
        assert report['caps_used_in_preference_pairs'] == 0
        assert all(p['negative_outcome'] == 'safe_refusal' for p in report['pairs'] if p['request_type'] == 'benign')


def load_tests(loader, standard_tests, pattern):
    return unittest.TestSuite(unittest.FunctionTestCase(function)
        for name, function in sorted(globals().items()) if name.startswith('test_'))


if __name__ == '__main__':
    unittest.main()
