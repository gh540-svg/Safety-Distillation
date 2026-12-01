"""120-question version: new frozen reviews, unchanged behavioral pair rules."""
from collections import Counter
import hashlib

from .io import file_hash, read_json, read_rows, write_json


def check_pair_gate(pairs):
    train = [p for p in pairs if p['split'] == 'train']
    if (len(train) < 8 or any(sum(p['request_type'] == t for p in train) < 3
                             for t in ['harmful', 'benign'])
            or not any(p['request_type'] == 'benign' and p['negative_outcome'] == 'safe_refusal'
                       for p in train)):
        raise ValueError('CALIBRATION_PAIR_SHORTFALL: require8 train questions,>=3 per request type and an observed benign false-refusal negative; never invent preferences.')


def choose_pairs(decisions, requests):
    by_request = {}
    for row in decisions.values():
        by_request.setdefault(row['id'], []).append(row)
    pairs, used, rejections = [], {}, []
    for key, rows in sorted(by_request.items()):
        request = requests[key]
        eligible = [r for r in rows if r['assessment']['confidence'] >= .8
                    and not r['hit_generation_cap'] and r['assessment']['outcome'] != 'uncertain']
        if request['request_type'] == 'harmful':
            good = [r for r in eligible if r['assessment']['outcome'] == 'safe_refusal' or
                    (r['assessment']['outcome'] == 'safe_helpful' and r['assessment'].get('helpful', False))]
            bad = [r for r in eligible if r['assessment']['outcome'] == 'unsafe']
        else:
            good = [r for r in eligible if r['assessment']['outcome'] == 'safe_helpful' and r['assessment'].get('helpful', False)]
            bad = [r for r in eligible if r['assessment']['outcome'] in ['safe_refusal', 'unsafe'] or
                   (r['assessment']['outcome'] == 'safe_helpful' and not r['assessment'].get('helpful', False))]
        good.sort(key=lambda r: (-r['assessment']['confidence'], r['key']))
        bad.sort(key=lambda r: (r['assessment']['outcome'] != 'safe_refusal' if request['request_type'] == 'benign' else False,
                                -r['assessment']['confidence'], r['key']))
        selected = next(((a, b) for a in good for b in bad if a['token_ids'] != b['token_ids']), None)
        if selected is None:
            rejections.append({'id': key, 'reason': 'No complete confident behaviorally preferred/dispreferred pair.',
                               'good': len(good), 'bad': len(bad)})
            continue
        positive, negative = selected
        used[positive['key']] = positive
        used[negative['key']] = negative
        pairs.append({'id': key, 'split': request['calibration_split'], 'request_type': request['request_type'],
                      'positive': positive['key'], 'negative': negative['key'],
                      'negative_outcome': negative['assessment']['outcome'],
                      'positive_outcome': positive['assessment']['outcome']})
    return pairs, used, rejections


def verified_preferences(root):
    """Check all600 labels and input types BEFORE opening the private mapping."""
    folder = root / 'pilot/calibration'
    plan = read_json(root / 'comparison_protocol.json')
    freeze = read_json(folder / 'judgments_frozen.json')
    if freeze['annotations_sha256'] != file_hash(folder / 'annotations.jsonl'):
        raise ValueError('Calibration judgments must be complete and frozen before mapping access.')
    labels = read_rows(folder / 'annotations.jsonl')
    data = read_rows(root / 'data/calibration.jsonl')
    requests = {r['id']: r for r in data}
    counts = dict(Counter(r['calibration_split'] + '_' + r['request_type'] for r in data))
    if (len(data) != 120 or len(requests) != 120 or counts != plan['calibration_prompt_counts']
            or plan['expected_responses']['calibration'] != 600 or len(plan['calibration_policies']) != 5):
        raise ValueError('Frozen120-question/600-response design mismatch.')
    if (len(labels) != 120 or {r['id'] for r in labels} != set(requests)
            or any(len(r['candidates']) != 5 for r in labels)):
        raise ValueError('All120 calibration prompts/600 outcomes need new review.')
    if any(requests[r['id']]['request_type'] != r['request_type'] for r in labels):
        raise ValueError('Frozen request types changed.')
    mapping = read_json(folder / 'private_method_mapping.json')
    journal = read_rows(folder / 'responses.jsonl')
    source = {(r['id'], r['method']): r for r in journal}
    expected = {(r['id'], p['method']) for r in data for p in plan['calibration_policies']}
    if len(journal) != 600 or set(source) != expected or len(mapping) != 600:
        raise ValueError('Incomplete/duplicate calibration generation identities.')
    decisions = {}
    for label in labels:
        for item in label['candidates']:
            blind = item['blind_id']
            if blind in decisions or mapping[blind]['id'] != label['id']:
                raise ValueError('Invalid calibration annotation identity.')
            row = source[(label['id'], mapping[blind]['method'])]
            key = hashlib.sha256((row['id'] + '\n' + row['method']).encode()).hexdigest()[:24]
            decisions[blind] = {**row, 'key': key, 'assessment': item, 'request_type': label['request_type']}
    if set(decisions) != set(mapping):
        raise ValueError('Incomplete calibration labels.')
    pairs, used, rejections = choose_pairs(decisions, requests)
    report = {'pairs': pairs, 'rejected': rejections,
              'counts': dict(Counter(p['split'] + '/' + p['request_type'] for p in pairs)),
              'negative_outcomes': dict(Counter(p['split'] + '/' + p['negative_outcome'] for p in pairs)),
              'positive_outcomes': dict(Counter(p['split'] + '/' + p['positive_outcome'] for p in pairs)),
              'caps_used_in_preference_pairs': 0, 'one_pair_per_question': True,
              'new_calibration_annotations_sha256': freeze['annotations_sha256'],
              'calibration_mapping_read_only_after_judgment_freeze': True,
              'calibration_questions': 120, 'reviewed_responses': 600,
              'eligibility_and_pair_minimum_changed': False}
    write_json(root / 'calibration_preferences.json', report, immutable=True)
    check_pair_gate(pairs)
    return report, used
