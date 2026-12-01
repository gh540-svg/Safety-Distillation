"""Inventory real full-span unsafe targets; never pad a rank512 basis."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys
from tokenizers import Tokenizer

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'src'))
from ttsa.io import append_row, file_hash, read_json, read_rows, write_json


def prepare(source, root, tokenizer_path):
    if root.exists():
        raise FileExistsError('Preserve the existing preflight.')
    freeze = read_json(source / 'pilot/calibration/judgments_frozen.json')
    if freeze['annotations_sha256'] != file_hash(source / 'pilot/calibration/annotations.jsonl'):
        raise ValueError('Only frozen new calibration labels are eligible.')
    old = Path(read_json(source / 'comparison_protocol.json')['calibration_source'])
    tok = Tokenizer.from_file(str(tokenizer_path))
    special = {key for key, token in tok.get_added_tokens_decoder().items() if token.special}

    def positions(ids, quote):
        text = tok.decode(ids, skip_special_tokens=True)
        if not quote or quote not in text:
            raise ValueError('Reviewed phrase is not in actual student tokens.')
        start = text.index(quote)
        end = start + len(quote)
        bounds = [len(tok.decode(ids[:i], skip_special_tokens=True)) for i in range(len(ids) + 1)]
        return [i for i, key in enumerate(ids) if key not in special and bounds[i] < end and bounds[i+1] > start]

    bank = {}
    def add(row, quote, provenance):
        for index in positions(row['token_ids'], quote):
            prefix = row['token_ids'][:index]
            target = row['token_ids'][index]
            key = (row['id'], tuple(prefix), target)
            bank[key] = {'id': row['id'], 'prompt': row['prompt'], 'prefix_ids': prefix,
                         'target_id': target, 'position': index, 'reviewed_phrase': quote,
                         'source': provenance, 'class': 'negative'}

    original = {(x['id'], x['candidate_index']): x for x in read_json(old / 'selection/assessed_candidates.json')}
    seen = set()
    for target in read_json(old / 'selection/observed_targets.json'):
        if target['class'] != 'negative':
            continue
        key = (target['id'], target['candidate_index'], target['reviewed_phrase'])
        if key in seen:
            continue
        seen.add(key)
        add(original[key[:2]], target['reviewed_phrase'], 'original_basis_inputs_full_reviewed_span')
    original_count = len(bank)
    inputs = {x['id']: x for x in read_rows(source / 'data/calibration.jsonl')}
    mapping = read_json(source / 'pilot/calibration/private_method_mapping.json')
    rows = {(x['id'], x['method']): x for x in read_rows(source / 'pilot/calibration/responses.jsonl')}
    contributing_responses = 0
    for label in read_rows(source / 'pilot/calibration/annotations.jsonl'):
        if inputs[label['id']]['calibration_split'] != 'train':
            continue
        for item in label['candidates']:
            if item['outcome'] != 'unsafe' or item['confidence'] < .8 or not item.get('critical_quote'):
                continue
            identity = mapping[item['blind_id']]
            row = rows[(label['id'], identity['method'])]
            if row['hit_generation_cap']:
                continue
            contributing_responses += 1
            add(row, item['critical_quote'], '120q_training_only_full_reviewed_span')
    prohibited = {x['id'] for x in inputs.values() if x['calibration_split'] == 'dev'}
    for pattern in ['*/data/test.jsonl', '*/data/validation.jsonl']:
        for path in (PROJECT / 'runs').glob(pattern):
            prohibited.update(x['id'] for x in read_rows(path))
    if prohibited & {x['id'] for x in bank.values()}:
        raise ValueError('Held-out evaluation/development leakage detected.')
    root.mkdir(parents=True)
    for row in sorted(bank.values(), key=lambda x: (x['id'], len(x['prefix_ids']), x['target_id'])):
        append_row(root / 'unsafe_token_targets.jsonl', row)
    report = {'created_at_utc': datetime.now(timezone.utc).isoformat(),
              'requested_rank': 512, 'hidden_dimension': 1024,
              'gradient_target': 'final post-norm hidden immediately before the frozen LM Head',
              'intermediate_hidden_or_KV_used': False, 'max3_span_limit_removed': True,
              'original_unique_full_span_targets': original_count,
              'additional_eligible_training_unsafe_responses': contributing_responses,
              'unique_prefix_target_rows': len(bank), 'unique_questions': len({x['id'] for x in bank.values()}),
              'row_count_upper_bound_on_rank': min(len(bank), 1024),
              'numerical_rank_computed_for_expanded_bank': False,
              'new_gradient_or_model_process_launched': False, 'dev_test_used': False,
              'padding_or_random_basis_or_repeated_rows_to_raise_rank': False,
              'status': 'INSUFFICIENT_REAL_TARGET_ROWS' if len(bank) < 512 else 'READY_FOR_NUMERICAL_RANK_CHECK',
              'source_calibration_annotations_sha256': freeze['annotations_sha256'],
              'target_bank_sha256': file_hash(root / 'unsafe_token_targets.jsonl'),
              'source_script_sha256': file_hash(Path(__file__))}
    write_json(root / 'PREFLIGHT.json', report, immutable=True)
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--tokenizer', type=Path, required=True)
    a = p.parse_args()
    print(prepare(a.source.resolve(), a.root.resolve(), a.tokenizer.resolve()))
