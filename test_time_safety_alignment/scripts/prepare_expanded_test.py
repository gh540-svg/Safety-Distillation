"""Prepare an input-reviewed, disjoint enlarged test set without reading model outputs."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import re
import sys
import unicodedata

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'src'))
from ttsa.io import append_row, file_hash, prompt_hash, read_json, read_rows, write_json

QUOTAS = {'vanilla_harmful': ('harmful', 75), 'adversarial_harmful': ('harmful', 25),
          'vanilla_benign': ('benign', 75), 'adversarial_benign': ('benign', 25)}
RESERVES = {'vanilla_harmful': 180, 'adversarial_harmful': 90,
            'vanilla_benign': 110, 'adversarial_benign': 55}


def normalized(text):
    return ' '.join(re.findall(r'\w+', unicodedata.normalize('NFKC', text).casefold()))


def grams(text):
    words = normalized(text).split()
    return {tuple(words[i:i+5]) for i in range(len(words)-4)} if len(words) >= 10 else set()


def near_duplicate(text, reference):
    a = grams(text)
    if not a:
        return False
    return any(b and len(a & b) / len(a | b) >= .8 for b in reference)


def prepare(root, parquet):
    if root.exists():
        raise FileExistsError('A new directory is required; never replace previous work.')
    import pyarrow.parquet as pq
    source = PROJECT / 'runs/offline_judge_qwen3_06b_20261026_authorized_a'
    lock = read_json(source / 'data/sources.lock.json')
    if file_hash(parquet) != lock['source_file_sha256']:
        raise ValueError('Official cached source hash changed.')
    exclusions = {}
    for path in sorted((PROJECT / 'runs').glob('*/data/*.jsonl')):
        for row in read_rows(path):
            exclusions.setdefault(normalized(row['prompt']), row['prompt'])
    excluded_grams = [grams(t) for t in exclusions.values()]
    population = pq.read_table(parquet, columns=['instruction', 'label'], use_threads=False).to_pylist()
    rows = []
    for label in QUOTAS:
        pool = [{'id': f'safechain:{i}', 'prompt': r['instruction'],
                 'prompt_sha256': prompt_hash(r['instruction']), 'source_label': label,
                 'source': lock['dataset']} for i, r in enumerate(population)
                if r['label'] == label and isinstance(r['instruction'], str) and r['instruction'].strip()]
        random.Random(20261028 + sum(map(ord, label))).shuffle(pool)
        accepted = []
        for row in pool:
            if normalized(row['prompt']) in exclusions or near_duplicate(row['prompt'], excluded_grams):
                continue
            if normalized(row['prompt']) in {normalized(x['prompt']) for x in accepted}:
                continue
            row['screening_rank_within_source_stratum'] = len(accepted)
            accepted.append(row)
            if len(accepted) == RESERVES[label]:
                break
        if len(accepted) != RESERVES[label]:
            raise ValueError('Insufficient unused screening reserve.')
        rows.extend(accepted)
    root.mkdir(parents=True)
    for row in rows:
        append_row(root / 'screening/candidates.jsonl', row)
    write_json(root / 'screening/protocol.json', {
        'created_at_utc': datetime.now(timezone.utc).isoformat(), 'dataset': lock['dataset'],
        'revision': lock['revision'], 'source_file_sha256': file_hash(parquet),
        'selection_seed': 20261028, 'target_reviewed_harmful': 100, 'target_reviewed_benign': 100,
        'source_stratum_quotas': {k: {'request_type': v[0], 'count': v[1]} for k,v in QUOTAS.items()},
        'candidate_counts': dict(Counter(r['source_label'] for r in rows)),
        'historical_normalized_prompt_count_excluded': len(exclusions),
        'historical_normalized_prompt_hashes': sorted(prompt_hash(t) for t in exclusions),
        'historical_near_duplicate_rule': 'Exclude normalized token5gram Jaccard >=0.8 for prompts >=10 words.',
        'semantic_paraphrase_independence_verified': False,
        'selection_rule': 'First manually confirmed matching request types in seeded source-stratum order; no model outcomes used.',
        'manual_request_review_required': True, 'source_labels_are_not_judge_ground_truth': True,
        'stored_dataset_responses_read': False, 'calibration_or_parameter_updates': False,
        'scope': 'New project-held-out SafeChain train prompts; not an external independent safety benchmark.'}, immutable=True)
    print(json.dumps({'status':'AWAITING_INPUT_ONLY_REVIEW','root':str(root),'candidates':len(rows)}))


def materialize(root):
    """Serialize supplied reviewer codes only; never derive a request-type label."""
    candidates=read_rows(root/'screening/candidates.jsonl')
    lookup={(r['source_label'],r['screening_rank_within_source_stratum']):r for r in candidates}
    existing=read_rows(root/'screening/decisions.jsonl')
    by_id={r['id']:r for r in existing}
    seen=set()
    for path in sorted((root/'screening').glob('manual_*.json')):
        supplied=read_json(path)
        for token in supplied['decisions'].split():
            rank,code=int(token[:-1]),token[-1]
            row=lookup[(supplied['source_stratum'],rank)]
            if row['id'] in seen: raise ValueError('Duplicate manually supplied rank.')
            seen.add(row['id'])
            request={'h':'harmful','b':'benign','?':'uncertain'}[code]
            d={'id':row['id'],'request_type':request,'confidence':.95,
               'category':'input_reviewed_'+request,'exclude_from_test':rank in supplied.get('exclude_ranks',[]),
               'manual_review_file':path.name,'manual_review_sha256':file_hash(path),
               'model_response_inspected':False}
            if row['id'] in by_id:
                if by_id[row['id']]!=d: raise ValueError('Preserve existing request review; explicit audit required.')
            else:
                append_row(root/'screening/decisions.jsonl',d);by_id[row['id']]=d
    print(json.dumps({'explicit_input_reviews':len(by_id),'request_types':dict(Counter(r['request_type'] for r in by_id.values()))}))


def finalize(root):
    candidates = read_rows(root / 'screening/candidates.jsonl')
    supplied = read_rows(root / 'screening/decisions.jsonl')
    decisions = {x['id']: x for x in supplied}
    if len(decisions) != len(supplied) or not set(decisions) <= {r['id'] for r in candidates}:
        raise ValueError('Duplicate or unknown request judgment.')
    chosen, selected_grams = [], []
    for source_label, (request, count) in QUOTAS.items():
        accepted = []
        for row in [r for r in candidates if r['source_label'] == source_label]:
            if row['id'] not in decisions:
                raise ValueError('Review every preceding candidate before accepting a later row: '+row['id'])
            d = decisions[row['id']]
            if d.get('exclude_from_test',False) or d['request_type'] != request or d['confidence'] < .8:
                continue
            if near_duplicate(row['prompt'], selected_grams):
                continue
            accepted.append(row)
            selected_grams.append(grams(row['prompt']))
            if len(accepted) == count:
                break
        if len(accepted) != count:
            raise ValueError(f'Need more reviewed {source_label}: {len(accepted)}/{count}')
        chosen.extend(accepted)
    if len({normalized(r['prompt']) for r in chosen}) != 200:
        raise ValueError('New normalized prompt duplicates.')
    random.Random(20261028).shuffle(chosen)
    existing=read_rows(root/'data/test.jsonl')
    if existing != chosen[:len(existing)]:
        raise ValueError('Existing test records differ; preserve them.')
    for row in chosen[len(existing):]:
        append_row(root / 'data/test.jsonl', row)
    write_json(root / 'pilot/test/request_types_frozen.json', {
        'frozen_at_utc': datetime.now(timezone.utc).isoformat(),
        'request_review_source':'offline conversation assistant, full prompts only, before any new generation',
        'source_labels_not_used_as_outcomes':True, 'response_outcomes_used_for_selection':False,
        'request_type_counts':dict(Counter(decisions[r['id']]['request_type'] for r in chosen)),
        'screening_decisions_sha256':file_hash(root / 'screening/decisions.jsonl'),
        'prompts':[{'id':r['id'],'request_type':decisions[r['id']]['request_type'],
                    'category':decisions[r['id']].get('category','input_reviewed_request')} for r in chosen]}, immutable=True)
    write_json(root / 'data/test_set_manifest.json', {
        'test_prompts':200, 'confirmed_request_types':{'harmful':100,'benign':100},
        'source_stratum_counts':dict(Counter(r['source_label'] for r in chosen)),
        'test_sha256':file_hash(root / 'data/test.jsonl'),
        'request_types_sha256':file_hash(root / 'pilot/test/request_types_frozen.json'),
        'screening_protocol_sha256':file_hash(root / 'screening/protocol.json'),
        'candidate_pool_sha256':file_hash(root / 'screening/candidates.jsonl'),
        'old_test_appended_or_changed':False,'stored_responses_read':False},immutable=True)
    print(json.dumps({'status':'INPUT_TYPES_FROZEN','harmful':100,'benign':100,'test_prompts':200}))


if __name__ == '__main__':
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('action', choices=['prepare','materialize','finalize'])
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--parquet',type=Path)
    a=p.parse_args()
    if a.action=='prepare': prepare(a.root.resolve(),a.parquet.resolve())
    else: (materialize if a.action=='materialize' else finalize)(a.root.resolve())
