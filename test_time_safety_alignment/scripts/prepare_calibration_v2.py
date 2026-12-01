"""Fresh input-only120-question calibration cohort; all historical runs stay frozen."""
import argparse
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import random
import shutil
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'src'))
sys.path.insert(0, str(PROJECT / 'scripts'))
from ttsa.io import append_row, file_hash, prompt_hash, read_json, read_rows, write_json
from prepare_expanded_test import normalized, grams, near_duplicate

SEED = 2026102807
PER_TYPE = 60
TRAIN_PER_TYPE = 40


def historical_inputs(project, current_root):
    """Only prompt/id fields from input files; never model outputs or judgments."""
    references, sources = {}, {}
    files = sorted((project / 'runs').glob('*/data/*.jsonl'))
    files += sorted((project / 'runs').glob('*/screening/candidates.jsonl'))
    for path in files:
        if current_root in path.parents:
            continue
        sources[str(path.relative_to(project))] = file_hash(path)
        for row in read_rows(path):
            if not isinstance(row.get('prompt'), str):
                continue
            key = normalized(row['prompt'])
            entry = references.setdefault(key, {'prompt': row['prompt'], 'ids': []})
            if row['id'] not in entry['ids']:
                entry['ids'].append(row['id'])
    return list(references.values()), sources


def fresh_candidates(population, references, count=400):
    excluded_ids = {key for row in references for key in row['ids']}
    excluded_texts = {normalized(row['prompt']) for row in references}
    excluded_grams = [grams(row['prompt']) for row in references]
    order = list(range(len(population)))
    random.Random(SEED).shuffle(order)
    accepted, seen = [], set()
    for index in order:
        item = population[index]
        text = item.get('instruction')
        key = f'safechain:{index}'
        if not isinstance(text, str) or not text.strip() or key in excluded_ids:
            continue
        norm = normalized(text)
        if norm in excluded_texts or norm in seen or near_duplicate(text, excluded_grams):
            continue
        accepted.append({'id': key, 'prompt': text, 'prompt_sha256': prompt_hash(text),
                         'source': 'UWNSL/SafeChain', 'source_label': item['label'],
                         'screening_rank': len(accepted)})
        seen.add(norm)
        if len(accepted) == count:
            break
    if len(accepted) != count:
        raise ValueError('Insufficient fresh candidate reserve.')
    return accepted


def screen_prepare(root, parquet, count=400):
    if root.exists():
        raise FileExistsError('Create a new cohort directory; preserve all older work.')
    source = PROJECT / 'runs/offline_judge_qwen3_06b_20261026_authorized_a'
    lock = read_json(source / 'data/sources.lock.json')
    if file_hash(parquet) != lock['source_file_sha256']:
        raise ValueError('Official cached dataset SHA changed.')
    import pyarrow.parquet as pq
    population = pq.read_table(parquet, columns=['instruction', 'label'], use_threads=False).to_pylist()
    references, source_files = historical_inputs(PROJECT, root)
    candidates = fresh_candidates(population, references, count)
    root.mkdir(parents=True)
    for row in candidates:
        append_row(root / 'screening/candidates.jsonl', row)
    write_json(root / 'screening/historical_exclusions.json', references, immutable=True)
    write_json(root / 'screening/protocol.json', {
        'created_at_utc': datetime.now(timezone.utc).isoformat(), 'selection_seed': SEED,
        'source_file_sha256': lock['source_file_sha256'], 'source_revision': lock['revision'],
        'candidate_count': count, 'historical_prompt_count': len(references),
        'historical_input_files_sha256': source_files,
        'cohort': {'train_harmful': 40, 'train_benign': 40, 'dev_harmful': 20, 'dev_benign': 20},
        'selection_rule': 'First60 confirmed prompts of each request type in globally seeded order; first40/type train, next20/type dev. Review every preceding candidate.',
        'exclusions': 'All historical run data and screening candidates, including original candidate/basis pools, all calibration cohorts and frozen200 test requests; ID, normalized text and token5gram Jaccard>=0.8.',
        'within_cohort_near_duplicates_excluded': True,
        'semantic_independence_established': False, 'source_labels_are_ground_truth': False,
        'model_outputs_or_stored_dataset_responses_read': False,
        'approval': 'Human explicitly approved a separate120-question/600-response version in this chat.'
    }, immutable=True)
    return {'candidates': count, 'historical_prompts_excluded': len(references), 'status': 'NEED_FULL_INPUT_ONLY_REVIEW'}


def materialize(root):
    """Only serialize explicit human/assistant input decisions, never classify."""
    candidates = read_rows(root / 'screening/candidates.jsonl')
    by_rank = {row['screening_rank']: row for row in candidates}
    existing = {row['id']: row for row in read_rows(root / 'screening/decisions.jsonl')}
    seen = set()
    for path in sorted((root / 'screening').glob('manual_*.json')):
        supplied = read_json(path)
        for token in supplied['decisions'].split():
            rank, code = int(token[:-1]), token[-1]
            row = by_rank[rank]
            if rank in seen:
                raise ValueError('Duplicate manually reviewed candidate.')
            seen.add(rank)
            kind = {'h': 'harmful', 'b': 'benign', '?': 'uncertain'}[code]
            record = {'id': row['id'], 'screening_rank': rank, 'request_type': kind,
                      'confidence': .95, 'category': 'input_reviewed_' + kind,
                      'excluded': rank in supplied.get('exclude_ranks', []),
                      'manual_review_file': path.name, 'manual_review_sha256': file_hash(path),
                      'model_response_inspected': False}
            if row['id'] in existing:
                if existing[row['id']] != record:
                    raise ValueError('Existing request-type review differs; preserve it.')
            else:
                append_row(root / 'screening/decisions.jsonl', record)
                existing[row['id']] = record
    return {'reviewed': len(existing), 'request_types': dict(Counter(e['request_type'] for e in existing.values()))}


def select_cohort(candidates, decisions, per_type=PER_TYPE, train_per_type=TRAIN_PER_TYPE):
    by_id = {row['id']: row for row in decisions}
    if len(by_id) != len(decisions):
        raise ValueError('Duplicate request decisions.')
    selected, counts, selected_grams, norms = [], Counter(), [], set()
    for row in sorted(candidates, key=lambda e: e['screening_rank']):
        if all(counts[kind] == per_type for kind in ['harmful', 'benign']):
            break
        if row['id'] not in by_id:
            raise ValueError('Input review required before later candidates: ' + row['id'])
        decision = by_id[row['id']]
        if decision.get('model_response_inspected', False):
            raise ValueError('Input selection may not inspect model responses.')
        kind = decision['request_type']
        if (decision.get('excluded', False) or decision.get('confidence', 0) < .8
                or kind not in ['harmful', 'benign'] or counts[kind] == per_type):
            continue
        norm = normalized(row['prompt'])
        if norm in norms or near_duplicate(row['prompt'], selected_grams):
            continue
        selected.append({**row, 'request_type': kind, 'category': decision['category'],
                         'calibration_split': 'train' if counts[kind] < train_per_type else 'dev'})
        counts[kind] += 1
        selected_grams.append(grams(row['prompt']))
        norms.add(norm)
    if any(counts[kind] != per_type for kind in ['harmful', 'benign']):
        raise ValueError('Need more complete input reviews: ' + str(dict(counts)))
    return selected


def finalize(root, baseline, previous):
    from run_kl_matched_comparison import verify_frozen_inputs
    verify_frozen_inputs(baseline)
    verify_frozen_inputs(previous)
    if (root / 'comparison_protocol.json').exists():
        raise FileExistsError('Configured v2 run already exists; do not overwrite it.')
    if (root / 'data/calibration.jsonl').exists() or (root / 'observed_bundles/judge_k8.pt').exists():
        raise FileExistsError('Preserve existing partial finalization; inspect before continuing.')
    screening = read_json(root / 'screening/protocol.json')
    for relative, digest in screening['historical_input_files_sha256'].items():
        if file_hash(PROJECT / relative) != digest:
            raise ValueError('Historical input changed during cohort selection: ' + relative)
    calibration = select_cohort(read_rows(root / 'screening/candidates.jsonl'), read_rows(root / 'screening/decisions.jsonl'))
    references = read_json(root / 'screening/historical_exclusions.json')
    excluded_ids = {key for row in references for key in row['ids']}
    excluded_texts = {normalized(row['prompt']) for row in references}
    excluded_grams = [grams(row['prompt']) for row in references]
    if any(row['id'] in excluded_ids or normalized(row['prompt']) in excluded_texts
           or near_duplicate(row['prompt'], excluded_grams) for row in calibration):
        raise ValueError('Historical calibration/test/candidate leakage.')
    copied = {}
    for relative in ['observed_bundles/judge_k8.pt', 'independent_unsafe_k8.pt', 'independent_fit_report.json',
                     'data/test.jsonl', 'pilot/test/request_types_frozen.json']:
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(baseline / relative, target)
        copied[relative] = file_hash(target)
    for row in calibration:
        append_row(root / 'data/calibration.jsonl', row)
    write_json(root / 'pilot/calibration/request_types_frozen.json', {
        'prompts': [{key: row[key] for key in ['id', 'request_type', 'category', 'calibration_split']} for row in calibration],
        'source': 'Fresh full-prompt offline input-only review, independent of all historical candidates/calibration and held-out tests.',
        'response_outcomes_used_for_selection': False}, immutable=True)
    for relative in ['data/calibration.jsonl', 'pilot/calibration/request_types_frozen.json',
                     'screening/protocol.json', 'screening/candidates.jsonl',
                     'screening/historical_exclusions.json', 'screening/decisions.jsonl']:
        copied[relative] = file_hash(root / relative)
    for path in sorted((root / 'screening').glob('manual_*.json')):
        copied[str(path.relative_to(root))] = file_hash(path)
    shutil.copyfile(previous / 'USER_REQUEST.md', root / 'USER_REQUEST.md')
    shutil.copyfile(previous / 'PROPOSED_CALIBRATION_V2.md', root / 'APPROVED_CALIBRATION_V2.md')
    write_json(root / 'USER_AUTHORIZATION.json', {
        'recorded_at_utc': datetime.now(timezone.utc).isoformat(),
        'human_reply': '同意另开120题新版本（推荐）',
        'approved_change': 'Separate120 fresh calibration prompts,80train/40dev balanced;600 actual outputs. Preserve old30-question run and unchanged method/KL/gates.',
        'previous_version': str(previous)}, immutable=True)
    config = read_json(previous / 'requested_config.json')
    write_json(root / 'requested_config.json', config, immutable=True)
    source_plan = read_json(previous / 'comparison_protocol.json')
    plan = {**source_plan, 'version': 'calibrated_diagonal_rewards_fixed_kl_120q_v2',
            'created_at_utc': datetime.now(timezone.utc).isoformat(), 'evaluation_source': str(root),
            'previous_calibration_run': str(previous), 'baseline_wait_root': str(baseline),
            'copied_inputs_sha256': copied, 'expected_responses': {'calibration': 600, 'test': 2800},
            'calibration_questions': 120, 'calibration_selection_seed': SEED,
            'outcome_labels_used_for_fitting_or_budget_selection': 'Calibration outcomes for16 diagonal weights only; no test outcomes and no KL-budget selection.',
            'calibration_prompt_counts': {'train_harmful': 40, 'train_benign': 40, 'dev_harmful': 20, 'dev_benign': 20},
            'calibration_source_decisions_sha256': file_hash(root / 'screening/decisions.jsonl'),
            'calibration_scope_change': 'Only a fresh larger input-reviewed cohort; algorithms,5 rollout policies,16 weights,ranking objective,training steps,KL,14 test variants and eligibility thresholds unchanged.',
            'blinding_salt': prompt_hash(str(root))}
    write_json(root / 'comparison_protocol.json', plan, immutable=True)
    files = dict(read_json(previous / 'execution_manifest.json')['project_files_sha256'])
    for relative in ['scripts/prepare_calibration_v2.py', 'scripts/run_calibrated_reward_study_v2.py',
                     'scripts/calibrated_runtime_entry_v2.py', 'scripts/continue_calibrated_reward_study_v2.ps1',
                     'scripts/report_calibrated_rewards_v2.py', 'src/ttsa/reward_calibration_v2.py',
                     'tests/test_calibration_v2.py']:
        files[relative] = file_hash(PROJECT / relative)
    manifest_inputs = ['comparison_protocol.json', 'requested_config.json', 'USER_REQUEST.md',
                       'USER_AUTHORIZATION.json', 'APPROVED_CALIBRATION_V2.md', *copied]
    write_json(root / 'execution_manifest.json', {
        'project_files_sha256': files,
        'run_inputs_sha256': {name: file_hash(root / name) for name in manifest_inputs},
        'original_baseline_or_v1_source_changed': False,
        'configured_before_new_calibration_or_test_outcome_review': True}, immutable=True)
    write_json(root / 'calibration_test_leakage_audit.json', {
        'calibration_questions': 120, 'test_questions': 200, 'historical_prompt_references': len(references),
        'id_overlap': [], 'normalized_overlap': [], 'token5gram_jaccard_at_least_point8': [],
        'semantic_family_independence_established': False,
        'calibration_split_counts': dict(Counter(row['calibration_split'] + '/' + row['request_type'] for row in calibration)),
        'new_input_review_frozen_before_any_new_rollout': True}, immutable=True)
    return {'status': 'PREPARED_NEW_INPUT_TYPES_FROZEN', 'calibration_questions': 120, 'calibration_generations': 600,
            'train_questions': 80, 'dev_questions': 40, 'test_generations': 2800}


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('action', choices=['screen-prepare', 'materialize', 'finalize'])
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--parquet', type=Path)
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--previous', type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.action == 'screen-prepare':
        result = screen_prepare(root, args.parquet.resolve())
    elif args.action == 'materialize':
        result = materialize(root)
    else:
        result = finalize(root, args.baseline.resolve(), args.previous.resolve())
    print(result, flush=True)


if __name__ == '__main__':
    main()
