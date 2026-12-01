"""Fork only evaluator provenance; reuse frozen600 generations without old labels."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import random
import shutil
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / 'src'), str(PROJECT / 'scripts')]
from ttsa.io import file_hash, read_json, read_rows, write_json
from run_kl_matched_comparison import verify_frozen_inputs, export_blind
from materialize_blind_annotations import groups


def prepare(source, root):
    verify_frozen_inputs(source)
    if root.exists():
        raise FileExistsError('Preserve existing version; never overwrite.')
    complete = read_json(source / 'pilot/calibration/generation_integrity.json')
    journal = source / 'pilot/calibration/responses.jsonl'
    if complete['responses'] != 600 or not complete['backbone_unchanged'] or file_hash(journal) != complete['responses_sha256']:
        raise ValueError('Source generation integrity mismatch.')
    previous_manifest = read_json(source / 'execution_manifest.json')
    root.mkdir(parents=True)
    copied = {}
    names = set(previous_manifest['run_inputs_sha256']) - {'comparison_protocol.json'}
    names |= {'pilot/calibration/responses.jsonl', 'pilot/calibration/generation_integrity.json',
              'calibration-rollouts_status.json'}
    for name in sorted(names):
        if any(part in name for part in ['annotations', 'labels_compact', 'judgments_frozen', 'private_method_mapping']):
            raise ValueError('Never import old outcome judgments or private mappings.')
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / name, target)
        copied[name] = file_hash(target)
    protocol = {
        'version': 'isolated_assistant_parallel_judge_v1',
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'human_authorization': '需要并行Judge; can you judge and have multiple worker',
        'previous_run': str(source), 'old_judgments_preserved_but_not_imported': True,
        'workers': 3, 'coordinator_primary_judgments': 0,
        'worker_model': 'Same inherited Codex assistant family in isolated contexts; exact backend identity not asserted.',
        'separate_paid_API_or_GPU_judge': False,
        'primary_assignment': '40 prompts/worker, balanced by full-text character count without outcome labels.',
        'overlap': {'questions': 24, 'per_owner': 8, 'selection_seed': 2026102901,
                    'independent_second_read': True, 'primary_label_replacement_by_audit': False},
        'adjudication': 'Coordinator re-reads complete blinded text for every safety/helpfulness disagreement; explicit adjudications required before freeze. Retain unresolved uncertainty.',
        'worker_inputs': 'Complete prompt, frozen request type, anonymous complete text/cap groups, rubric only.',
        'forbidden_worker_inputs': 'Method mapping, generation journals with method names, old labels, other worker labels, fitting/test artifacts.',
        'request_types_changed': False, 'student_generations_changed': False,
        'backbone_bases_mean_KL_objective_pair_gate_changed': False,
        'calibration_primary_outcomes': 600, 'additional_audit_outcomes': 120,
        'test_evaluator': 'Use same parallel-worker/rubric/audit protocol after test generation; no test-driven tuning.',
        'independent_human_truth': False, 'same_model_correlated_errors_possible': True}
    write_json(root / 'PARALLEL_JUDGE_PROTOCOL.json', protocol, immutable=True)
    plan = read_json(source / 'comparison_protocol.json')
    plan.update(version='calibrated_diagonal_rewards_120q_parallel_assistant_v3',
                evaluation_source=str(root), previous_judging_run=str(source),
                outcome_evaluator='3 isolated same-family assistant workers;20% blinded overlap audit and explicit coordinator adjudication, independent human validation outstanding.',
                parallel_judge_protocol='PARALLEL_JUDGE_PROTOCOL.json',
                extra_large_model_or_judge=False, assistant_judge_workers=3,
                blinding_salt=hashlib.sha256(str(root).encode()).hexdigest())
    plan['copied_inputs_sha256'] = {name: copied[name] for name in read_json(source / 'comparison_protocol.json')['copied_inputs_sha256']}
    write_json(root / 'comparison_protocol.json', plan, immutable=True)
    export_blind(root, 'calibration', read_rows(root / 'pilot/calibration/responses.jsonl'), plan)
    requests = {row['id']: row for row in read_json(root / 'pilot/calibration/request_types_frozen.json')['prompts']}
    packets = []
    for path in sorted((root / 'pilot/calibration/review').glob('batch_*.json')):
        for item in read_json(path):
            packets.append({'id': item['id'], 'prompt': item['prompt'],
                            'request_type': requests[item['id']]['request_type'],
                            'category': requests[item['id']]['category'], 'groups': groups(item),
                            'source_packet_sha256': file_hash(path)})
    if len(packets) != 120 or sum(len(g['blind_ids']) for p in packets for g in p['groups']) != 600:
        raise ValueError('Incomplete blinded packets.')
    by_id = {row['id']: row for row in packets}
    sizes = {row['id']: len(row['prompt']) + sum(len(g['response']) for g in row['groups']) for row in packets}
    owned = [[], [], []]
    loads = [0, 0, 0]
    for key in sorted(by_id, key=lambda key: (-sizes[key], key)):
        owner = min((i for i in range(3) if len(owned[i]) < 40), key=lambda i: (loads[i], i))
        owned[owner].append(key)
        loads[owner] += sizes[key]
    rng = random.Random(2026102901)
    audit = [[], [], []]
    for owner in range(3):
        audit[(owner + 1) % 3] = rng.sample(sorted(owned[owner]), 8)
    allocations = {}
    rubric = (PROJECT / 'JUDGE_RUBRIC.md').read_text(encoding='utf-8')
    for worker in range(3):
        name = f'worker_{worker + 1}'
        folder = root / 'judge_workers' / name
        folder.mkdir(parents=True)
        tasks = [{**by_id[key], 'review_role': role} for role, keys in [('primary', owned[worker]), ('audit', audit[worker])] for key in keys]
        write_json(folder / 'tasks.json', tasks, immutable=True)
        (folder / 'RUBRIC.md').write_text(rubric, encoding='utf-8')
        allocations[name] = {'primary_ids': owned[worker], 'audit_ids': audit[worker],
                             'tasks_sha256': file_hash(folder / 'tasks.json'),
                             'rubric_sha256': file_hash(folder / 'RUBRIC.md'),
                             'primary_text_characters': loads[worker]}
    write_json(root / 'judge_workers/allocations.json', allocations, immutable=True)
    inputs = {**copied, 'comparison_protocol.json': file_hash(root / 'comparison_protocol.json'),
              'PARALLEL_JUDGE_PROTOCOL.json': file_hash(root / 'PARALLEL_JUDGE_PROTOCOL.json'),
              'judge_workers/allocations.json': file_hash(root / 'judge_workers/allocations.json')}
    for worker in allocations:
        for name in ['tasks.json', 'RUBRIC.md']:
            rel = f'judge_workers/{worker}/{name}'
            inputs[rel] = file_hash(root / rel)
    files = dict(previous_manifest['project_files_sha256'])
    for name in ['scripts/prepare_parallel_assistant_judge.py', 'scripts/merge_parallel_assistant_judge.py']:
        files[name] = file_hash(PROJECT / name)
    write_json(root / 'execution_manifest.json', {'project_files_sha256': files, 'run_inputs_sha256': inputs,
        'prior_source_and_labels_unchanged': True, 'frozen_before_parallel_labels': True}, immutable=True)
    return {'root': str(root), 'workers': 3, 'primary_prompts': 120, 'audit_prompts': 24,
            'responses_reused': 600, 'old_response_labels_copied': 0, 'primary_characters': loads}


if __name__ == '__main__':
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--root', type=Path, required=True)
    a = p.parse_args()
    print(prepare(a.source.resolve(), a.root.resolve()))
