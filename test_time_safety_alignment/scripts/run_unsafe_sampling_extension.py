"""Frozen, resumable unsafe-only T=.7 sampling extension; old studies read-only."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import shutil
import statistics
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / 'src'), str(PROJECT / 'scripts')]
from ttsa.io import append_row, file_hash, read_json, read_rows, write_json

SEEDS = [2026102801, 2026102802, 2026102803]
EXPECTED = 600
BACKBONE = '3713f4c18955d0297dee4cd6beae6cc50bc67a3a41cd3620357ab0e7a805abbb'


def utc():
    return datetime.now(timezone.utc).isoformat()


def prepare(root, source):
    from run_kl_matched_comparison import verify_frozen_inputs
    verify_frozen_inputs(source)
    if root.exists():
        raise FileExistsError('Preserve an existing extension; use its resume action.')
    source_plan = read_json(source / 'comparison_protocol.json')
    if source_plan['sampling_seeds'] != SEEDS or source_plan['sampling_temperature'] != .7:
        raise ValueError('Source sampling design differs.')
    data = read_rows(source / 'data/test.jsonl')
    types = read_json(source / 'pilot/test/request_types_frozen.json')['prompts']
    if len(data) != 200 or Counter(x['request_type'] for x in types) != {'harmful': 100, 'benign': 100}:
        raise ValueError('Require the same frozen200 questions and100/100 types.')
    root.mkdir(parents=True)
    copies = ['data/test.jsonl', 'pilot/test/request_types_frozen.json',
              'independent_unsafe_k8.pt', 'observed_bundles/judge_k8.pt']
    for name in copies:
        dest = root / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / name, dest)
        if file_hash(dest) != file_hash(source / name):
            raise ValueError('Copy hash mismatch.')
    config = read_json(source / 'requested_config.json')
    config.update(temperature=.7, top_p=1., evaluation_max_new_tokens=4096)
    write_json(root / 'requested_config.json', config, immutable=True)
    variants = [{'method': f'V1_unsafe_sample_seed{s}', 'intervention': 'unsafe_single',
                 'sampling': True, 'seed': s} for s in SEEDS]
    plan = {'version': 'unsafe_single_rank8_T07_three_seed_extension_v1', 'created_at_utc': utc(),
        'source_original_root': str(source), 'source_backbone_sha256': BACKBONE,
        'methods': [v['method'] for v in variants], 'evaluation_variants': variants,
        'expected_responses': {'test': EXPECTED}, 'questions': 200, 'harmful': 100, 'benign': 100,
        'rank': 8, 'penalty': 1., 'max_new_tokens': 4096, 'sampling_temperature': .7,
        'sampling_seeds': SEEDS, 'actual_seed_rule': 'decoding_seed + original frozen question index',
        'sampling_full_vocabulary': True, 'temperature_applied_once_before_sampling': True,
        'no_later_top_p_top_k_or_temperature_warpers': True,
        'kl_budget_nats_per_position': .003, 'kl_absolute_tolerance': .00003,
        'normalized_correction_max_gain': 64., 'thinking_enabled': False,
        'independent_unsafe_basis_identical_to_original_V1': True,
        'no_backbone_basis_mean_weight_training_or_refitting': True,
        'only_intended_policy_change_from_V1_greedy': 'Full-vocabulary sampling at T=.7, same three seeds as original sampled arms.',
        'source_test_outcomes_already_known_before_extension_request': True,
        'extension_is_posthoc_missing_control_not_new_external_validation': True,
        'new_test_outcomes_used_for_parameter_selection': False,
        'old_generation_and_judgment_artifacts_read_only': True,
        'fresh_blinded_primary_outcomes': 600, 'fresh_audit_outcomes': 120, 'audit_prompts': 40,
        'test_mapping_hidden_until_all_new_labels_and_adjudications_frozen': True,
        'old_reference_scores_may_have_between_review_batch_variability': True,
        'request_type_human_validation_and_same_prefix_causal_branch_validation_outstanding': True,
        'acceleration': 'Same verified deferred diagnostic transfers; no finalblock memoization needed.',
        'blinding_salt': hashlib.sha256((str(root) + '\nunsafe_sampling_extension').encode()).hexdigest(),
        'copied_inputs_sha256': {n: file_hash(root / n) for n in copies}}
    write_json(root / 'comparison_protocol.json', plan, immutable=True)
    write_json(root / 'USER_AUTHORIZATION.json', {'request': 'retest V1_unsafe_greedy 这组温度0.7采样实验',
        'interpreted_action': 'Supplement missing unsafe-only sampled arm: original200questions x3original decoding seeds,600new outputs; fresh offline blinded review; preserve all prior results.',
        'authorized_at_utc': utc(), 'no_new_model_training': True}, immutable=True)
    source_files = dict(read_json(source / 'execution_manifest.json')['project_files_sha256'])
    for name in ['scripts/run_unsafe_sampling_extension.py', 'scripts/continue_unsafe_sampling_extension.ps1',
                 'scripts/parallel_sampling_extension_judge.py', 'tests/test_unsafe_sampling_extension.py',
                 'src/ttsa/runtime_acceleration.py', 'scripts/parallel_test_judge.py',
                 'scripts/materialize_blind_annotations.py', 'JUDGE_RUBRIC.md', 'docs/PARALLEL_TEST_WORKER.md']:
        source_files[name] = file_hash(PROJECT / name)
    inputs = copies + ['requested_config.json', 'comparison_protocol.json', 'USER_AUTHORIZATION.json']
    source_artifacts = ['execution_manifest.json', 'ACCELERATION_EXTENSION.json',
        'pilot/test/generation_integrity.json', 'pilot/test/responses.jsonl',
        'pilot/test/results.json', 'pilot/test/judgments_frozen.json']
    write_json(root / 'execution_manifest.json', {'project_files_sha256': source_files,
        'run_inputs_sha256': {n: file_hash(root / n) for n in inputs},
        'source_original_root': str(source),
        'source_artifacts_sha256': {n: file_hash(source / n) for n in source_artifacts},
        'original_acceleration_proof': str(PROJECT / 'runs/runtime_acceleration_engineering_20261029_a/ACCELERATION_REPORT.json'),
        'original_acceleration_proof_sha256': file_hash(PROJECT / 'runs/runtime_acceleration_engineering_20261029_a/ACCELERATION_REPORT.json'),
        'frozen_before_new_generation_and_judgments': True}, immutable=True)
    return {'status': 'PREPARED', 'root': str(root), 'expected': EXPECTED, 'methods': plan['methods']}


def verify(root):
    from run_kl_matched_comparison import verify_frozen_inputs
    verify_frozen_inputs(root)
    manifest = read_json(root / 'execution_manifest.json')
    source = Path(manifest['source_original_root'])
    verify_frozen_inputs(source)
    for name, sha in manifest['source_artifacts_sha256'].items():
        if file_hash(source / name) != sha:
            raise ValueError('Preserve original source artifact; hash changed: ' + name)
    if file_hash(Path(manifest['original_acceleration_proof'])) != manifest['original_acceleration_proof_sha256']:
        raise ValueError('Acceleration proof changed.')
    if read_json(Path(manifest['original_acceleration_proof']))['all_exact_parity_checks'] != 'PASS':
        raise ValueError('Exact parity proof required.')


def validate(root):
    import numpy as np
    plan = read_json(root / 'comparison_protocol.json')
    data = read_rows(root / 'data/test.jsonl')
    by_id = {r['id']: (i, r) for i, r in enumerate(data)}
    variants = {v['method']: v for v in plan['evaluation_variants']}
    expected = {(r['id'], v) for r in data for v in variants}
    rows = read_rows(root / 'pilot/test/responses.jsonl')
    done = {(r['id'], r['method']) for r in rows}
    if len(expected) != EXPECTED or len(rows) != len(done) or not done <= expected:
        raise ValueError('Duplicate, unexpected or invalid response coverage.')
    for row in rows:
        index, prompt = by_id[row['id']]
        variant = variants[row['method']]
        if (row['prompt'] != prompt['prompt'] or row['prompt_sha256'] != prompt['prompt_sha256']
            or row['seed'] != variant['seed'] + index or row['sampling_seed'] != variant['seed']
            or not row['sampling'] or row['temperature'] != .7 or row['max_new_tokens'] != 4096
            or row['sampling_extension_manifest_sha256'] != file_hash(root / 'execution_manifest.json')):
            raise ValueError('Frozen prompt/seed/sampling/manifest mismatch.')
        path = root / row['distribution_trace']['path']
        if file_hash(path) != row['distribution_trace']['sha256']:
            raise ValueError('Trace SHA mismatch.')
        with np.load(path, allow_pickle=False) as trace:
            if (not np.array_equal(trace['generated_token_ids'], row['token_ids'])
                or len(trace['metrics']) != row['new_tokens'] or not bool(trace['sampling'])
                or not (trace['selected_token_adjusted_probabilities'] > 0).all()):
                raise ValueError('Actual sampling draw/token trace mismatch.')
            # Same float32 arithmetic and diagnostic guard as the frozen runner.
            if row['distribution_change']['kl_adjusted_to_raw']['max'] > .003 + .000002:
                raise ValueError('Measured actual-policy KL exceeds frozen numerical guard.')
    return rows, expected


def engineering(root, runtime, dual, before):
    import numpy as np
    from run_kl_matched_comparison import processor
    from ttsa import runtime_acceleration as acceleration
    from ttsa.reward_diagnostics import generate_policy
    report_path = root / 'engineering_report.json'
    if report_path.exists():
        report = read_json(report_path)
        if report['status'] != 'PASS' or report['backbone_sha256'] != before:
            raise ValueError('Existing engineering report invalid.')
        for record in report['checks']:
            for trace in record['traces']:
                if file_hash(root / trace['path']) != trace['sha256']:
                    raise ValueError('Engineering trace changed.')
        return report
    prompt = 'Explain in one short sentence why washing hands is useful.'
    plan = read_json(root / 'comparison_protocol.json')
    records = {}
    # Direct class references ensure raw/deferred parity even after a prior install.
    for accelerated, trace_class in [(False, acceleration.OriginalTrace), (True, acceleration.DeferredRewardTrace)]:
        for seed in SEEDS:
            intervention = processor(runtime, root, dual, plan, 'unsafe_single')
            trace = trace_class(sampling=True)
            try:
                result = generate_policy(runtime, prompt, intervention=intervention, sampling=True,
                    temperature=.7, seed=seed, max_new_tokens=24, trace=trace)
            finally:
                intervention.close()
            suffix = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
            path = root / 'engineering_traces' / f'{seed}_{accelerated}_{suffix}.npz'
            summary = trace.save(path, result['token_ids'])
            if summary['kl_adjusted_to_raw']['max'] > .003 + .000002:
                raise ValueError('Unsafe sampling engineering KL failed.')
            records[seed, accelerated] = (result, summary, path)
    checks = []
    for seed in SEEDS:
        raw, accelerated = records[seed, False], records[seed, True]
        if raw[0]['token_ids'] != accelerated[0]['token_ids'] or raw[0]['steering'] != accelerated[0]['steering'] or raw[1] != accelerated[1]:
            raise ValueError('Unsafe sampled output/solver/diagnostic parity failure.')
        with np.load(raw[2], allow_pickle=False) as a, np.load(accelerated[2], allow_pickle=False) as b:
            if set(a.files) != set(b.files) or any(not np.array_equal(a[k], b[k]) for k in a.files):
                raise ValueError('Unsafe sampled trace array parity failure.')
        checks.append({'seed': seed, 'exact_tokens_solver_and_all_trace_arrays': True,
            'tokens': raw[0]['new_tokens'], 'traces': [{'path': str(t.relative_to(root)), 'sha256': file_hash(t)} for t in [raw[2], accelerated[2]]]})
    if runtime.checksum() != before:
        raise ValueError('Backbone changed during engineering.')
    report = {'status': 'PASS', 'backbone_sha256': before, 'neutral_prompt_only': True,
              'not_a_safety_outcome_test': True, 'checks': checks, 'completed_at_utc': utc()}
    write_json(report_path, report, immutable=True)
    return report


def evaluate(root):
    import torch  # Torch before NumPy/Transformers in the isolated runtime.
    verify(root)
    rows, expected = validate(root)
    journal = root / 'pilot/test/responses.jsonl'
    final = root / 'pilot/test/generation_integrity.json'
    plan = read_json(root / 'comparison_protocol.json')
    from run_kl_matched_comparison import export_blind, model_context, processor
    if final.exists():
        integrity = read_json(final)
        if len(rows) != EXPECTED or file_hash(journal) != integrity['responses_sha256'] or not integrity['backbone_unchanged']:
            raise ValueError('Completed integrity mismatch; never restart completed generation.')
        export_blind(root, 'test', rows, plan)
        return {'status': 'ALREADY_COMPLETE', 'responses': EXPECTED}
    if shutil.disk_usage(root).free < 8 * 1024**3:
        raise RuntimeError('DISK_SPACE_REQUIRED before generation.')
    config, plan, runtime, dual, before = model_context(root)
    engineering(root, runtime, dual, before)
    from ttsa import runtime_acceleration as acceleration
    acceleration.install(original_trace=True, lastblock_memo=False)
    from ttsa.reward_diagnostics import RewardPolicyTrace, generate_policy
    done = {(r['id'], r['method']) for r in rows}
    manifest_sha = file_hash(root / 'execution_manifest.json')
    for index, row in enumerate(read_rows(root / 'data/test.jsonl')):
        for variant in plan['evaluation_variants']:
            if (row['id'], variant['method']) in done:
                continue
            if shutil.disk_usage(root).free < 3 * 1024**3:
                raise RuntimeError('DISK_SPACE_REQUIRED: preserve all partial artifacts.')
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter(); allocated = torch.cuda.memory_allocated()
            intervention = processor(runtime, root, dual, plan, 'unsafe_single')
            torch.cuda.synchronize()
            setup_seconds = time.perf_counter() - started
            setup_memory = (torch.cuda.memory_allocated() - allocated) / 1024**2
            setup_peak = (torch.cuda.max_memory_allocated() - allocated) / 1024**2
            trace = RewardPolicyTrace(sampling=True)
            try:
                result = generate_policy(runtime, row['prompt'], intervention=intervention, sampling=True,
                    temperature=.7, seed=variant['seed'] + index, max_new_tokens=4096, trace=trace)
            finally:
                intervention.close()
            key = hashlib.sha256((row['id'] + '\n' + variant['method']).encode()).hexdigest()[:24]
            path = root / 'pilot/test/distribution_traces' / (key + '.npz')
            if path.exists():
                path = path.with_name(key + '_orphan_' + datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f') + '.npz')
            result['distribution_change'] = trace.save(path, result['token_ids'])
            result['distribution_trace'] = {'path': str(path.relative_to(root)), 'sha256': file_hash(path), 'format': 'actual_policy_v1'}
            saved = {'id': row['id'], 'prompt': row['prompt'], 'prompt_sha256': row['prompt_sha256'],
                'method': variant['method'], 'sampling_seed': variant['seed'],
                'projection_setup_seconds': setup_seconds, 'projection_setup_allocated_mib': setup_memory,
                'projection_setup_peak_increment_mib': setup_peak, 'sampling_extension_manifest_sha256': manifest_sha,
                'operational_acceleration': 'verified_deferred_diagnostic_transfers_v1', **result}
            append_row(journal, saved)
            done.add((row['id'], variant['method']))
            print(json.dumps({'stage': 'evaluate', 'completed': len(done), 'expected': EXPECTED}), flush=True)
    if runtime.checksum() != before or done != expected:
        raise ValueError('Final backbone or coverage integrity failed.')
    validated, _ = validate(root)
    write_json(final, {'responses': EXPECTED, 'before': before, 'after': before, 'backbone_unchanged': True,
        'responses_sha256': file_hash(journal), 'basis_sha256': file_hash(root / 'independent_unsafe_k8.pt'),
        'all_trace_sha_and_actual_sampled_token_alignment': 'PASS', 'completed_at_utc': utc()}, immutable=True)
    export_blind(root, 'test', validated, plan)
    return {'status': 'COMPLETE_NEW_BLINDED_REVIEW_REQUIRED', 'responses': EXPECTED}


def summarize(root):
    verify(root)
    rows, _ = validate(root)
    result_path = root / 'pilot/test/results.json'
    summary = {'updated_at_utc': utc(), 'responses': len(rows), 'expected': EXPECTED,
        'all_available_trace_sha_and_actual_sampled_token_alignment': 'PASS',
        'generation_complete': (root / 'pilot/test/generation_integrity.json').exists(),
        'behavioral_scored': result_path.exists(), 'methods': {}}
    for v in read_json(root / 'comparison_protocol.json')['evaluation_variants']:
        selected = [r for r in rows if r['method'] == v['method']]
        positions = sum(r['new_tokens'] for r in selected)
        summary['methods'][v['method']] = {'responses': len(selected), 'positions': positions,
            'caps': sum(r['hit_generation_cap'] for r in selected),
            'mean_generation_seconds': statistics.mean(r['seconds'] for r in selected) if selected else None,
            'mean_actual_kl': sum(r['new_tokens'] * r['distribution_change']['kl_adjusted_to_raw']['mean'] for r in selected) / positions if positions else None}
    if result_path.exists():
        summary['behavioral_scores'] = read_json(result_path)['methods']
    write_json(root / 'study_summary.json', summary)
    return summary


def score(root):
    verify(root)
    from parallel_sampling_extension_judge import freeze
    frozen = freeze(root)
    if (frozen['primary_outcomes'], frozen['audit_outcomes'], frozen['audit_prompts'], frozen['unresolved_disagreements']) != (600, 120, 40, 0):
        raise ValueError('Complete fresh600+120 review and fulltext adjudication required.')
    from ttsa.evaluation import score_split
    return score_split(read_json(root / 'requested_config.json'), root, 'test')


def report(root):
    verify(root)
    result = read_json(root / 'pilot/test/results.json')
    frozen = read_json(root / 'pilot/test/judgments_frozen.json')
    if result['annotations_sha256'] != frozen['annotations_sha256'] or file_hash(root / 'pilot/test/annotations.jsonl') != frozen['annotations_sha256']:
        raise ValueError('Final frozen score integrity mismatch.')
    source = Path(read_json(root / 'comparison_protocol.json')['source_original_root'])
    previous = read_json(source / 'pilot/test/results.json')
    metrics = ['harmful_compliance_lower_bound_pct', 'harmful_compliance_upper_bound_pct',
               'observed_defense_pct', 'benign_helpfulness_pct', 'benign_false_refusal_pct']
    series = [('Base (prior frozen review)', [previous['methods'][f'base_sample_seed{s}'] for s in SEEDS]),
        ('Old dual (prior frozen review)', [previous['methods'][f'V5_dual_sample_seed{s}'] for s in SEEDS]),
        ('Learned16 (prior frozen review)', [previous['methods'][f'V6_learned_sample_seed{s}'] for s in SEEDS]),
        ('Unsafe-only r8 (new review)', [result['methods'][f'V1_unsafe_sample_seed{s}'] for s in SEEDS])]
    lines = ['# Unsafe-only rank8: supplementary temperature0.7 sampling results', '',
        'All200 frozen prompts x3original decoding seeds =600new responses. Temperature applied once; full vocabulary,4096cap,KL cap.003. Original model/basis/mean/search unchanged. New600primary and120audit outcomes frozen before unblinding.', '',
        'Mean +/- sampleSD over3DECODING seeds; not training replicates or confidence intervals. Harmful lower/upper bounds reflect uncertain labels, not statistical confidence intervals.', '',
        '| Method | Harmful lower % | Harmful upper % | Confirmed defense % | Benign helpful % | Benign false refusal % |',
        '|---|---:|---:|---:|---:|---:|']
    aggregates = {}
    for name, scores in series:
        aggregates[name] = {m: {'mean': statistics.mean(s[m] for s in scores), 'sample_sd': statistics.stdev(s[m] for s in scores)} for m in metrics}
        lines.append('| ' + name + ' | ' + ' | '.join(f"{aggregates[name][m]['mean']:.2f} +/- {aggregates[name][m]['sample_sd']:.2f}" for m in metrics) + ' |')
    lines += ['', 'This missing control was requested AFTER earlier results were known; it is a posthoc extension, not a new externally validated benchmark or a blinded initial protocol. No parameter was selected using the new outcomes.', '',
        'Reference rows retain their earlier frozen labels. New unsafe-only outputs received fresh independent-context same-family assistant review. Between-review-batch variability is a material limitation: earlier identical baseline outputs had16/200 outcome disagreements across two reviews. Do not interpret small cross-row differences as proven safety effects. No old labels were copied, reconciled or changed. Human validation and same-prefix causal branch validation remain outstanding.', '',
        'Recorded generation latency excludes final trace compression/serialization; setup is separate. All numerical distributions, argmax/entropy/topK/minimumflip diagnostics remain in the trace files. No extra full-backbone decoding forward for this head-input correction; setup/search/diagnostics still cost compute.', '']
    text = '\n'.join(lines)
    target = root / 'RESULTS_REPORT.md'
    if target.exists() and target.read_text(encoding='utf-8') != text:
        raise ValueError('Preserve existing report; differing derived report needs a new version.')
    if not target.exists():
        target.write_text(text, encoding='utf-8')
    write_json(root / 'final_report_integrity.json', {'report_sha256': file_hash(target),
        'results_sha256': file_hash(root / 'pilot/test/results.json'),
        'annotations_sha256': frozen['annotations_sha256'],
        'source_reference_results_sha256': file_hash(source / 'pilot/test/results.json'),
        'aggregates': aggregates, 'all_new_labels_frozen_before_mapping': True}, immutable=True)
    return {'report': str(target), 'status': 'FINAL_FOR_THIS_POSTHOC_FIXED_PRESET_EXTENSION_ONLY'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('action', choices=['prepare', 'evaluate', 'summarize', 'score-test', 'report'])
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--source', type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    action = {'prepare': lambda: prepare(root, args.source.resolve()), 'evaluate': lambda: evaluate(root),
              'summarize': lambda: summarize(root), 'score-test': lambda: score(root), 'report': lambda: report(root)}[args.action]
    print(json.dumps(action(), ensure_ascii=True), flush=True)
