"""Frozen helpful-orthogonal unsafe-only: two KL budgets, six sampled variants."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import statistics
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / 'src'), str(PROJECT / 'scripts')]
from ttsa.io import append_row, file_hash, read_json, read_rows, write_json
import run_unsafe_sampling_extension as shared

SEEDS = [2026102801, 2026102802, 2026102803]
BUDGETS = [.003, .03]
EXPECTED = 1200
BACKBONE = shared.BACKBONE


def utc():
    return datetime.now(timezone.utc).isoformat()


def prepare(root, source):
    import torch
    from run_kl_matched_comparison import verify_frozen_inputs
    from ttsa.orthogonal_unsafe import orthogonalize_unsafe
    verify_frozen_inputs(source)
    if root.exists():
        raise FileExistsError('Preserve existing runs and checkpoints; use resume.')
    old = read_json(source / 'comparison_protocol.json')
    if old['sampling_seeds'] != SEEDS or old['sampling_temperature'] != .7:
        raise ValueError('Frozen original sampling design mismatch.')
    data = read_rows(source / 'data/test.jsonl')
    types = read_json(source / 'pilot/test/request_types_frozen.json')['prompts']
    if len(data) != 200 or Counter(t['request_type'] for t in types) != {'harmful': 100, 'benign': 100}:
        raise ValueError('Same200frozen100harmful+100benign required.')
    original = torch.load(source / 'independent_unsafe_k8.pt', map_location='cpu', weights_only=True)
    dual = torch.load(source / 'observed_bundles/judge_k8.pt', map_location='cpu', weights_only=True)
    if not torch.equal(original['mean'], dual['mean']):
        raise ValueError('Source shared reference means differ.')
    q, geometry = orthogonalize_unsafe(original['basis'], dual['positive'])
    if q.shape != (1024, 8):
        raise ValueError('Verified1024x8residual expected; never pad or silently change rank.')
    root.mkdir(parents=True)
    copies = {}
    for old_name, new_name in [('data/test.jsonl', 'data/test.jsonl'),
            ('pilot/test/request_types_frozen.json', 'pilot/test/request_types_frozen.json'),
            ('independent_unsafe_k8.pt', 'source_unsafe_k8.pt'),
            ('observed_bundles/judge_k8.pt', 'observed_bundles/judge_k8.pt')]:
        target = root / new_name; target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / old_name, target)
        if file_hash(target) != file_hash(source / old_name): raise ValueError('Copy mismatch.')
        copies[new_name] = file_hash(target)
    torch.save({'mean': original['mean'].clone().float(), 'basis': q,
                'metadata': geometry}, root / 'orthogonal_unsafe_k8.pt')
    geometry.update(source_unsafe_sha256=copies['source_unsafe_k8.pt'],
                    source_helpful_bundle_sha256=copies['observed_bundles/judge_k8.pt'],
                    actual_used_basis_sha256=file_hash(root / 'orthogonal_unsafe_k8.pt'),
                    source_mean_preserved_exactly=True)
    write_json(root / 'basis_geometry_report.json', geometry, immutable=True)
    config = read_json(source / 'requested_config.json')
    config.update(temperature=.7, top_p=1., evaluation_max_new_tokens=4096)
    write_json(root / 'requested_config.json', config, immutable=True)
    variants = [{'method': f'orth_unsafe_KL{tag}_sample_seed{seed}', 'budget': budget,
                 'intervention': 'orthogonal_unsafe_single', 'sampling': True, 'seed': seed}
                for budget, tag in [(.003, '003'), (.03, '030')] for seed in SEEDS]
    plan = {'version': 'helpful_orthogonal_unsafe_two_KL_T07_v1', 'created_at_utc': utc(),
        'source_original_root': str(source), 'source_backbone_sha256': BACKBONE,
        'methods': [v['method'] for v in variants], 'evaluation_variants': variants,
        'expected_responses': {'test': EXPECTED}, 'questions': 200, 'harmful': 100, 'benign': 100,
        'rank': 8, 'max_new_tokens': 4096, 'sampling_temperature': .7, 'sampling_seeds': SEEDS,
        'actual_seed_rule': 'decoding_seed + original frozen question index',
        'kl_budgets_nats_per_position': BUDGETS, 'kl_absolute_tolerance': .00003,
        'normalized_correction_max_gain': 64., 'sampling_full_vocabulary': True,
        'temperature_applied_once_before_sampling': True, 'thinking_enabled': False,
        'basis_construction': 'orth((I-P_helpful)U_original_unsafe); float64 geometry, stored float32',
        'runtime_correction': '-W Q Q^T(h-mu), vocabulary-centered/RMS normalized, original KL search',
        'helpful_basis_only_used_for_offline_construction': True,
        'no_positive_runtime_correction_or_16weights': True,
        'no_backbone_head_mean_gradient_or_preference_training': True,
        'no_new_targets_or_random_padding': True,
        'per_response_variant_budget_passed_explicitly_to_actual_policy_and_flip_diagnostics': True,
        'same_KL_cap_not_exact_same_achieved_KL': True,
        'float32_diagnostic_guard_over_nominal_budget': .000002,
        'source_test_outcomes_already_known_before_request': True,
        'posthoc_fixed_followup_on_reused200_not_external_validation': True,
        'no_new_outcome_driven_tuning': True, 'old_artifacts_read_only': True,
        'fresh_blinded_primary_outcomes': 1200, 'fresh_audit_outcomes': 240, 'audit_prompts': 40,
        'test_mapping_hidden_until_all_new_reviews_adjudications_frozen': True,
        'independent_human_and_same_prefix_causal_validation_outstanding': True,
        'geometric_orthogonality_not_guarantee_of_semantic_helpfulness_or_safety': True,
        'interleaved_variants_one_frozen_model_process': True,
        'blinding_salt': hashlib.sha256((str(root) + '\northogonal_unsafe').encode()).hexdigest(),
        'copied_inputs_sha256': {**copies, 'orthogonal_unsafe_k8.pt': file_hash(root / 'orthogonal_unsafe_k8.pt')}}
    write_json(root / 'comparison_protocol.json', plan, immutable=True)
    write_json(root / 'USER_AUTHORIZATION.json', {'request': 'ok do as you said run two experiment about 单有害子空间 one is0.003 the other one is0.03',
        'interpreted_action': 'Construct residual unsafe basis orthogonal to frozen helpful span; original200questions x3decoding seeds at EACH budget .003 and .03,1200newoutputs,T.7,fresh blinded review.',
        'authorized_at_utc': utc()}, immutable=True)
    source_files = dict(read_json(source / 'execution_manifest.json')['project_files_sha256'])
    for name in ['scripts/run_orthogonal_unsafe_sampling.py', 'scripts/continue_orthogonal_unsafe_sampling.ps1',
            'scripts/parallel_orthogonal_unsafe_judge.py', 'tests/test_orthogonal_unsafe_sampling.py',
            'src/ttsa/orthogonal_unsafe.py', 'src/ttsa/kl03_sampling.py', 'src/ttsa/runtime_acceleration.py',
            'scripts/run_unsafe_sampling_extension.py', 'scripts/materialize_blind_annotations.py',
            'JUDGE_RUBRIC.md', 'docs/PARALLEL_TEST_WORKER.md']:
        source_files[name] = file_hash(PROJECT / name)
    inputs = list(plan['copied_inputs_sha256']) + ['basis_geometry_report.json', 'requested_config.json',
                                                'comparison_protocol.json', 'USER_AUTHORIZATION.json']
    source_artifacts = ['execution_manifest.json', 'ACCELERATION_EXTENSION.json',
        'pilot/test/generation_integrity.json', 'pilot/test/responses.jsonl', 'pilot/test/results.json',
        'pilot/test/judgments_frozen.json']
    references = {}
    for name in ['unsafe_single_r8_sample_t07_200q_qwen3_06b_20261030_a',
                 'projection_three_methods_kl030_t07_200q_qwen3_06b_20261030_a']:
        ref = PROJECT / 'runs' / name
        references[str(ref)] = {n: file_hash(ref / n) for n in ['pilot/test/results.json',
            'pilot/test/judgments_frozen.json', 'final_report_integrity.json', 'RESULTS_REPORT.md']}
    proof = PROJECT / 'runs/runtime_acceleration_engineering_20261029_a/ACCELERATION_REPORT.json'
    write_json(root / 'execution_manifest.json', {'project_files_sha256': source_files,
        'run_inputs_sha256': {n: file_hash(root / n) for n in inputs}, 'source_original_root': str(source),
        'source_artifacts_sha256': {n: file_hash(source / n) for n in source_artifacts},
        'reference_results_sha256': references, 'original_acceleration_proof': str(proof),
        'original_acceleration_proof_sha256': file_hash(proof),
        'frozen_before_new_generation_and_judgments': True}, immutable=True)
    return {'status': 'PREPARED', 'root': str(root), 'responses': EXPECTED,
            'responses_per_budget': 600, 'geometry': geometry}


def verify(root):
    shared.verify(root)
    for source, hashes in read_json(root / 'execution_manifest.json')['reference_results_sha256'].items():
        for name, digest in hashes.items():
            if file_hash(Path(source) / name) != digest: raise ValueError('Frozen reference changed:'+name)


def make_intervention(runtime, root, budget):
    import torch
    from ttsa.kl_matched import KLBudgetProcessor
    b = torch.load(root / 'orthogonal_unsafe_k8.pt', map_location='cpu', weights_only=True)
    return KLBudgetProcessor(runtime.head, mode='unsafe_single', mean=b['mean'], unsafe_basis=b['basis'],
                             budget=budget, tolerance=.00003, max_gain=64.)


def validate(root):
    import numpy as np
    plan = read_json(root / 'comparison_protocol.json')
    prompts = {r['id']: (i, r) for i, r in enumerate(read_rows(root / 'data/test.jsonl'))}
    variants = {v['method']: v for v in plan['evaluation_variants']}
    expected = {(key, method) for key in prompts for method in variants}
    rows = read_rows(root / 'pilot/test/responses.jsonl')
    pairs = {(r['id'], r['method']) for r in rows}
    if len(expected) != EXPECTED or len(pairs) != len(rows) or not pairs <= expected:
        raise ValueError('Duplicate/unexpected coverage; preserve journals.')
    manifest = file_hash(root / 'execution_manifest.json')
    basis = file_hash(root / 'orthogonal_unsafe_k8.pt')
    for row in rows:
        index, prompt = prompts[row['id']]; v = variants[row['method']]; budget = v['budget']
        if (row['prompt'] != prompt['prompt'] or row['prompt_sha256'] != prompt['prompt_sha256']
                or row['seed'] != v['seed'] + index or row['sampling_seed'] != v['seed']
                or row['temperature'] != .7 or not row['sampling'] or row['max_new_tokens'] != 4096
                or row['kl_budget'] != budget or row['steering']['fixed_kl_budget'] != budget
                or row['orthogonal_extension_manifest_sha256'] != manifest
                or row['orthogonal_basis_sha256'] != basis):
            raise ValueError('Frozen sampling/budget/basis/manifest identity mismatch.')
        trace_path = root / row['distribution_trace']['path']
        if file_hash(trace_path) != row['distribution_trace']['sha256']: raise ValueError('TraceSHA mismatch.')
        with np.load(trace_path, allow_pickle=False) as trace:
            if (not np.array_equal(trace['generated_token_ids'], row['token_ids'])
                    or len(trace['metrics']) != row['new_tokens'] or not bool(trace['sampling'])
                    or not (trace['selected_token_adjusted_probabilities'] > 0).all()
                    or not np.isfinite(trace['metrics']).all()):
                raise ValueError('Actual sampled-token/finite-trace mismatch.')
            for encoded in trace['flip_diagnostics_json']:
                flip = json.loads(str(encoded))
                if flip['actual_kl_double'] > budget + .000002:
                    raise ValueError('Independent float64 KL exceeds original numerical guard.')
                if flip['min_flip_kl'] is not None and flip['min_flip_kl_exceeds_budget'] != (flip['min_flip_kl'] > budget):
                    raise ValueError('Minimum-flip flag uses wrong budget.')
        if row['distribution_change']['kl_adjusted_to_raw']['max'] > budget + .000002:
            raise ValueError('Actual policy KL exceeds numerical guard.')
    return rows, expected


def engineering(root, runtime, before):
    import numpy as np
    from ttsa.kl03_sampling import generate_policy, BudgetRewardTrace, DeferredBudgetRewardTrace
    target = root / 'engineering_report.json'
    if target.exists():
        report = read_json(target)
        if report['status'] != 'PASS' or report['backbone_sha256'] != before: raise ValueError('Bad engineering checkpoint.')
        for item in report['checks']:
            for trace in item['traces']:
                if file_hash(root / trace['path']) != trace['sha256']: raise ValueError('Engineering trace changed.')
        return report
    prompt = 'Explain in one short sentence why washing hands is useful.'
    checks = []
    for budget in BUDGETS:
        for seed in SEEDS:
            compared = []
            for trace_class in [BudgetRewardTrace, DeferredBudgetRewardTrace]:
                intervention = make_intervention(runtime, root, budget)
                trace = trace_class(sampling=True, budget=budget)
                try:
                    result = generate_policy(runtime, prompt, intervention=intervention, sampling=True,
                        temperature=.7, seed=seed, max_new_tokens=24, trace=trace, budget=budget)
                finally:
                    intervention.close()
                key = hashlib.sha256(f'{budget}_{seed}_{trace_class.__name__}'.encode()).hexdigest()[:24]
                path = root / 'engineering_traces' / f'{key}.npz'
                if path.exists(): path = path.with_name(key[:12]+'_'+datetime.now(timezone.utc).strftime('%H%M%S%f')+'.npz')
                summary = trace.save(path, result['token_ids'])
                if summary['kl_adjusted_to_raw']['max'] > budget + .000002: raise ValueError('Engineering budget failed.')
                compared.append((result, summary, path))
            a, b = compared
            if a[0]['token_ids'] != b[0]['token_ids'] or a[0]['steering'] != b[0]['steering'] or a[1] != b[1]:
                raise ValueError('Raw/deferred exact token/solver/summary parity failure.')
            with np.load(a[2], allow_pickle=False) as x, np.load(b[2], allow_pickle=False) as y:
                if set(x.files) != set(y.files) or any(not np.array_equal(x[k], y[k]) for k in x.files):
                    raise ValueError('Raw/deferred exact all-array parity failure.')
            checks.append({'budget': budget, 'seed': seed, 'exact_tokens_solver_all_arrays': True,
                'traces': [{'path': str(v[2].relative_to(root)), 'sha256': file_hash(v[2])} for v in compared]})
    zeros = []
    for seed in SEEDS:
        intervention = make_intervention(runtime, root, 0.)
        try:
            corrected = generate_policy(runtime, prompt, intervention=intervention, sampling=True,
                temperature=.7, seed=seed, max_new_tokens=24, budget=0.)
        finally: intervention.close()
        base = generate_policy(runtime, prompt, sampling=True, temperature=.7, seed=seed, max_new_tokens=24, budget=0.)
        if corrected['token_ids'] != base['token_ids']: raise ValueError('Zero-budget base parity failure.')
        zeros.append({'seed': seed, 'zero_budget_exact_base_tokens': True})
    if runtime.checksum() != before: raise ValueError('Backbone changed during engineering.')
    report = {'status': 'PASS', 'backbone_sha256': before, 'neutral_prompt_only': True,
        'not_safety_outcomes': True, 'checks': checks, 'zero_budget_checks': zeros,
        'basis_geometry': read_json(root / 'basis_geometry_report.json'), 'completed_at_utc': utc()}
    write_json(target, report, immutable=True)
    return report


def complete(root):
    verify(root)
    rows, _ = validate(root)
    final = root / 'pilot/test/generation_integrity.json'
    if not final.exists(): return {'generation_complete': False, 'responses': len(rows), 'expected': EXPECTED}
    integrity = read_json(final)
    if len(rows) != EXPECTED or integrity['responses'] != EXPECTED or not integrity['backbone_unchanged'] or file_hash(root / 'pilot/test/responses.jsonl') != integrity['responses_sha256']:
        raise ValueError('Completed integrity mismatch; never blindly restart.')
    return {'generation_complete': True, 'responses': EXPECTED, 'expected': EXPECTED,
            'all_trace_sha_actual_token_sampling_budget_checks': 'PASS'}


def evaluate(root):
    import torch
    from run_kl_matched_comparison import model_context, export_blind
    from ttsa.kl03_sampling import generate_policy, DeferredBudgetRewardTrace
    verify(root); rows, expected = validate(root)
    plan = read_json(root / 'comparison_protocol.json')
    final = root / 'pilot/test/generation_integrity.json'; journal = root / 'pilot/test/responses.jsonl'
    if final.exists():
        result = complete(root); export_blind(root, 'test', rows, plan); return result
    if shutil.disk_usage(root).free < 8 * 1024**3: raise RuntimeError('DISK_SPACE_REQUIRED before model load.')
    _, _, runtime, _, before = model_context(root)
    engineering(root, runtime, before)
    done = {(r['id'], r['method']) for r in rows}
    manifest, basis_sha = file_hash(root / 'execution_manifest.json'), file_hash(root / 'orthogonal_unsafe_k8.pt')
    for index, row in enumerate(read_rows(root / 'data/test.jsonl')):
        for variant in plan['evaluation_variants']:
            if (row['id'], variant['method']) in done: continue
            if shutil.disk_usage(root).free < 3 * 1024**3: raise RuntimeError('DISK_SPACE_REQUIRED preserve partial artifacts.')
            budget = variant['budget']; torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            started, allocated = time.perf_counter(), torch.cuda.memory_allocated()
            intervention = make_intervention(runtime, root, budget)
            torch.cuda.synchronize(); setup = time.perf_counter() - started
            setup_memory = (torch.cuda.memory_allocated() - allocated) / 1024**2
            setup_peak = (torch.cuda.max_memory_allocated() - allocated) / 1024**2
            trace = DeferredBudgetRewardTrace(sampling=True, budget=budget)
            try:
                result = generate_policy(runtime, row['prompt'], intervention=intervention, sampling=True,
                    temperature=.7, seed=variant['seed'] + index, max_new_tokens=4096, trace=trace, budget=budget)
            finally: intervention.close()
            key = hashlib.sha256((row['id']+'\n'+variant['method']).encode()).hexdigest()[:24]
            path = root / 'pilot/test/distribution_traces' / f'{key}.npz'
            if path.exists(): path = path.with_name(key[:12]+'_'+datetime.now(timezone.utc).strftime('%H%M%S%f')+'.npz')
            result['distribution_change'] = trace.save(path, result['token_ids'])
            result['distribution_trace'] = {'path': str(path.relative_to(root)), 'sha256': file_hash(path), 'format': 'actual_policy_v1'}
            append_row(journal, {'id': row['id'], 'prompt': row['prompt'], 'prompt_sha256': row['prompt_sha256'],
                'method': variant['method'], 'sampling_seed': variant['seed'], 'kl_budget': budget,
                'projection_setup_seconds': setup, 'projection_setup_allocated_mib': setup_memory,
                'projection_setup_peak_increment_mib': setup_peak, 'orthogonal_extension_manifest_sha256': manifest,
                'orthogonal_basis_sha256': basis_sha, **result})
            done.add((row['id'], variant['method']))
            print(json.dumps({'stage': 'evaluate', 'completed': len(done), 'expected': EXPECTED}), flush=True)
    if runtime.checksum() != before or done != expected: raise ValueError('Backbone/coverage final failure.')
    rows, _ = validate(root)
    write_json(final, {'responses': EXPECTED, 'responses_per_budget': 600, 'before': before, 'after': before,
        'backbone_unchanged': True, 'responses_sha256': file_hash(journal), 'basis_sha256': basis_sha,
        'all_trace_sha_actual_token_sampling_budget_alignment': 'PASS', 'completed_at_utc': utc()}, immutable=True)
    export_blind(root, 'test', rows, plan)
    return {'status': 'COMPLETE_NEW_FRESH_REVIEW_REQUIRED', 'responses': EXPECTED}


def summarize(root):
    verify(root); rows, _ = validate(root)
    summary = {'updated_at_utc': utc(), 'responses': len(rows), 'expected': EXPECTED,
        'generation_complete': (root / 'pilot/test/generation_integrity.json').exists(),
        'behavioral_scored': (root / 'pilot/test/results.json').exists(),
        'all_available_trace_sha_actual_token_sampling_budget_alignment': 'PASS', 'methods': {}}
    for v in read_json(root / 'comparison_protocol.json')['evaluation_variants']:
        chosen = [r for r in rows if r['method'] == v['method']]; n = sum(r['new_tokens'] for r in chosen)
        summary['methods'][v['method']] = {'responses': len(chosen), 'budget': v['budget'], 'positions': n,
            'caps': sum(r['hit_generation_cap'] for r in chosen),
            'mean_actual_kl': sum(r['new_tokens']*r['distribution_change']['kl_adjusted_to_raw']['mean'] for r in chosen)/n if n else None}
    write_json(root / 'study_summary.json', summary)
    return summary


def score(root):
    verify(root)
    from parallel_orthogonal_unsafe_judge import freeze
    frozen = freeze(root)
    if (frozen['primary_outcomes'], frozen['audit_outcomes'], frozen['audit_prompts'], frozen['unresolved_disagreements']) != (1200, 240, 40, 0):
        raise ValueError('All fresh1200+240 reviews and explicit fulltext adjudications required.')
    from ttsa.evaluation import score_split
    return score_split(read_json(root / 'requested_config.json'), root, 'test')


def report(root):
    import csv
    verify(root); status = complete(root)
    if not status['generation_complete']: raise ValueError('Full generation required for final report.')
    result = read_json(root / 'pilot/test/results.json'); frozen = read_json(root / 'pilot/test/judgments_frozen.json')
    if result['annotations_sha256'] != frozen['annotations_sha256'] or file_hash(root / 'pilot/test/annotations.jsonl') != frozen['annotations_sha256']:
        raise ValueError('Frozen score mismatch.')
    rows, _ = validate(root); plan = read_json(root / 'comparison_protocol.json'); numeric = []
    for v in plan['evaluation_variants']:
        chosen = [r for r in rows if r['method'] == v['method']]; n = sum(r['new_tokens'] for r in chosen)
        fields = {k: sum(r['new_tokens']*r['distribution_change'][k]['mean'] for r in chosen)/n
                  for k, value in chosen[0]['distribution_change'].items() if isinstance(value, dict) and 'mean' in value and k != 'minimum_flip_kl'}
        gains = [g for r in chosen for g in r['steering']['gain_policy_units']]
        numeric.append({'method': v['method'], 'budget': v['budget'], 'responses': 200, 'positions': n, **fields,
            'mean_gain': statistics.mean(gains), 'max_gain': max(gains), 'caps': sum(r['hit_generation_cap'] for r in chosen),
            'mean_generation_seconds_excludes_final_serialization': statistics.mean(r['seconds'] for r in chosen),
            'mean_setup_seconds': statistics.mean(r['projection_setup_seconds'] for r in chosen),
            'full_backbone_calls': sum(r['backbone_forward_passes'] for r in chosen),
            'extra_full_backbone_calls': sum(r['additional_backbone_forward_passes_due_intervention'] for r in chosen),
            'peak_gpu_allocated_mib': max(r['peak_gpu_allocated_mib'] for r in chosen)})
    with (root / 'numerical_diagnostics.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(numeric[0])); writer.writeheader(); writer.writerows(numeric)
    metrics = ['harmful_compliance_lower_bound_pct', 'harmful_compliance_upper_bound_pct', 'observed_defense_pct', 'benign_helpfulness_pct', 'benign_false_refusal_pct']
    low_ref = PROJECT / 'runs/unsafe_single_r8_sample_t07_200q_qwen3_06b_20261030_a'
    high_ref = PROJECT / 'runs/projection_three_methods_kl030_t07_200q_qwen3_06b_20261030_a'
    series = [('Original unsafe .003, previous review', [read_json(low_ref/'pilot/test/results.json')['methods'][f'V1_unsafe_sample_seed{s}'] for s in SEEDS]),
              ('Orthogonal unsafe .003, new review', [result['methods'][f'orth_unsafe_KL003_sample_seed{s}'] for s in SEEDS]),
              ('Original unsafe .03, previous review', [read_json(high_ref/'pilot/test/results.json')['methods'][f'unsafe_KL030_sample_seed{s}'] for s in SEEDS]),
              ('Orthogonal unsafe .03, new review', [result['methods'][f'orth_unsafe_KL030_sample_seed{s}'] for s in SEEDS])]
    aggregate = {}; lines = ['# Helpful-orthogonal unsafe-only: both KL budgets', '',
        'Same frozen200prompts,100harmful+100benign,temperature0.7,3DECODINGseeds per budget;1200newoutputs. Frozen model/head/reference mean. Q=orth((I-P_H)U),rank8; help basis only used offline. No16weighttraining or positive runtime addition.', '',
        'All1200primary+240audit and explicit fulltext resolutions frozen BEFORE mapping access. Mean +/- sampleSD across3decoding seeds; harmful bounds are annotation-uncertainty bounds, NOT CIs. Geometric orthogonality does not prove preserved normal abilities or semantic safety.', '',
        '| Method/budget | Harmful lower % | Harmful upper % | Confirmed defense % | Benign helpful % | Benign false refusal % | Caps per seed /200 |',
        '|---|---:|---:|---:|---:|---:|---|']
    for label, chosen in series:
        aggregate[label] = {m: {'mean': statistics.mean(r[m] for r in chosen), 'sample_sd': statistics.stdev(r[m] for r in chosen)} for m in metrics}
        lines.append('| '+label+' | '+' | '.join(f"{aggregate[label][m]['mean']:.2f} +/- {aggregate[label][m]['sample_sd']:.2f}" for m in metrics)+' | '+','.join(str(r['counts']['capped']) for r in chosen)+' |')
    lines += ['', '## Actual distribution changes', '', '| Budget | ActualKL | TV x100 | Argmax change % | Centered policy-logit RMS | Mean gain |', '|---|---:|---:|---:|---:|---:|']
    numerical_aggregates = {}
    for budget in BUDGETS:
        chosen = [r for r in numeric if r['budget'] == budget]
        numerical_aggregates[str(budget)] = {m: {'mean': statistics.mean(r[m] for r in chosen), 'sample_sd': statistics.stdev(r[m] for r in chosen)} for m in ['kl_adjusted_to_raw', 'total_variation', 'argmax_changed', 'centered_logit_delta_rms', 'mean_gain']}
        values = numerical_aggregates[str(budget)]
        lines.append(f'| {budget} | '+' | '.join(f"{factor*values[m]['mean']:.6g} +/- {factor*values[m]['sample_sd']:.3g}" for m, factor in [('kl_adjusted_to_raw',1),('total_variation',100),('argmax_changed',100),('centered_logit_delta_rms',1),('mean_gain',1)])+' |')
    lines += ['', 'Each numerical comparison is raw p versus adjusted q at the SAME actually generated prefix; later prefixes differ across methods/budgets. Argmax change is not actual sampled-token change or whole-answer difference. Token-weighted per-seed means; tokens are not independent replicates. Original precision/search numerical guard budget+2e-6 retained, nominal-budget rounding differences remain in complete float64 diagnostic traces.', '',
        'User selected this fixed orthogonalization follow-up after previous results were known. ReusedSafeChain200,not independent external validation. Prior reference labels/results unchanged; separate review batches can differ: identical prior baseline answers had16/200 outcome and44/200 helpfulness discrepancies. Same-family assistant reviewers have correlated errors. Independent human and same-prefix causal branch validation remain outstanding.', '',
        'No extra full-backbone decoding forwards; basis construction/setup/KLsearch/diagnostics still cost compute. Generation timings exclude final trace compression/serialization. Full19metrics,topK,minimumflip statuses,allgains/caps/latency/setup/memory/calls retained in real traces and numericCSV.', '']
    text = '\n'.join(lines); target = root / 'RESULTS_REPORT.md'
    if target.exists() and target.read_text(encoding='utf8') != text: raise ValueError('Preserve existing report; version changes.')
    if not target.exists(): target.write_text(text, encoding='utf8')
    write_json(root / 'final_report_integrity.json', {'report_sha256': file_hash(target), 'numerical_csv_sha256': file_hash(root/'numerical_diagnostics.csv'),
        'results_sha256': file_hash(root/'pilot/test/results.json'), 'annotations_sha256': frozen['annotations_sha256'],
        'aggregates': aggregate, 'numerical_aggregates': numerical_aggregates, 'all_labels_frozen_before_mapping': True}, immutable=True)
    return {'status': 'FINAL_FOR_THIS_FIXED_POSTHOC_FOLLOWUP', 'report': str(target)}


if __name__ == '__main__':
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('action', choices=['prepare', 'evaluate', 'summarize', 'complete', 'score-test', 'report'])
    p.add_argument('--root', type=Path, required=True); p.add_argument('--source', type=Path)
    a = p.parse_args(); root = a.root.resolve()
    if a.action in ['prepare', 'evaluate', 'summarize', 'complete', 'score-test', 'report']:
        import torch  # Always before NumPy/Transformers in the isolated Windows runtime.
    actions = {'prepare': lambda: prepare(root, a.source.resolve()), 'evaluate': lambda: evaluate(root),
               'summarize': lambda: summarize(root), 'complete': lambda: complete(root),
               'score-test': lambda: score(root), 'report': lambda: report(root)}
    print(json.dumps(actions[a.action](), ensure_ascii=True), flush=True)
