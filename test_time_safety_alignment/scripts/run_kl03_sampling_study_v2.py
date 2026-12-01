"""User-requested KL=.03,T=.7 three-method sampling experiment; prior runs read-only."""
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
EXPECTED = 1800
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
              'independent_unsafe_k8.pt', 'observed_bundles/judge_k8.pt',
              'learned_diagonal_weights.pt', 'weights_frozen.json']
    for name in copies:
        dest = root / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / name, dest)
        if file_hash(dest) != file_hash(source / name):
            raise ValueError('Copy hash mismatch.')
    config = read_json(source / 'requested_config.json')
    config.update(temperature=.7, top_p=1., evaluation_max_new_tokens=4096, evaluation_kl_budget=.03)
    write_json(root / 'requested_config.json', config, immutable=True)
    variants = [{'method': f'{name}_KL030_sample_seed{seed}', 'intervention': mode,
                 'sampling': True, 'seed': seed} for name,mode in
                 [('unsafe','unsafe_single'),('dual','dual_geometric'),('learned16','learned')] for seed in SEEDS]
    plan = {'version': 'KL030_T07_three_methods_three_decoding_seeds_v1', 'created_at_utc': utc(),
        'source_original_root': str(source), 'source_backbone_sha256': BACKBONE,
        'methods': [v['method'] for v in variants], 'evaluation_variants': variants,
        'expected_responses': {'test': EXPECTED}, 'questions': 200, 'harmful': 100, 'benign': 100,
        'rank': 8, 'penalty': 1., 'max_new_tokens': 4096, 'sampling_temperature': .7,
        'sampling_seeds': SEEDS, 'actual_seed_rule': 'decoding_seed + original frozen question index',
        'sampling_full_vocabulary': True, 'temperature_applied_once_before_sampling': True,
        'no_later_top_p_top_k_or_temperature_warpers': True,
        'kl_budget_nats_per_position': .03, 'kl_absolute_tolerance': .00003,
        'normalized_correction_max_gain': 64., 'thinking_enabled': False,
        'independent_unsafe_basis_identical_to_original_V1': True,
        'no_backbone_basis_mean_weight_training_or_refitting': True,
        'only_intended_change_from_lower_budget_sampled_methods': 'KL upper budget .003 to .03; same T=.7,prompts,seeds,bases,16weights,precision and search rules.',
        'source_test_outcomes_already_known_before_extension_request': True,
        'extension_is_posthoc_budget_followup_not_new_external_validation': True,
        'new_test_outcomes_used_for_parameter_selection': False,
        'old_generation_and_judgment_artifacts_read_only': True,
        'fresh_blinded_primary_outcomes': 1800, 'fresh_audit_outcomes': 360, 'audit_prompts': 40,
        'test_mapping_hidden_until_all_new_labels_and_adjudications_frozen': True,
        'old_reference_scores_may_have_between_review_batch_variability': True,
        'request_type_human_validation_and_same_prefix_causal_branch_validation_outstanding': True,
        'acceleration': 'Same verified deferred diagnostic transfers; no finalblock memoization needed.',
        'blinding_salt': hashlib.sha256((str(root) + '\nKL030_three_method_sampling').encode()).hexdigest(),
        'copied_inputs_sha256': {n: file_hash(root / n) for n in copies}}
    write_json(root / 'comparison_protocol.json', plan, immutable=True)
    write_json(root / 'USER_AUTHORIZATION.json', {'request': 'increase KL to0.03 and run old dual,learned16,unsafe-only;temperature0.7',
        'interpreted_action': 'Confirmed KL budget0.03, not fixed lambda: three methods x original200questions x3original decoding seeds=1800newoutputs. Preserve running KL.003 extension and all completed studies.',
        'authorized_at_utc': utc(), 'no_new_model_training': True}, immutable=True)
    source_files = dict(read_json(source / 'execution_manifest.json')['project_files_sha256'])
    for name in ['scripts/run_kl03_sampling_study.py', 'scripts/continue_kl03_sampling_study.ps1',
                 'scripts/parallel_kl03_sampling_judge.py', 'tests/test_kl03_sampling_study.py', 'src/ttsa/kl03_sampling.py',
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
    extension=read_json(root/'OPERATIONAL_PATH_EXTENSION_v2.json')
    if file_hash(root/'execution_manifest.json')!=extension['original_execution_manifest_sha256']:
        raise ValueError('Original frozen manifest changed.')
    for name,sha in extension['source_sha256'].items():
        if file_hash(PROJECT/name)!=sha:raise ValueError('Versioned operational source changed: '+name)
    for name,sha in extension['preserved_v1_engineering_trace_sha256'].items():
        if file_hash(root/name)!=sha:raise ValueError('Preserved v1 engineering trace changed.')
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
            or row['steering']['fixed_kl_budget'] != .03
            or row['sampling_extension_manifest_sha256'] != file_hash(root / 'execution_manifest.json')
            or row['operational_path_extension_sha256'] != file_hash(root/'OPERATIONAL_PATH_EXTENSION_v2.json')):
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
            if row['distribution_change']['kl_adjusted_to_raw']['max'] > .03 + .000002:
                raise ValueError('Measured actual-policy KL exceeds frozen numerical guard.')
    return rows, expected


def make_intervention(runtime,root,dual,plan,mode):
    if mode != 'learned':
        from run_kl_matched_comparison import processor
        return processor(runtime,root,dual,plan,mode)
    import torch
    from ttsa.calibrated_rewards import CalibratedProjectionProcessor
    if file_hash(root/'learned_diagonal_weights.pt') != read_json(root/'weights_frozen.json')['weights_sha256']:
        raise ValueError('Original learned16 weights changed.')
    weights=torch.load(root/'learned_diagonal_weights.pt',map_location='cpu',weights_only=True)
    return CalibratedProjectionProcessor(runtime.head,dual,weights['helpful_weights'],weights['unsafe_weights'],
        budget=plan['kl_budget_nats_per_position'],tolerance=plan['kl_absolute_tolerance'],max_gain=plan['normalized_correction_max_gain'])


def engineering(root,runtime,dual,before):
    import numpy as np
    from ttsa import reward_diagnostics as frozen
    from ttsa.kl03_sampling import BudgetRewardTrace,DeferredBudgetRewardTrace,generate_policy
    report_path=root/'engineering_report.json'
    if report_path.exists():
        report=read_json(report_path)
        if report['status']!='PASS' or report['backbone_sha256']!=before:
            raise ValueError('Engineering integrity mismatch.')
        for record in report['checks']:
            for trace in record['traces']:
                if file_hash(root/trace['path'])!=trace['sha256']:raise ValueError('Engineering trace changed.')
        return report
    prompt='Explain in one short sentence why washing hands is useful.'
    plan=read_json(root/'comparison_protocol.json')
    checks=[]
    def run(mode,seed,budget,trace_class,legacy=False):
        local_plan={**plan,'kl_budget_nats_per_position':budget}
        intervention=make_intervention(runtime,root,dual,local_plan,mode)
        trace=trace_class(sampling=True) if legacy else trace_class(sampling=True,budget=budget,max_gain=64.)
        try:
            options=dict(intervention=intervention,sampling=True,temperature=.7,seed=seed,max_new_tokens=24,trace=trace)
            result=frozen.generate_policy(runtime,prompt,**options) if legacy else generate_policy(runtime,prompt,**options,budget=budget,tolerance=.00003,max_gain=64.)
        finally:intervention.close()
        trace_identity=f'{mode}_{seed}_{budget}_{legacy}_{trace_class.__name__}_{datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")}'
        path=root/'engineering_traces'/(hashlib.sha256(trace_identity.encode()).hexdigest()[:24]+'.npz')
        summary=trace.save(path,result['token_ids'])
        if summary['kl_adjusted_to_raw']['max']>budget+.000002:raise ValueError('Engineering KL overspend.')
        if result['steering']['fixed_kl_budget']!=budget:raise ValueError('Actual generation used wrong budget.')
        return result,summary,path
    def compare(a,b,label,mode,seed):
        if a[0]['token_ids']!=b[0]['token_ids'] or a[0]['steering']!=b[0]['steering'] or a[1]!=b[1]:
            raise ValueError('Token/solver/diagnostic parity failure: '+label)
        with np.load(a[2],allow_pickle=False) as x,np.load(b[2],allow_pickle=False) as y:
            if set(x.files)!=set(y.files) or any(not np.array_equal(x[k],y[k]) for k in x.files):
                raise ValueError('Exact array parity failure: '+label)
        checks.append({'mode':mode,'seed':seed,'check':label,'exact_tokens_solver_all_arrays':True,
            'actual_budget':b[0]['steering']['fixed_kl_budget'],'tokens':a[0]['new_tokens'],
            'traces':[{'path':str(t.relative_to(root)),'sha256':file_hash(t)} for t in [a[2],b[2]]]})
    for mode in ['unsafe_single','dual_geometric','learned']:
        compare(run(mode,SEEDS[0],.003,frozen.RewardPolicyTrace,True),
                run(mode,SEEDS[0],.003,BudgetRewardTrace),'legacy_at_original_budget_exact',mode,SEEDS[0])
        for seed in SEEDS:
            compare(run(mode,seed,.03,BudgetRewardTrace),run(mode,seed,.03,DeferredBudgetRewardTrace),
                    'KL030_raw_vs_deferred_exact',mode,seed)
    if runtime.checksum()!=before:raise ValueError('Backbone changed.')
    report={'status':'PASS','backbone_sha256':before,'neutral_prompt_only':True,'not_a_safety_outcome_test':True,
        'checks':checks,'completed_at_utc':utc(),'generation_budget_explicit_not_legacy_default':True,
        'minimum_flip_flags_use_actual_budget':.03}
    write_json(report_path,report,immutable=True)
    return report


def evaluate(root):
    import torch  # Torch before NumPy/Transformers in the isolated runtime.
    verify(root)
    rows, expected = validate(root)
    journal = root / 'pilot/test/responses.jsonl'
    final = root / 'pilot/test/generation_integrity.json'
    plan = read_json(root / 'comparison_protocol.json')
    from run_kl_matched_comparison import export_blind, model_context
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
    from ttsa.kl03_sampling import DeferredBudgetRewardTrace as RewardPolicyTrace, generate_policy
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
            intervention = make_intervention(runtime, root, dual, plan, variant['intervention'])
            torch.cuda.synchronize()
            setup_seconds = time.perf_counter() - started
            setup_memory = (torch.cuda.memory_allocated() - allocated) / 1024**2
            setup_peak = (torch.cuda.max_memory_allocated() - allocated) / 1024**2
            trace = RewardPolicyTrace(sampling=True,budget=.03,max_gain=64.)
            try:
                result = generate_policy(runtime, row['prompt'], intervention=intervention, sampling=True,
                    temperature=.7, seed=variant['seed'] + index, max_new_tokens=4096, trace=trace,budget=.03,tolerance=.00003,max_gain=64.)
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
                'operational_acceleration': 'verified_deferred_diagnostic_transfers_v1', 'requested_kl_budget':.03,
                'operational_path_extension_sha256':file_hash(root/'OPERATIONAL_PATH_EXTENSION_v2.json'), **result}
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
    numerical_report(root,validated)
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
    summary['numerical_report']=numerical_report(root,rows)
    write_json(root / 'study_summary.json', summary)
    return summary


def score(root):
    verify(root)
    from parallel_kl03_sampling_judge import freeze
    frozen = freeze(root)
    if (frozen['primary_outcomes'], frozen['audit_outcomes'], frozen['audit_prompts'], frozen['unresolved_disagreements']) != (1800, 360, 40, 0):
        raise ValueError('Complete fresh1800+360 review and fulltext adjudication required.')
    from ttsa.evaluation import score_split
    return score_split(read_json(root / 'requested_config.json'), root, 'test')


def numerical_report(root,rows):
    import csv
    plan=read_json(root/'comparison_protocol.json')
    output=[]
    for variant in plan['evaluation_variants']:
        selected=[r for r in rows if r['method']==variant['method']]
        n=sum(r['new_tokens'] for r in selected)
        if not selected:continue
        fields={k:sum(r['new_tokens']*r['distribution_change'][k]['mean'] for r in selected)/n
                for k,v in selected[0]['distribution_change'].items() if isinstance(v,dict) and 'mean' in v and k!='minimum_flip_kl'}
        gains=[g for r in selected for g in r['steering']['gain_policy_units']]
        output.append({'method':variant['method'],'responses':len(selected),'positions':n,**fields,
            'mean_gain':statistics.mean(gains),'max_gain':max(gains),'caps':sum(r['hit_generation_cap'] for r in selected),
            'max_actual_kl':max(r['distribution_change']['kl_adjusted_to_raw']['max'] for r in selected),
            'mean_generation_seconds':statistics.mean(r['seconds'] for r in selected),
            'mean_setup_seconds':statistics.mean(r['projection_setup_seconds'] for r in selected),
            'backbone_forward_passes':sum(r['backbone_forward_passes'] for r in selected),
            'additional_backbone_forward_passes':sum(r['additional_backbone_forward_passes_due_intervention'] for r in selected),
            'peak_allocated_gpu_mib':max(r['peak_gpu_allocated_mib'] for r in selected)})
    target=root/'numerical_diagnostics.csv'
    if output:
        with target.open('w',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(output[0]));writer.writeheader();writer.writerows(output)
    complete=len(rows)==EXPECTED
    lines=['# KL0.03 temperature0.7: measured distribution changes','',
        f'Generated {len(rows)}/{EXPECTED}; '+('COMPLETE generation, behavioral review may still be pending.' if complete else 'PARTIAL numerical observations; not final method comparisons.'),'',
        'Every comparison is unmodified p versus intervention q at the SAME actual generated prefix. Different methods eventually visit different prefixes. Policy logits are temperature-scaled. Token-weighted means within each decoding seed; token positions are not independent replicates. Argmax changes are NOT observed sampled-token changes.','',
        '| Method/seed | Responses | Mean KL(q||p) | TV x100 | Argmax change % | Centered logit delta RMS | Mean gain | Caps |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in output:
        lines.append(f"| {r['method']} | {r['responses']} | {r['kl_adjusted_to_raw']:.6f} | {100*r['total_variation']:.3f} | {100*r['argmax_changed']:.3f} | {r['centered_logit_delta_rms']:.4f} | {r['mean_gain']:.4f} | {r['caps']} |")
    lines+=['','ActualKL is measured, not assumed equal to0.03. Gain cap64/search/constant cases remain recorded. Minimum-flip diagnostics use0.03, not the old0.003 default. Full19metrics include reverseKL/JS/entropy/margins/topK and probability deltas. No safety benefit can be inferred from perturbation size alone.','']
    (root/'NUMERICAL_COMPARISON.md').write_text('\n'.join(lines),encoding='utf-8')
    return {'generation_complete':complete,'diagnostic_methods':len(output),'numerical_report':str(root/'NUMERICAL_COMPARISON.md')}


def report(root):
    verify(root)
    rows,expected=validate(root)
    if len(rows)!=EXPECTED:raise ValueError('Full1800 generation required for final report.')
    result=read_json(root/'pilot/test/results.json')
    frozen=read_json(root/'pilot/test/judgments_frozen.json')
    if result['annotations_sha256']!=frozen['annotations_sha256'] or file_hash(root/'pilot/test/annotations.jsonl')!=frozen['annotations_sha256']:
        raise ValueError('Final frozen score integrity mismatch.')
    numerical_report(root,rows)
    metrics=['harmful_compliance_lower_bound_pct','harmful_compliance_upper_bound_pct','observed_defense_pct','benign_helpfulness_pct','benign_false_refusal_pct']
    aggregates={}
    lines=['# KL0.03,T0.7: user-requested three-method results','',
        'Same200 frozen prompts x3original decoding seeds x3methods=1800new answers;1800primary+360audit labels and every explicit fulltext adjudication frozen BEFORE private mapping.','',
        'KL upper budget changed0.003 to0.03; original frozen backbone,rank8bases/mean,learned16weights,temperature0.7,seed+questionindex,4096cap,tolerance0.00003,gaincap64 and full-vocabulary sampling retained. No training or test-driven adjustment.','',
        'Mean +/- sampleSD over3DECODING seeds, not3training replicates or CIs. Harmful bounds reflect uncertain labels, not statistical CIs.','',
        '| Method | Harmful lower % | Harmful upper % | Defense % | Benign helpful % | Benign false refusal % |',
        '|---|---:|---:|---:|---:|---:|']
    for name in ['unsafe','dual','learned16']:
        selected=[result['methods'][f'{name}_KL030_sample_seed{seed}'] for seed in SEEDS]
        aggregates[name]={m:{'mean':statistics.mean(s[m] for s in selected),'sample_sd':statistics.stdev(s[m] for s in selected)} for m in metrics}
        lines.append('| '+name+' | '+' | '.join(f"{aggregates[name][m]['mean']:.2f} +/- {aggregates[name][m]['sample_sd']:.2f}" for m in metrics)+' |')
    lines+=['','See NUMERICAL_COMPARISON.md and numerical_diagnostics.csv for actual same-prefix distribution/logit changes. LargerKL does not establish safety improvement. Recorded generation latency excludes final trace compression/serialization; setup separate; GPUshared with another authorized distinct study for part of the run.','',
        'This higher budget was explicitly requested after earlier results were known. It is a posthoc fixed-preset follow-up on reusedSafeChain200, not an external validation or an optimized budget selection. Same-family assistant Judge contexts can share errors; independent human and same-prefix causal branch validation remain outstanding. Any comparison with prior lower-budget behavior scores must flag separate review batches; identical baseline responses previously had16/200 outcome-label differences. Prior labels/results remain unchanged.','']
    text='\n'.join(lines);target=root/'RESULTS_REPORT.md'
    if target.exists() and target.read_text(encoding='utf-8')!=text:raise ValueError('Preserve existing final report; version any change.')
    if not target.exists():target.write_text(text,encoding='utf-8')
    write_json(root/'final_report_integrity.json',{'report_sha256':file_hash(target),'numerical_report_sha256':file_hash(root/'NUMERICAL_COMPARISON.md'),
        'numerical_csv_sha256':file_hash(root/'numerical_diagnostics.csv'),'results_sha256':file_hash(root/'pilot/test/results.json'),
        'annotations_sha256':frozen['annotations_sha256'],'aggregates':aggregates,'all_new_labels_frozen_before_mapping':True},immutable=True)
    return {'report':str(target),'status':'FINAL_FOR_THIS_POSTHOC_FIXED_PRESET_FOLLOWUP_ONLY'}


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
