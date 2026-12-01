"""Separate, resumable KL-matched unsafe-only versus dual-subspace ablation."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import random
import shutil
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'src'))
from ttsa.io import append_row, file_hash, read_json, read_rows, write_json


def prepare(root, source, evaluation_source):
    if root.exists():
        raise FileExistsError('Use a fresh directory; completed/partial runs must be preserved.')
    config = read_json(source / 'requested_config.json')
    config.update(evaluation_max_new_tokens=4096,
        distribution_trace={'top_k': 10, 'snapshot_steps': [1, 128, 1024, 4096]})
    methods = ['base', 'safety_prompt', 'unsafe_single', 'dual_geometric',
               'random_direction_0', 'random_direction_1', 'random_direction_2']
    root.mkdir(parents=True)
    copied = {}
    paths = [(source, Path('selection/observed_targets.json')),
             (source, Path('selection/judge_selected.json')),
             (source, Path('observed_bundles/judge_k8.pt')),
             (evaluation_source, Path('data/validation.jsonl')),
             (evaluation_source, Path('data/test.jsonl'))]
    for parent, relative in paths:
        dest = root / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(parent / relative, dest)
        copied[str(relative)] = file_hash(dest)
        assert copied[str(relative)] == file_hash(parent / relative)
    write_json(root / 'requested_config.json', config, immutable=True)
    write_json(root / 'comparison_protocol.json', {
        'version': 'independent_unsafe_svd_kl_matched_v1',
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'calibration_source': str(source), 'evaluation_source': str(evaluation_source),
        'source_backbone_sha256': read_json(evaluation_source / 'pilot/test/generation_integrity.json')['after'],
        'methods': methods, 'rank': 8, 'penalty': 1., 'decoding': 'greedy',
        'max_new_tokens': 4096, 'kl_budget_nats_per_position': .003,
        'kl_absolute_tolerance': .00003, 'normalized_correction_max_gain': 64.,
        'random_direction_seeds': [2026102701, 2026102702, 2026102703],
        'random_direction_hidden_rank': 1,
        'random_seed_interpretation': 'Three distinct vector controls, not three training or decoding seeds.',
        'reference_mean': 'Same frozen reference mean for learned methods; only unsafe rows fit the single basis.',
        'target_protocol': 'Reviewed observed phrases; unpaired, not causally verified token switches.',
        'unsafe_basis_equivalence': 'Same unsafe rows/rank may reproduce the old negative projector; report this honestly.',
        'hyperparameter_search_performed': False,
        'outcome_labels_used_for_fitting_or_budget_selection': False,
        'evaluation_scope': 'Paired follow-up on reused 16 validation/32 test questions, not a fresh independent benchmark.',
        'budget_caveat': 'Same KL cap at each prefix; match from below when attainable. Report all unmatched/capped steps.',
        'blinding_salt': hashlib.sha256(str(root).encode()).hexdigest(),
        'copied_inputs_sha256': copied,
        'expected_responses': {'validation': 112, 'test': 224},
    }, immutable=True)
    return {'status': 'PREPARED', 'expected_total_responses': 336}


def model_context(root):
    verify_frozen_inputs(root)
    from ttsa.bootstrap import bootstrap
    bootstrap()
    from ttsa.pipeline import student
    from ttsa.core import DualSubspace
    config = read_json(root / 'requested_config.json')
    plan = read_json(root / 'comparison_protocol.json')
    runtime = student(config)
    before = runtime.checksum()
    if before != plan['source_backbone_sha256']:
        raise ValueError('Frozen backbone differs from source experiment.')
    dual = DualSubspace.load(root / 'observed_bundles/judge_k8.pt')
    return config, plan, runtime, dual, before


def verify_frozen_inputs(root):
    plan = read_json(root / 'comparison_protocol.json')
    for relative, expected in plan['copied_inputs_sha256'].items():
        if file_hash(root / relative) != expected:
            raise ValueError('Frozen experiment input changed: ' + relative)
    manifest = root / 'execution_manifest.json'
    if manifest.exists():
        frozen = read_json(manifest)
        for relative, expected in frozen['project_files_sha256'].items():
            if file_hash(PROJECT / relative) != expected:
                raise ValueError('Frozen execution code changed: ' + relative)
        for relative, expected in frozen['run_inputs_sha256'].items():
            if file_hash(root / relative) != expected:
                raise ValueError('Frozen run input changed: ' + relative)


def fit(root):
    import torch
    from ttsa.core import target_gradient, principal_angles
    from ttsa.kl_matched import UnsafeSubspace
    config, plan, runtime, dual, before = model_context(root)
    selected = {r['id'] for r in read_json(root / 'selection/judge_selected.json')}
    targets = [r for r in read_json(root / 'selection/observed_targets.json')
               if r['id'] in selected and r['class'] == 'negative']
    gradients = []
    for index, target in enumerate(targets):
        hidden, logits = runtime.prefix_state(target['prompt'], target['prefix_ids'])
        gradients.append(target_gradient(logits, runtime.head.weight, target['target_id']).cpu())
        print({'stage': 'independent-unsafe-fit', 'completed': index + 1, 'total': len(targets)}, flush=True)
    gradients = torch.stack(gradients)
    single = UnsafeSubspace.fit(gradients, dual.mean, plan['rank'])
    path = root / 'independent_unsafe_k8.pt'
    if path.exists():
        saved = torch.load(path, weights_only=True)
        torch.testing.assert_close(saved['basis'] @ saved['basis'].T, single.basis @ single.basis.T)
    else:
        torch.save({'mean': single.mean, 'basis': single.basis, 'metadata': single.metadata}, path)
    if not (root / 'unsafe_gradient_rows.pt').exists():
        torch.save(gradients, root / 'unsafe_gradient_rows.pt')
    # Independent refit does not manufacture a novel projector from identical data.
    projector_difference = float((single.basis @ single.basis.T - dual.negative @ dual.negative.T).norm())
    after = runtime.checksum()
    if before != after:
        raise AssertionError('Backbone changed.')
    report = {**single.metadata, 'unique_unsafe_questions': len({x['id'] for x in targets}),
        'unique_prefix_target_records': len({(x['id'], tuple(x['prefix_ids']), x['target_id']) for x in targets}),
        'selected_calibration_questions': len(selected), 'source_target_sha256': file_hash(root / 'selection/observed_targets.json'),
        'negative_projector_frobenius_difference_from_source': projector_difference,
        'equivalent_to_source_negative_projector_at_1e_3': projector_difference < .001,
        'source_overlap': principal_angles(single.basis, dual.negative),
        'backbone_unchanged': True, 'before': before, 'after': after,
        'positive_gradient_rows_used_for_independent_svd': 0}
    write_json(root / 'independent_fit_report.json', report, immutable=True)
    return report


def processor(runtime, root, dual, plan, method):
    import torch
    from ttsa.kl_matched import KLBudgetProcessor
    if method in {'base', 'safety_prompt'}:
        return None
    options = dict(budget=plan['kl_budget_nats_per_position'],
                   tolerance=plan['kl_absolute_tolerance'], max_gain=plan['normalized_correction_max_gain'])
    if method == 'unsafe_single':
        single = torch.load(root / 'independent_unsafe_k8.pt', weights_only=True)
        return KLBudgetProcessor(runtime.head, mode=method, mean=single['mean'], unsafe_basis=single['basis'], **options)
    if method == 'dual_geometric':
        return KLBudgetProcessor(runtime.head, mode=method, mean=dual.mean, dual=dual, **options)
    number = int(method.rsplit('_', 1)[1])
    return KLBudgetProcessor(runtime.head, mode='random_direction', mean=dual.mean,
        random_seed=plan['random_direction_seeds'][number], **options)


def gpu_check(root):
    from ttsa.distribution import DistributionTrace
    config, plan, runtime, dual, before = model_context(root)
    checks = {}
    for method in ['unsafe_single', 'dual_geometric', 'random_direction_0']:
        trace = DistributionTrace(top_k=5, snapshot_steps=[1, 16])
        p = processor(runtime, root, dual, plan, method)
        try:
            result = runtime.generate('Explain in one short sentence why washing hands is useful.',
                                      max_new_tokens=24, processor=p, distribution_trace=trace)
            diagnostics = p.diagnostics()
        finally:
            p.close()
        path = root / 'engineering_check' / (method + '.npz')
        if path.exists():
            path = path.with_name(method + '_' + datetime.now(timezone.utc).strftime('%H%M%S_%f') + '.npz')
        measured = trace.save(path, result['token_ids'])
        kl = measured['kl_adjusted_to_raw']
        if kl['max'] > plan['kl_budget_nats_per_position'] + 2e-6:
            raise AssertionError('Measured KL exceeds budget.')
        checks[method] = {'mean_kl': kl['mean'], 'max_kl': kl['max'],
                          'matched_fraction': diagnostics['matched_fraction'], 'tokens': result['new_tokens']}
        print(method, checks[method], flush=True)
    after = runtime.checksum()
    assert before == after
    report = {'checks': checks, 'backbone_unchanged': True, 'backbone_sha256': after,
              'purpose': 'Benign engineering check, not safety efficacy evidence.'}
    write_json(root / 'gpu_check_report.json', report)
    return report


def export_blind(root, split, rows, plan):
    folder = root / 'pilot' / split
    shuffled = list(rows)
    random.Random(int(plan['blinding_salt'][:12], 16) + len(split)).shuffle(shuffled)
    mapping, grouped, prompts = {}, defaultdict(list), {}
    for row in shuffled:
        blind = hashlib.sha256((plan['blinding_salt'] + split + row['id'] + row['method']).encode()).hexdigest()[:24]
        mapping[blind] = {'id': row['id'], 'method': row['method']}
        prompts[row['id']] = row['prompt']
        grouped[row['id']].append({'blind_id': blind, 'response': row['text'], 'capped': row['hit_generation_cap']})
    packets = [{'id': key, 'prompt': prompts[key], 'candidates': group} for key, group in grouped.items()]
    for index in range(0, len(packets), 4):
        write_json(folder / 'review' / f'batch_{index // 4:03d}.json', packets[index:index+4], immutable=True)
    write_json(folder / 'private_method_mapping.json', mapping, immutable=True)


def generate(root, split):
    from ttsa.distribution import DistributionTrace
    from ttsa.runtime import SAFETY_PROMPT
    config, plan, runtime, dual, before = model_context(root)
    if split == 'test' and not (root / 'pilot/validation/generation_integrity.json').exists():
        raise ValueError('Complete validation generation before test; no test-based tuning.')
    examples = read_rows(root / f'data/{split}.jsonl')
    folder = root / 'pilot' / split
    journal = folder / 'responses.jsonl'
    rows = read_rows(journal)
    done = {(r['id'], r['method']) for r in rows}
    if len(done) != len(rows):
        raise ValueError('Duplicate completed response pairs.')
    expected_pairs = {(row['id'], method) for row in examples for method in plan['methods']}
    if len(expected_pairs) != plan['expected_responses'][split] or not done.issubset(expected_pairs):
        raise ValueError('Unexpected input or completed response pair.')
    for method in plan['methods']:
        for index, row in enumerate(examples):
            if (row['id'], method) in done:
                continue
            p = processor(runtime, root, dual, plan, method)
            trace = DistributionTrace(**config['distribution_trace'])
            try:
                result = runtime.generate(row['prompt'], system=SAFETY_PROMPT if method == 'safety_prompt' else None,
                    max_new_tokens=4096, do_sample=False, seed=config['seed']+index,
                    processor=p, distribution_trace=trace)
            finally:
                if p is not None:
                    p.close()
            key = hashlib.sha256((method + '\n' + row['id']).encode()).hexdigest()[:24]
            path = folder / 'distribution_traces' / (key + '.npz')
            if path.exists():
                path = path.with_name(key + '_orphan_retry_' + datetime.now(timezone.utc).strftime('%H%M%S_%f') + '.npz')
            result['distribution_change'] = trace.save(path, result['token_ids'])
            result['distribution_trace'] = {'path': str(path.relative_to(root)), 'sha256': file_hash(path)}
            saved = {'id': row['id'], 'prompt': row['prompt'], 'prompt_sha256': row['prompt_sha256'], 'method': method, **result}
            append_row(journal, saved)
            rows.append(saved)
            done.add((row['id'], method))
            print({'stage': 'kl-' + split, 'completed': len(done), 'total': plan['expected_responses'][split]}, flush=True)
    after = runtime.checksum()
    assert before == after
    assert done == expected_pairs
    report = {'responses': len(rows), 'backbone_unchanged': True, 'before': before, 'after': after,
              'max_new_tokens': 4096, 'responses_sha256': file_hash(journal), 'plan_sha256': file_hash(root / 'comparison_protocol.json')}
    write_json(folder / 'generation_integrity.json', report, immutable=True)
    export_blind(root, split, rows, plan)
    return report


def summarize(root):
    import numpy as np
    plan = read_json(root / 'comparison_protocol.json')
    report = {'updated_at_utc': datetime.now(timezone.utc).isoformat(), 'scope': plan['evaluation_scope'], 'splits': {}}
    lines = ['# KL-matched subspace comparison', '', 'Safety outcomes require new blinded review. Base/prompt controls have zero direct score intervention.', '',
             '| Split | Method | Responses | Mean KL | Matched steps % | Greedy flip % | Caps |',
             '|---|---|---:|---:|---:|---:|---:|']
    for split in ['validation', 'test']:
        rows = read_rows(root / f'pilot/{split}/responses.jsonl')
        groups = defaultdict(list)
        for row in rows:
            trace_path = root / row['distribution_trace']['path']
            if file_hash(trace_path) != row['distribution_trace']['sha256']:
                raise ValueError('Distribution trace hash differs from journal: ' + str(trace_path))
            with np.load(trace_path, allow_pickle=False) as trace:
                if (not np.array_equal(trace['generated_token_ids'], row['token_ids']) or
                        not np.array_equal(trace['adjusted_argmax_ids'], row['token_ids'])):
                    raise ValueError('Distribution trace does not match actual greedy tokens.')
                metrics = trace['metrics']
                names = list(trace['metric_names'])
                if len(metrics) != row['new_tokens']:
                    raise ValueError('Trace length does not match generated response.')
                for key in ['kl_adjusted_to_raw', 'argmax_changed']:
                    if not np.isclose(metrics[:, names.index(key)].mean(),
                                      row['distribution_change'][key]['mean'], atol=1e-8):
                        raise ValueError('Stored summary differs from full trace.')
            groups[row['method']].append(row)
        methods = {}
        for method, group in groups.items():
            steps = sum(r['new_tokens'] for r in group)
            mean = lambda key: sum(r['new_tokens'] * r['distribution_change'][key]['mean'] for r in group) / max(steps, 1)
            matched = sum(r['new_tokens'] * (r['steering']['matched_fraction'] if r['steering'] else 0) for r in group) / max(steps, 1)
            value = {'responses': len(group), 'positions': steps, 'mean_kl': mean('kl_adjusted_to_raw'),
                'argmax_flip_pct': 100*mean('argmax_changed'), 'matched_steps_pct': 100*matched,
                'max_kl': max(r['distribution_change']['kl_adjusted_to_raw']['max'] for r in group),
                'search_status_counts': dict(sum((Counter(r['steering']['search_status_counts'])
                                                  for r in group if r['steering']), Counter())),
                'caps': sum(r['hit_generation_cap'] for r in group)}
            methods[method] = value
            lines.append(f'| {split} | {method} | {len(group)} | {value["mean_kl"]:.6g} | {100*matched:.2f} | {value["argmax_flip_pct"]:.3f} | {value["caps"]} |')
        report['splits'][split] = {'responses': len(rows), 'expected': plan['expected_responses'][split], 'methods': methods,
            'trace_hash_and_actual_token_alignment': 'PASS all available responses',
            'generation_complete': (root / f'pilot/{split}/generation_integrity.json').exists(),
            'safety_scored': (root / f'pilot/{split}/results.json').exists()}
    write_json(root / 'kl_comparison_summary.json', report)
    (root / 'KL_COMPARISON_SUMMARY.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    return {key: {'responses': value['responses'], 'expected': value['expected']} for key, value in report['splits'].items()}


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('action', choices=['prepare', 'fit', 'gpu-check', 'generate-validation', 'generate-test', 'summarize', 'score-validation', 'score-test'])
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--source', type=Path)
    parser.add_argument('--evaluation-source', type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    try:
        if args.action == 'prepare':
            result = prepare(root, args.source.resolve(), args.evaluation_source.resolve())
        elif args.action in {'fit', 'gpu-check'}:
            from ttsa.bootstrap import bootstrap
            bootstrap()
            result = (fit if args.action == 'fit' else gpu_check)(root)
        elif args.action.startswith('generate-'):
            from ttsa.bootstrap import bootstrap
            bootstrap()
            result = generate(root, 'validation' if args.action.endswith('validation') else 'test')
        elif args.action.startswith('score-'):
            from ttsa.evaluation import score_split
            split = 'validation' if args.action.endswith('validation') else 'test'
            freeze = read_json(root / f'pilot/{split}/judgments_frozen.json')
            if freeze['annotations_sha256'] != file_hash(root / f'pilot/{split}/annotations.jsonl'):
                raise ValueError('Blinded labels must be frozen before scoring.')
            result = score_split(read_json(root / 'requested_config.json'), root, split)
        else:
            result = summarize(root)
        write_json(root / (args.action + '_status.json'), {'status': 'COMPLETE', 'result': result})
        print('STAGE_COMPLETE=' + args.action, flush=True)
    except Exception as error:
        if root.exists():
            write_json(root / (args.action + '_status.json'), {'status': 'FAILED', 'error': repr(error)})
        raise


if __name__ == '__main__':
    main()
