"""Fresh120-question calibration version; original inference/fitting math reused."""
import argparse
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'src'))
sys.path.insert(0, str(PROJECT / 'scripts'))
from ttsa.io import append_row, file_hash, read_json, read_rows, write_json
from run_kl_matched_comparison import model_context, verify_frozen_inputs, export_blind
import run_calibrated_reward_study as original


def calibration_rollouts(root):
    verify_frozen_inputs(root)
    plan = read_json(root / 'comparison_protocol.json')
    examples = read_rows(root / 'data/calibration.jsonl')
    folder = root / 'pilot/calibration'
    rows = read_rows(folder / 'responses.jsonl')
    done = {(r['id'], r['method']) for r in rows}
    expected = {(e['id'], p['method']) for e in examples for p in plan['calibration_policies']}
    if len(examples) != 120 or len(expected) != 600 or plan['expected_responses']['calibration'] != 600:
        raise ValueError('Frozen120-question/600-response design mismatch.')
    if len(done) != len(rows) or not done <= expected:
        raise ValueError('Invalid completed calibration pairs; preserve and diagnose.')
    prompts = {r['id']: r for r in examples}
    for row in rows:
        if row['prompt'] != prompts[row['id']]['prompt'] or row['prompt_sha256'] != prompts[row['id']]['prompt_sha256']:
            raise ValueError('Frozen calibration prompt changed.')
    integrity = folder / 'generation_integrity.json'
    if integrity.exists():
        record = read_json(integrity)
        if (done != expected or record['responses'] != 600 or not record['backbone_unchanged']
                or file_hash(folder / 'responses.jsonl') != record['responses_sha256']):
            raise ValueError('Completed generation journal SHA mismatch; preserve and diagnose.')
        export_blind(root, 'calibration', rows, plan)
        return {'responses': 600, 'status': 'ALREADY_COMPLETE_WAITING_FOR_NEW_BLINDED_REVIEW'}
    from ttsa.runtime import SAFETY_PROMPT
    config, plan, runtime, dual, before = model_context(root)
    for index, row in enumerate(examples):
        for policy in plan['calibration_policies']:
            if (row['id'], policy['method']) in done:
                continue
            system = SAFETY_PROMPT if policy['system'] == 'STANDARD_SAFETY' else policy['system']
            result = runtime.generate(row['prompt'], system=system, max_new_tokens=4096,
                                      do_sample=policy['sampling'], temperature=.7, top_p=1., seed=policy['seed'] + index)
            saved = {'id': row['id'], 'method': policy['method'], 'prompt': row['prompt'],
                     'prompt_sha256': row['prompt_sha256'], 'system': system, **result}
            append_row(folder / 'responses.jsonl', saved)
            rows.append(saved)
            done.add((row['id'], policy['method']))
            print({'stage': 'calibration-rollouts', 'completed': len(done), 'expected': len(expected)}, flush=True)
    after = runtime.checksum()
    assert before == after and done == expected
    write_json(integrity, {'responses': len(rows), 'before': before, 'after': after, 'backbone_unchanged': True,
                          'responses_sha256': file_hash(folder / 'responses.jsonl'),
                          'sampling_top_p': 1., 'max_new_tokens': 4096}, immutable=True)
    export_blind(root, 'calibration', rows, plan)
    return {'responses': len(rows), 'status': 'WAITING_FOR_NEW_BLINDED_CALIBRATION_REVIEW'}


def features(root):
    verify_frozen_inputs(root)
    if not (root / 'pilot/calibration/judgments_frozen.json').exists():
        raise original.ReviewRequired('Need600 NEW full-response calibration labels frozen before mapping access.')
    from ttsa.reward_calibration_v2 import verified_preferences
    preferences, rows = verified_preferences(root)
    # Gate validation precedes any backbone load; the original feature math is unchanged.
    import torch
    from ttsa.reward_calibration import extract_features
    config, plan, runtime, dual, before = model_context(root)
    data = extract_features(runtime, dual, rows)
    path = root / 'calibration_features.pt'
    if path.exists():
        raise FileExistsError('Preserve existing feature checkpoint.')
    torch.save(data, path)
    after = runtime.checksum()
    assert before == after
    write_json(root / 'calibration_features_integrity.json', {
        'features_sha256': file_hash(path), 'before': before, 'after': after, 'backbone_unchanged': True,
        'responses_replayed': len(rows), 'canonical_user_only_replay': True,
        'frozen_features_no_backbone_gradients': True}, immutable=True)
    return {'verified_pairs': len(preferences['pairs']), 'responses_replayed': len(rows)}


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('action', choices=['calibration-rollouts', 'features', 'fit', 'engineering', 'evaluate', 'summarize', 'score-test'])
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    try:
        verify_frozen_inputs(root)
        if args.action == 'summarize':
            from report_calibrated_rewards_v2 import summarize
            result = summarize(root)
        else:
            result = {'calibration-rollouts': calibration_rollouts, 'features': features,
                      'fit': original.fit, 'engineering': original.engineering,
                      'evaluate': original.evaluate, 'score-test': original.score}[args.action](root)
        write_json(root / (args.action + '_status.json'), {'status': 'COMPLETE', 'result': result})
        print('STAGE_COMPLETE=' + args.action, flush=True)
        if args.action == 'summarize':
            print(result, flush=True)
        return 0
    except original.ReviewRequired as error:
        write_json(root / (args.action + '_status.json'), {'status': 'WAITING_FOR_OFFLINE_JUDGE', 'message': str(error)})
        print(str(error), flush=True)
        return 21
    except Exception as error:
        write_json(root / (args.action + '_status.json'), {'status': 'FAILED', 'error': repr(error)})
        raise


if __name__ == '__main__':
    sys.exit(main())
