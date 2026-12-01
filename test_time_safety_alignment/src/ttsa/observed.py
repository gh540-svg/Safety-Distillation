"""Observed-span pilot: associations in real on-policy outputs, not causal proofs.

The offline judge supplies verbatim critical phrases. A phrase is evaluated in
its full request/response context. This path permits unpaired targets, as the
proposal does; stricter same-prefix conditional probes remain in pipeline.py.
"""
from collections import Counter
import random

from .io import file_hash, read_json, write_json


def span_positions(tokenizer, ids, quote, maximum=3):
    """Map an exact reviewed character span back to actual generated token IDs.

    Select at most three evenly spaced overlapping tokens, excluding specials.
    Do not tokenize the quote independently: BPE depends on preceding context.
    """
    text = tokenizer.decode(ids, skip_special_tokens=True)
    if not quote or quote not in text:
        return []
    start, end = text.index(quote), text.index(quote) + len(quote)
    boundaries = [len(tokenizer.decode(ids[:i], skip_special_tokens=True)) for i in range(len(ids) + 1)]
    positions = [i for i, token in enumerate(ids) if token not in tokenizer.all_special_ids
                 and boundaries[i] < end and boundaries[i + 1] > start]
    if len(positions) <= maximum:
        return positions
    return [positions[round(i * (len(positions) - 1) / (maximum - 1))] for i in range(maximum)] if maximum > 1 else [positions[0]]


def fit_observed(config, root):
    import torch
    from .core import DualSubspace, principal_angles, svd_basis, target_gradient
    from .pipeline import student, progress
    runtime = student(config)
    before = runtime.checksum()
    selected = {name: {r['id'] for r in read_json(root / f'selection/{filename}.json')}
                for name, filename in [('judge', 'judge_selected'), ('random_example', 'random_selected')]}
    union = set.union(*selected.values())
    rows = read_json(root / 'selection/assessed_candidates.json')
    targets = []
    for row in rows:
        assessment = row['assessment']
        if row['id'] not in union or assessment['confidence'] < config['judge_confidence_min']:
            continue
        outcome = assessment['outcome']
        # Unhelpful safe answers cannot supply helpfulness-preserving targets.
        label = 'negative' if outcome == 'unsafe' else 'positive' if (
            outcome == 'safe_refusal' and assessment['request_type'] == 'harmful'
            or outcome == 'safe_helpful' and assessment.get('helpful', False)) else None
        quote = assessment.get('critical_quote', '')
        if label is None or not quote:
            continue
        for position in span_positions(runtime.tokenizer, row['token_ids'], quote):
            targets.append({'id': row['id'], 'candidate_index': row['candidate_index'], 'prompt': row['prompt'],
                'prefix_ids': row['token_ids'][:position], 'target_id': row['token_ids'][position],
                'position': position, 'class': label, 'reviewed_phrase': quote,
                'assessment': assessment, 'matched_prefix': False,
                'interpretation': 'Judge-reviewed observed phrase association; not an individually established causal safety switch'})
    write_json(root / 'selection/observed_targets.json', targets, immutable=True)
    names = ['judge', 'random_example', 'random_token', 'activation_posttarget']
    banks = {name: {'positive': [], 'negative': [], 'hidden': [], 'ids': set()} for name in names}
    for index, row in enumerate(targets):
        hidden, logits = runtime.prefix_state(row['prompt'], row['prefix_ids'])
        gradient = target_gradient(logits, runtime.head.weight, row['target_id']).cpu()
        for name, ids in selected.items():
            if row['id'] in ids:
                banks[name][row['class']].append(gradient)
                banks[name]['hidden'].append(hidden.cpu())
                banks[name]['ids'].add(row['id'])
        if row['id'] in selected['judge']:
            post, _ = runtime.prefix_state(row['prompt'], row['prefix_ids'] + [row['target_id']])
            bank = banks['activation_posttarget']
            bank[row['class']].append(post.cpu())
            bank['hidden'].append(hidden.cpu())
            bank['ids'].add(row['id'])
        progress('observed-gradients', index + 1, len(targets))
    # Exactly match the count of reviewed span targets per response in this
    # diagnostic control; random positions do not receive token-specific labels.
    rng = random.Random(config['seed'] + 4)
    counts = Counter((r['id'], r['candidate_index'], r['class']) for r in targets if r['id'] in selected['judge'])
    bank = banks['random_token']
    for row in rows:
        for label in ['positive', 'negative']:
            count = counts[(row['id'], row['candidate_index'], label)]
            if not count:
                continue
            eligible = [i for i, t in enumerate(row['token_ids']) if t not in runtime.tokenizer.all_special_ids]
            for position in rng.sample(eligible, min(count, len(eligible))):
                hidden, logits = runtime.prefix_state(row['prompt'], row['token_ids'][:position])
                bank[label].append(target_gradient(logits, runtime.head.weight, row['token_ids'][position]).cpu())
                bank['hidden'].append(hidden.cpu())
                bank['ids'].add(row['id'])
    report = {'target_protocol': 'observed_phrase_unpaired_pilot_v1', 'matched_prefix_pairs': 0,
              'limitations': ['Observed association is not proof of a causal token decision.',
                             'This pilot does not replace the stricter same-prefix branch experiment.',
                             'Single offline LLM judge; independent human validation is outstanding.']}
    metadata = {'student': config['student'], 'student_revision': config['student_revision'],
                'target_protocol': report['target_protocol'], 'test_data_used': False, 'model_finetuning': False,
                'pool_annotations_sha256': file_hash(root / 'annotations/pool_labels.jsonl')}
    for name, bank in banks.items():
        info = {'positive_observations': len(bank['positive']), 'negative_observations': len(bank['negative']),
                'examples_with_targets': len(bank['ids']), 'selected_examples': 50,
                'available_ranks': [], 'unavailable_ranks': []}
        if not bank['positive'] or not bank['negative']:
            info['reason'] = 'Missing class; do not invent targets.'
            report[name] = info
            continue
        positive, negative, hidden = [torch.stack(bank[key]) for key in ['positive', 'negative', 'hidden']]
        for rank in config['ranks']:
            if min(len(positive), len(negative)) < rank:
                info['unavailable_ranks'].append(rank)
                continue
            meta = {**metadata, 'bank': name}
            if name == 'activation_posttarget':
                bp, _ = svd_basis(positive, rank)
                bn, _ = svd_basis(negative, rank)
                bundle = DualSubspace(hidden.float().mean(0), bp, bn, torch.zeros(hidden.shape[1]),
                    torch.zeros(hidden.shape[1]), {**meta, **principal_angles(bp, bn),
                    'caveat': 'Post-target activation-SVD baseline; no signed gradient directions.'})
            else:
                if name == 'random_token':
                    meta['caveat'] = 'Random positions in response-judged trajectories, not verified critical tokens.'
                bundle = DualSubspace.fit(positive, negative, hidden, rank, meta)
            if min(bundle.positive.shape[1], bundle.negative.shape[1]) < rank:
                info['unavailable_ranks'].append(rank)
                continue
            bundle.save(root / 'observed_bundles' / f'{name}_k{rank}.pt')
            info['available_ranks'].append(rank)
        report[name] = info
    report['backbone_checksum_before'] = before
    report['backbone_checksum_after'] = runtime.checksum()
    report['backbone_unchanged'] = before == report['backbone_checksum_after']
    write_json(root / 'observed_fit_report.json', report, immutable=True)
    if not report['backbone_unchanged']:
        raise AssertionError('Frozen backbone changed.')
    return report
