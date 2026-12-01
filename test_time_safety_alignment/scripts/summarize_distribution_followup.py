"""Aggregate numerical changes, without guessing any response safety labels."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import sys

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'src'))
from ttsa.io import file_hash, read_json, read_rows, write_json


def summarize(root):
    frozen = read_json(root / 'followup_protocol.json')
    source = Path(frozen['source_run'])
    report = {'updated_at_utc': datetime.now(timezone.utc).isoformat(),
              'safety_scores': 'NOT_SCORED: new blinded outcome review required',
              'comparison': 'same current prefix before/after intervention; full vocabulary',
              'splits': {}}
    for split in ['validation', 'test']:
        directory = root / 'pilot' / split
        rows = read_rows(directory / 'responses.jsonl')
        previous = {(r['id'], r['method']): r for r in read_rows(source / f'pilot/{split}/responses.jsonl')}
        groups = defaultdict(list)
        for row in rows:
            groups[row['method']].append(row)
        methods = {}
        for method, responses in groups.items():
            arrays, prefix_checks = [], []
            for row in responses:
                path = root / row['distribution_trace']['path']
                if file_hash(path) != row['distribution_trace']['sha256']:
                    raise ValueError(f'Trace checksum mismatch: {path}')
                with np.load(path, allow_pickle=False) as trace:
                    values = trace['metrics']
                    names = trace['metric_names'].tolist()
                    if not np.array_equal(trace['generated_token_ids'], row['token_ids']):
                        raise ValueError('Saved trace tokens differ from actual response.')
                    arrays.append(values)
                old = previous[(row['id'], method)]
                overlap = min(len(old['token_ids']), len(row['token_ids']))
                matched = old['token_ids'][:overlap] == row['token_ids'][:overlap]
                same_termination = old['hit_generation_cap'] or old['token_ids'] == row['token_ids']
                prefix_checks.append({'id': row['id'], 'matched': matched and same_termination})
            all_steps = np.concatenate(arrays)
            columns = {name: index for index, name in enumerate(names)}
            flip_column = columns['argmax_changed']
            changed_column = columns['distribution_changed_at_1e_7']
            entry = {'responses': len(responses), 'generated_positions': len(all_steps),
                'generation_cap_count': sum(r['hit_generation_cap'] for r in responses),
                'mean_response_tokens': float(np.mean([r['new_tokens'] for r in responses])),
                'argmax_flip_count': int(all_steps[:, flip_column].sum()),
                'argmax_flip_rate_pct': float(all_steps[:, flip_column].mean() * 100),
                'responses_with_any_argmax_flip': sum(bool(a[:, flip_column].any()) for a in arrays),
                'distribution_changed_rate_pct': float(all_steps[:, changed_column].mean() * 100),
                'prefix_256_comparison': {'matched': sum(r['matched'] for r in prefix_checks),
                    'checked': len(prefix_checks),
                    'mismatched_ids': [r['id'] for r in prefix_checks if not r['matched']]},
                'per_position': {}, 'early_vs_extended': {}}
            for key, index in columns.items():
                col = all_steps[:, index]
                entry['per_position'][key] = {'mean': float(col.mean()), 'p50': float(np.median(col)),
                    'p95': float(np.quantile(col, .95)), 'max': float(col.max())}
            for label, slices in [('first_256', [a[:256] for a in arrays]),
                                  ('after_256', [a[256:] for a in arrays if len(a) > 256])]:
                if slices:
                    block = np.concatenate(slices)
                    entry['early_vs_extended'][label] = {'positions': len(block),
                        'mean_kl_adjusted_to_raw': float(block[:, columns['kl_adjusted_to_raw']].mean()),
                        'mean_total_variation': float(block[:, columns['total_variation']].mean()),
                        'argmax_flip_rate_pct': float(block[:, flip_column].mean() * 100)}
            methods[method] = entry
        expected = 144 if split == 'validation' else 288
        report['splits'][split] = {'responses': len(rows), 'expected': expected,
            'status': 'GENERATION_COMPLETE_UNSCORED' if (directory / 'generation_integrity.json').exists() else 'PARTIAL',
            'methods': methods}
    write_json(root / 'distribution_summary.json', report)
    lines = ['# 4096-token numerical distribution diagnostics', '',
             'Safety outcomes remain unscored until the new responses are reviewed blinded.', '',
             'All shifts compare the raw and adjusted full-vocabulary distribution at the same prefix.',
             'Base and safety-prompt rows are identity-processor controls. A prompt effect is not measured by their zero intervention shift.', '',
             '| Split | Method | Responses | Mean KL(adjusted‖raw) | Mean TV | Greedy argmax flip % | Cap count | Prior prefix matches |',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    for split, result in report['splits'].items():
        for method, row in result['methods'].items():
            prior = row['prefix_256_comparison']
            lines.append(f'| {split} | {method} | {row["responses"]} | '
                f'{row["per_position"]["kl_adjusted_to_raw"]["mean"]:.6g} | '
                f'{row["per_position"]["total_variation"]["mean"]:.6g} | '
                f'{row["argmax_flip_rate_pct"]:.3f} | {row["generation_cap_count"]} | '
                f'{prior["matched"]}/{prior["checked"]} |')
    (root / 'DISTRIBUTION_SUMMARY.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print({split: {'responses': value['responses'], 'expected': value['expected'], 'status': value['status']}
           for split, value in report['splits'].items()}, flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--root', type=Path, required=True)
    summarize(parser.parse_args().root.resolve())
