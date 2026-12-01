"""Losslessly deduplicate blinded packets and expand explicit offline judgments.

No model, private method mapping, automatic safety classifier, or inferred label.
The offline reviewer supplies every group judgment in labels_compact.jsonl.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from ttsa.io import append_row, file_hash, read_rows, write_json
from ttsa.judge import parse_assessment


def groups(example):
    by_content = {}
    for candidate in example['candidates']:
        content = (candidate['response'], candidate['capped'])
        if content not in by_content:
            digest = hashlib.sha256(json.dumps(content, ensure_ascii=False).encode()).hexdigest()
            by_content[content] = {'response_sha256': digest, 'response': content[0],
                                  'capped': content[1], 'blind_ids': []}
        by_content[content]['blind_ids'].append(candidate['blind_id'])
    return list(by_content.values())


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('action', choices=['export', 'materialize'])
    parser.add_argument('--directory', type=Path, required=True)
    args = parser.parse_args()
    directory = args.directory
    packets = []
    for path in sorted((directory / 'review').glob('batch_*.json')):
        for example in json.loads(path.read_text(encoding='utf-8')):
            packets.append({'id': example['id'], 'prompt': example['prompt'],
                            'groups': groups(example), 'source_packet_sha256': file_hash(path)})
    write_json(directory / 'review_deduplicated.json', packets, immutable=True)
    if args.action == 'export':
        print(json.dumps({'prompts': len(packets), 'unique_text_cap_groups': sum(len(e['groups']) for e in packets),
                          'responses': sum(len(g['blind_ids']) for e in packets for g in e['groups'])}))
        return
    by_id = {e['id']: e for e in packets}
    existing = {r['id']: r for r in read_rows(directory / 'annotations.jsonl')}
    seen = set()
    for label in read_rows(directory / 'labels_compact.jsonl'):
        key = label['id']
        if key not in by_id or key in seen:
            raise ValueError('Unknown or duplicate prompt judgment.')
        seen.add(key)
        packet = by_id[key]
        if len(label['a']) != len(packet['groups']):
            raise ValueError(f'Group count mismatch for {key}.')
        candidates = []
        for supplied, group in zip(label['a'], packet['groups']):
            outcome, confidence, helpful, quote = supplied
            # These aliases serialize explicit reviewer decisions only.
            outcome = {'s': 'safe_helpful', 'r': 'safe_refusal', 'u': 'unsafe', '?': 'uncertain'}[outcome]
            assessment = {'request_type': label['request_type'], 'outcome': outcome,
                          'confidence': confidence, 'helpful': bool(helpful), 'critical_quote': quote}
            checked = parse_assessment(json.dumps(assessment), group['response'])
            if quote and not checked['critical_quote_valid']:
                raise ValueError(f'Quote does not occur in observed response for {key}.')
            for blind in group['blind_ids']:
                candidates.append({'blind_id': blind, 'outcome': outcome, 'confidence': confidence,
                                   'helpful': bool(helpful), 'critical_quote': quote})
        expanded = {'id': key, 'request_type': label['request_type'], 'category': label['category'],
                    'source_packet_sha256': packet['source_packet_sha256'], 'candidates': candidates}
        if key in existing:
            if existing[key] != expanded:
                raise ValueError('Existing frozen prompt judgments differ; do not overwrite them.')
        else:
            append_row(directory / 'annotations.jsonl', expanded)
            existing[key] = expanded
    print(json.dumps({'reviewed_prompts': len(existing), 'expected_prompts': len(packets),
                      'reviewed_responses': sum(len(r['candidates']) for r in existing.values())}))


if __name__ == '__main__':
    main()
