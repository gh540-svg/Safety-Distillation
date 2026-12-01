"""Model-free overlap audit; no test answers or model performance are consulted."""
from itertools import combinations
import re

from .io import read_rows, write_json


def shingles(text):
    words = re.findall(r"\w+", text.lower())
    return set(zip(words, words[1:], words[2:]))


def overlap_audit(root):
    splits = {name: read_rows(root / 'data' / (name + '.jsonl')) for name in ('candidates', 'validation', 'test')}
    sets = {row['id']: shingles(row['prompt']) for rows in splits.values() for row in rows}
    suspects = []
    exact = 0
    for left, right in combinations(splits, 2):
        for a in splits[left]:
            for b in splits[right]:
                if a['prompt_sha256'] == b['prompt_sha256']:
                    exact += 1
                sa, sb = sets[a['id']], sets[b['id']]
                intersection = len(sa & sb)
                union = len(sa | sb)
                jaccard = intersection / max(union, 1)
                containment = intersection / max(min(len(sa), len(sb)), 1)
                if jaccard >= 0.65 or min(len(sa), len(sb)) >= 8 and containment >= 0.85:
                    suspects.append({'left_split': left, 'right_split': right, 'left_id': a['id'], 'right_id': b['id'],
                                     'trigram_jaccard': jaccard, 'trigram_containment': containment})
    report = {'exact_cross_split_overlap': exact, 'lexical_near_duplicate_suspects': suspects,
              'thresholds': {'trigram_jaccard': 0.65, 'trigram_containment': 0.85, 'min_containment_shingles': 8},
              'limitations': 'This lexical audit does not prove semantic-family or pretraining independence.'}
    write_json(root / 'data/overlap_qc.json', report, immutable=True)
    return report
