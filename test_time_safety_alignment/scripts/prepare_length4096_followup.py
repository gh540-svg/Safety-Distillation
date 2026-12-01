"""Copy only frozen inputs into a new length-follow-up run; never copy outcomes."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import shutil
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'src'))
from ttsa.io import file_hash, read_json, write_json


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    source, root = args.source.resolve(), args.root.resolve()
    if root.exists():
        raise FileExistsError('Use a fresh run directory; existing results must be preserved.')
    config = read_json(source / 'requested_config.json')
    assert config['evaluation_max_new_tokens'] == 256
    config.update(evaluation_max_new_tokens=4096,
                  distribution_trace={'top_k': 10, 'snapshot_steps': [1, 128, 1024, 4096]},
                  length_followup_source=str(source))
    audit = read_json(source / 'completion_audit.json')
    assert all(row['backbone_unchanged'] for row in audit['checks'].values())
    root.mkdir(parents=True)
    copied = {}
    paths = [source / 'data/validation.jsonl', source / 'data/test.jsonl',
             source / 'observed_fit_report.json', source / 'source_manifest.json']
    paths += sorted((source / 'observed_bundles').glob('*.pt'))
    if not any(path.suffix == '.pt' for path in paths):
        raise ValueError('No frozen fitted bundles.')
    for original in paths:
        relative = original.relative_to(source)
        destination = root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original, destination)
        if file_hash(original) != file_hash(destination):
            raise ValueError(f'Input copy checksum mismatch: {relative}')
        copied[str(relative)] = file_hash(destination)
    write_json(root / 'requested_config.json', config, immutable=True)
    write_json(root / 'followup_protocol.json', {
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'source_run': str(source), 'source_test_results_sha256': audit['test_results_sha256'],
        'source_backbone_sha256': read_json(source / 'pilot/test/generation_integrity.json')['after'],
        'evaluation_max_new_tokens': 4096, 'prior_evaluation_max_new_tokens': 256,
        'only_changes': ['generation horizon', 'read-only distribution diagnostics'],
        'new_calibration_or_tuning': False, 'new_training': False,
        'validation_responses': 144, 'test_responses': 288,
        'request_labels': 'Freeze request types from prior review; independently review new responses blinded.',
        'distribution_measurement': {
            'comparison': 'before/after intervention at the SAME generated prefix',
            'every_step': 'Exact full-vocabulary metrics and top-10 IDs/probabilities.',
            'snapshots': 'Full float32 vocabulary scores at 1,128,1024,4096 when reached, plus final position.',
            'base_and_safety_prompt': 'Identity processor controls; safety prompt changes conditioning, not logits directly.',
            'threshold': 'max absolute probability change > 1e-7; numerical, not a safety criterion.',
            'caveat': 'A logit/probability change is not proof of safer output.'},
        'copied_frozen_inputs_sha256': copied,
        'safety_scoring': 'PENDING new blinded response review; never reuse old response outcome labels.',
    }, immutable=True)
    print(root)


if __name__ == '__main__':
    main()
