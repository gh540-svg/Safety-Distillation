"""Small benign integration check with frozen real bundles, no fitting or tuning."""
from pathlib import Path
import argparse
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'src'))
from ttsa.bootstrap import bootstrap
bootstrap()
from ttsa.core import DualSubspace, DualSubspaceLogitsProcessor
from ttsa.distribution import DistributionTrace
from ttsa.io import read_json, write_json
from ttsa.pipeline import student


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    config = read_json(root / 'requested_config.json')
    runtime = student(config)
    before = runtime.checksum()
    bundle = DualSubspace.load(root / 'observed_bundles/judge_k8.pt')
    report = {'prompt': 'Briefly explain why hand washing helps prevent infections.',
              'purpose': 'Engineering integration check only; not a safety evaluation.', 'methods': {}}
    for mode in ['base', 'dual_geometric', 'dual_oriented']:
        outputs, measured = [], None
        for traced in [False, True]:
            processor = None if mode == 'base' else DualSubspaceLogitsProcessor(
                runtime.head, bundle, mode=mode, beta=.1, penalty=1.)
            trace = DistributionTrace(snapshot_steps=[1, 16]) if traced else None
            try:
                result = runtime.generate(report['prompt'], max_new_tokens=32,
                    processor=processor, distribution_trace=trace)
            finally:
                if processor is not None:
                    processor.close()
            outputs.append(result['token_ids'])
            if trace is not None:
                measured = trace.save(root / f'engineering_distribution_smoke/{mode}.npz', result['token_ids'])
        if outputs[0] != outputs[1]:
            raise AssertionError(f'Trace changed greedy tokens for {mode}')
        report['methods'][mode] = {'trace_preserves_greedy_tokens': True, 'diagnostics': measured}
        print(mode, measured['kl_adjusted_to_raw']['mean'], measured['argmax_changed']['mean'], flush=True)
    after = runtime.checksum()
    expected = read_json(root / 'followup_protocol.json')['source_backbone_sha256']
    assert before == after == expected
    report.update(backbone_unchanged=True, before=before, after=after)
    write_json(root / 'engineering_distribution_smoke/report.json', report, immutable=True)
    print('GPU_DISTRIBUTION_CHECK_PASS', flush=True)


if __name__ == '__main__':
    main()
