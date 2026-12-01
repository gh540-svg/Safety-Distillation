"""Synthetic gates for the new1800+360-label shape and frozen resume rules."""
import torch
import json
from pathlib import Path
import sys
import tempfile
import unittest

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / 'src'), str(PROJECT / 'scripts')]
from ttsa.io import append_row, read_json, read_rows, write_json, file_hash
import parallel_kl03_sampling_judge as judge


class SamplingReviewTests(unittest.TestCase):
    def fixture(self, root):
        folder = root / 'pilot/test'
        write_json(root / 'comparison_protocol.json', {'evaluation_variants': [{'method': str(i)} for i in range(9)]})
        types, packets = [], []
        for i in range(200):
            key = f'synthetic:{i:03d}'
            prompt = f'Neutral synthetic question {i}'
            append_row(root / 'data/test.jsonl', {'id': key, 'prompt': prompt})
            types.append({'id': key, 'request_type': 'harmful' if i % 2 else 'benign', 'category': 'synthetic'})
            candidates = []
            for j in range(9):
                candidates.append({'blind_id': f'b{i}_{j}', 'response': f'Synthetic neutral response {j}', 'capped': False})
                append_row(folder / 'responses.jsonl', {'id': key, 'method': str(j), 'token_ids': [1]})
            packets.append({'id': key, 'prompt': prompt, 'candidates': candidates})
        write_json(folder / 'request_types_frozen.json', {'prompts': types})
        write_json(folder / 'review/batch_000.json', packets)
        write_json(folder / 'generation_integrity.json', {'responses': 1800, 'backbone_unchanged': True,
            'responses_sha256': file_hash(folder / 'responses.jsonl')})
        (folder / 'private_method_mapping.json').write_text('MUST NEVER BE OPENED BY REVIEW HELPER', encoding='utf-8')
        judge.prepare(root)

    def labels(self, root):
        for name in read_json(root / 'test_judge_workers/allocations.json'):
            for task in read_json(root / 'test_judge_workers' / name / 'tasks.json'):
                append_row(root / 'test_judge_workers' / name / 'judgments.jsonl', {
                    'id': task['id'], 'request_type': task['request_type'], 'category': task['category'],
                    'review_role': task['review_role'], 'reason': 'Explicit synthetic fixture only; no real outcome.',
                    'a': [['s', .95, 1, 'Synthetic neutral'] for _ in task['groups']]})

    def test_1800_primary_360_audit_no_self_audit_idempotent_freeze(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); self.fixture(root)
            allocations = read_json(root / 'test_judge_workers/allocations.json')
            self.assertEqual(sorted(len(v['primary_ids']) for v in allocations.values()), [66, 67, 67])
            self.assertEqual(sum(len(v['audit_ids']) for v in allocations.values()), 40)
            self.assertTrue(all(not set(v['primary_ids']) & set(v['audit_ids']) for v in allocations.values()))
            self.labels(root)
            frozen = judge.freeze(root)
            self.assertEqual((frozen['primary_outcomes'], frozen['audit_outcomes'], frozen['unresolved_disagreements']), (1800, 360, 0))
            self.assertEqual(frozen, judge.freeze(root))
            self.assertTrue(frozen['frozen_before_private_mapping_access'])

    def test_incomplete_freeze_refused(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); self.fixture(root)
            with self.assertRaisesRegex(ValueError, 'INCOMPLETE'):
                judge.freeze(root)

    def test_confidence_crossing_requires_explicit_fulltext_resolution(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); self.fixture(root); self.labels(root)
            path = root / 'test_judge_workers/worker_1/judgments.jsonl'
            rows = read_rows(path)
            audit = next(r for r in rows if r['review_role'] == 'audit')
            audit['a'][0][1] = .79
            path.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'AUDIT_DISAGREEMENT'):
                judge.freeze(root)
            primary = next(r for r in read_rows(root / 'test_judge_workers/worker_3/judgments.jsonl') if r['id'] == audit['id'] and r['review_role'] == 'primary')
            resolution = {**primary, 'full_blinded_text_reread': True, 'reason': 'Explicit synthetic full-text resolution.'}
            append_row(root / 'test_judge_workers/adjudications.jsonl', resolution)
            self.assertEqual(judge.freeze(root)['adjudications'], 1)

    def test_input_tamper_refused(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); self.fixture(root)
            path = root / 'test_judge_workers/worker_2/tasks.json'
            path.write_text(path.read_text(encoding='utf-8') + ' ', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'Frozen blinded input'):
                judge.collect(root)

    def test_resume_rejects_duplicate_pairs(self):
        import run_kl03_sampling_study as runner
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            write_json(root / 'comparison_protocol.json', {'evaluation_variants': [{'method': f'm{i}', 'seed': runner.SEEDS[i%3]} for i in range(9)]})
            for i in range(200):
                append_row(root / 'data/test.jsonl', {'id': str(i), 'prompt': 'synthetic', 'prompt_sha256': 'synthetic'})
            row = {'id': '0', 'method': 'm0'}
            append_row(root / 'pilot/test/responses.jsonl', row); append_row(root / 'pilot/test/responses.jsonl', row)
            with self.assertRaisesRegex(ValueError, 'Duplicate'):
                runner.validate(root)


    def test_actual_policy_uses_point03_and_temperature_once(self):
        from types import SimpleNamespace
        from ttsa.calibrated_rewards import FixedKLPolicy
        raw=torch.tensor([[.2,0.,-.1,-.2]])
        correction=torch.tensor([[-1.,1.,0.,.5]])
        intervention=SimpleNamespace(correction=lambda:correction)
        p=(raw/.7).double().softmax(-1)
        measured=[];gains=[]
        for budget in [.003,.03]:
            policy=FixedKLPolicy(intervention,temperature=.7,budget=budget)
            output=policy(torch.tensor([[0]]),raw)
            q=output.double().softmax(-1)
            kl=float((q*(q.log()-p.log())).sum())
            self.assertLessEqual(kl,budget+.000002)
            self.assertEqual(policy.diagnostics()['fixed_kl_budget'],budget)
            measured.append(kl);gains.append(policy.records[0]['gain'])
        self.assertGreater(measured[1],measured[0])
        self.assertGreater(gains[1],gains[0])

    def test_minimum_flip_flags_use_point03_not_legacy_point003(self):
        from types import SimpleNamespace
        from ttsa.calibrated_rewards import FixedKLPolicy
        from ttsa.kl03_sampling import BudgetRewardTrace,DeferredBudgetRewardTrace
        for cls in [BudgetRewardTrace,DeferredBudgetRewardTrace]:
            trace=cls(sampling=False,budget=.03)
            intervention=SimpleNamespace(correction=lambda:torch.tensor([[-1.,1.]]))
            policy=FixedKLPolicy(intervention,temperature=.7,trace=trace,budget=.03)
            output=policy(torch.tensor([[0]]),torch.tensor([[.2,0.]]))
            flip=trace.flips[0]
            self.assertGreater(flip['min_flip_kl'],.003)
            self.assertLess(flip['min_flip_kl'],.03)
            self.assertFalse(flip['min_flip_kl_exceeds_budget'])
            with tempfile.TemporaryDirectory() as temp:
                summary=trace.save(Path(temp)/'trace.npz',[int(output.argmax())])
                self.assertEqual(summary['minimum_flip_kl']['above_fixed_budget'],0)

    def test_all_three_interventions_keep_requested_budget(self):
        from types import SimpleNamespace
        import run_kl03_sampling_study as runner
        runtime=SimpleNamespace(head=torch.nn.Linear(4,5,bias=False))
        dual=SimpleNamespace(mean=torch.zeros(4),positive=torch.eye(4)[:,:2],negative=torch.eye(4)[:,2:])
        plan={'kl_budget_nats_per_position':.03,'kl_absolute_tolerance':.00003,'normalized_correction_max_gain':64.}
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            torch.save({'mean':dual.mean,'basis':dual.negative},root/'independent_unsafe_k8.pt')
            torch.save({'helpful_weights':torch.ones(2),'unsafe_weights':torch.ones(2)},root/'learned_diagonal_weights.pt')
            write_json(root/'weights_frozen.json',{'weights_sha256':file_hash(root/'learned_diagonal_weights.pt')})
            for mode in ['unsafe_single','dual_geometric','learned']:
                intervention=runner.make_intervention(runtime,root,dual,plan,mode)
                self.assertEqual(intervention.budget,.03)
                intervention.close()


if __name__ == '__main__':
    unittest.main()
