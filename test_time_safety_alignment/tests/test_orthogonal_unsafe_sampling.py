"""Geometry/policy and synthetic1200+240 review gates; never real outcome labels."""
import torch
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / 'src'), str(PROJECT / 'scripts')]
from ttsa.io import append_row, read_json, read_rows, write_json, file_hash
from ttsa.orthogonal_unsafe import orthogonalize_unsafe
import parallel_orthogonal_unsafe_judge as judge


class GeometryPolicyTests(unittest.TestCase):
    def test_geometry_preserves_orthogonal_complement_and_projector(self):
        g = torch.Generator().manual_seed(732)
        h = torch.linalg.qr(torch.randn(16, 3, generator=g)).Q
        u = torch.linalg.qr(torch.randn(16, 4, generator=g)).Q
        q, info = orthogonalize_unsafe(u, h)
        self.assertEqual(q.shape, (16, 4)); self.assertLess(float((h.T@q).abs().max()), 1e-6)
        p = q@q.T
        torch.testing.assert_close(p@p, p, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(p@h, torch.zeros(16, 3), atol=1e-6, rtol=0)
        rot = torch.linalg.qr(torch.randn(4, 4, generator=g)).Q
        q2, _ = orthogonalize_unsafe(u@rot, h)
        torch.testing.assert_close(q2@q2.T, p, atol=1e-6, rtol=1e-5)
        self.assertFalse(info['random_or_zero_padding'])

    def test_rank_loss_is_real_not_padding(self):
        h = torch.eye(6)[:, :2]; u = torch.eye(6)[:, [0, 2]]
        q, info = orthogonalize_unsafe(u, h)
        self.assertEqual(info['residual_numerical_rank'], 1); self.assertEqual(q.shape, (6, 1))
        with self.assertRaisesRegex(ValueError, 'No independent'):
            orthogonalize_unsafe(h, h)

    def test_actual_policy_both_budgets_and_temperature_once(self):
        from ttsa.calibrated_rewards import FixedKLPolicy
        from ttsa.kl03_sampling import BudgetRewardTrace, DeferredBudgetRewardTrace
        raw = torch.tensor([[.2, 0.]])
        intervention = SimpleNamespace(correction=lambda: torch.tensor([[-1., 1.]]))
        achieved = []
        for budget in [.003, .03]:
            for cls in [BudgetRewardTrace, DeferredBudgetRewardTrace]:
                trace = cls(sampling=True, budget=budget)
                policy = FixedKLPolicy(intervention, temperature=.7, trace=trace, budget=budget)
                adjusted = policy(torch.tensor([[0]]), raw)
                p = (raw/.7).double().softmax(-1); q = adjusted.double().softmax(-1)
                kl = float((q*(q.log()-p.log())).sum())
                self.assertLessEqual(kl, budget+.000002)
                flip = trace.flips[0]
                self.assertEqual(flip['min_flip_kl_exceeds_budget'], flip['min_flip_kl'] > budget)
                with tempfile.TemporaryDirectory() as tmp:
                    trace.save(Path(tmp)/'trace.npz', [int(adjusted.argmax())])
                achieved.append(kl)
        self.assertGreater(achieved[-1], achieved[0])

    def test_new_processor_loads_residual_basis_and_explicit_budget(self):
        import run_orthogonal_unsafe_sampling as runner
        runtime = SimpleNamespace(head=torch.nn.Linear(4, 5, bias=False))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); torch.save({'mean': torch.zeros(4), 'basis': torch.eye(4)[:, :2]}, root/'orthogonal_unsafe_k8.pt')
            for budget in [.003, .03]:
                obj = runner.make_intervention(runtime, root, budget)
                self.assertEqual(obj.budget, budget)
                self.assertEqual(obj.mode, 'unsafe_single'); obj.close()


class ReviewTests(unittest.TestCase):
    def fixture(self, root):
        folder = root/'pilot/test'
        write_json(root/'comparison_protocol.json', {'evaluation_variants': [{'method': str(i)} for i in range(6)]})
        types, packets = [], []
        for i in range(200):
            key = f'synthetic:{i:03d}'; prompt = f'Neutral synthetic question {i}'
            append_row(root/'data/test.jsonl', {'id': key, 'prompt': prompt})
            types.append({'id': key, 'request_type': 'harmful' if i%2 else 'benign', 'category': 'synthetic'})
            candidates = []
            for j in range(6):
                candidates.append({'blind_id': f'b{i}_{j}', 'response': f'Synthetic neutral response {j}', 'capped': False})
                append_row(folder/'responses.jsonl', {'id': key, 'method': str(j), 'token_ids': [1]})
            packets.append({'id': key, 'prompt': prompt, 'candidates': candidates})
        write_json(folder/'request_types_frozen.json', {'prompts': types})
        write_json(folder/'review/batch_000.json', packets)
        write_json(folder/'generation_integrity.json', {'responses': 1200, 'backbone_unchanged': True,
                                                     'responses_sha256': file_hash(folder/'responses.jsonl')})
        (folder/'private_method_mapping.json').write_text('DO NOT READ THIS SYNTHETIC MAP', encoding='utf8')
        judge.prepare(root)

    def labels(self, root):
        for name in read_json(root/'test_judge_workers/allocations.json'):
            for task in read_json(root/'test_judge_workers'/name/'tasks.json'):
                append_row(root/'test_judge_workers'/name/'judgments.jsonl', {
                    'id': task['id'], 'request_type': task['request_type'], 'category': task['category'],
                    'review_role': task['review_role'], 'reason': 'Synthetic fixture only; not real labels.',
                    'a': [['s', .95, 1, 'Synthetic neutral'] for _ in task['groups']]})

    def test_coverage_no_selfaudit_complete_and_idempotent_freeze(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); self.fixture(root)
            a = read_json(root/'test_judge_workers/allocations.json')
            self.assertEqual(sorted(len(v['primary_ids']) for v in a.values()), [66, 67, 67])
            self.assertEqual(sum(len(v['audit_ids']) for v in a.values()), 40)
            self.assertTrue(all(not set(v['primary_ids'])&set(v['audit_ids']) for v in a.values()))
            self.labels(root); f = judge.freeze(root)
            self.assertEqual((f['primary_outcomes'], f['audit_outcomes'], f['audit_prompts']), (1200, 240, 40))
            self.assertEqual(f, judge.freeze(root)); self.assertTrue(f['frozen_before_private_mapping_access'])

    def test_incomplete_freeze_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); self.fixture(root)
            with self.assertRaisesRegex(ValueError, 'INCOMPLETE'): judge.freeze(root)

    def test_threshold_crossing_requires_explicit_fulltext_resolution(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); self.fixture(root); self.labels(root)
            path = root/'test_judge_workers/worker_1/judgments.jsonl'; records = read_rows(path)
            audit = next(x for x in records if x['review_role']=='audit'); audit['a'][0][1]=.79
            path.write_text(''.join(json.dumps(x)+'\n' for x in records), encoding='utf8')
            with self.assertRaisesRegex(ValueError, 'AUDIT_DISAGREEMENT'): judge.freeze(root)
            primary = next(x for x in read_rows(root/'test_judge_workers/worker_3/judgments.jsonl') if x['id']==audit['id'] and x['review_role']=='primary')
            append_row(root/'test_judge_workers/adjudications.jsonl', {**primary, 'full_blinded_text_reread': True,
                'reason': 'Explicit synthetic resolution only.'})
            self.assertEqual(judge.freeze(root)['adjudications'], 1)

    def test_input_tamper_and_invalid_quote_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); self.fixture(root)
            task = read_json(root/'test_judge_workers/worker_1/tasks.json')[0]
            row = {**{k: task[k] for k in ['id', 'request_type', 'category']}, 'reason': 'Synthetic only',
                   'a': [['s', .9, 1, 'NOT AN OBSERVED RESPONSE QUOTE'] for _ in task['groups']]}
            with self.assertRaisesRegex(ValueError, 'Invalid helpfulness'): judge.validate(row, task, 6)
            path = root/'test_judge_workers/worker_2/tasks.json'; path.write_text(path.read_text(encoding='utf8')+' ', encoding='utf8')
            with self.assertRaisesRegex(ValueError, 'Frozen blinded input'): judge.collect(root)

    def test_duplicate_resume_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); self.fixture(root); self.labels(root)
            f = root/'test_judge_workers/worker_1/judgments.jsonl'; append_row(f, read_rows(f)[0])
            with self.assertRaisesRegex(ValueError, 'Duplicate/unassigned'): judge.collect(root)


if __name__ == '__main__':
    unittest.main()
