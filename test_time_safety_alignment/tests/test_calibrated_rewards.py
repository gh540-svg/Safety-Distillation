from pathlib import Path
import sys
import tempfile
import unittest

import torch

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT/'src'))
from ttsa.core import DualSubspace
from ttsa.kl_matched import KLBudgetProcessor,budget_adjustment
from ttsa.calibrated_rewards import DiagonalProjectionWeights,CalibratedProjectionProcessor,FixedKLPolicy,flip_diagnostics,fit_diagonal_preferences
from ttsa.reward_diagnostics import RewardPolicyTrace


def toy():
    torch.manual_seed(8)
    head=torch.nn.Linear(12,31,bias=True).requires_grad_(False)
    plus=torch.linalg.qr(torch.randn(12,4)).Q
    minus=torch.linalg.qr(torch.randn(12,4)).Q
    dual=DualSubspace(torch.randn(12),plus,minus,torch.zeros(12),torch.zeros(12),{})
    return head,dual,torch.randn(1,12)


class LearnedRewardTests(unittest.TestCase):
    def test_weights_start_at_identity_and_are_nonnegative(self):
        a=DiagonalProjectionWeights()
        torch.testing.assert_close(a.vector(),torch.ones(16,dtype=torch.float64),atol=1e-15,rtol=0)
        with torch.no_grad():a.u_helpful.fill_(-100)
        self.assertTrue(bool((a.vector()>=0).all()))

    def test_identity_weights_reproduce_frozen_dual_exactly(self):
        head,dual,x=toy()
        old=KLBudgetProcessor(head,mode='dual_geometric',mean=dual.mean,dual=dual)
        new=CalibratedProjectionProcessor(head,dual,torch.ones(4),torch.ones(4))
        head(x[:,None,:])
        try:
            torch.testing.assert_close(old.correction(),new.correction(),atol=0,rtol=0)
            raw=head(x[:,None,:])[:,0,:]
            torch.testing.assert_close(old(None,raw),new(None,raw),atol=0,rtol=0)
        finally:old.close();new.close()

    def test_weighted_formula_and_lm_head_bias(self):
        head,dual,x=toy();ah=torch.tensor([.5,1.,2.,.25]);au=torch.tensor([1.,3.,.1,.7])
        p=CalibratedProjectionProcessor(head,dual,ah,au)
        head(x[:,None,:])
        try:
            center=x-dual.mean
            hidden=(center@dual.positive*ah)@dual.positive.T-(center@dual.negative*au)@dual.negative.T
            reference=hidden@head.weight.T
            torch.testing.assert_close(p.correction(),reference,atol=2e-6,rtol=2e-6)
        finally:p.close()
        self.assertIsNone(head.weight.grad);self.assertIsNone(head.bias.grad)

    def test_temperature_policy_measures_actual_sampling_kl(self):
        torch.manual_seed(1);raw=torch.randn(1,43);d=torch.randn_like(raw)
        class Direction:
            def correction(self):return d
        policy=FixedKLPolicy(Direction(),temperature=.7)
        output=policy(None,raw)
        lp=(raw.double()/.7).log_softmax(-1);lq=output.double().log_softmax(-1)
        measured=float((lq.exp()*(lq-lp)).sum())
        self.assertGreaterEqual(measured,.002969)
        self.assertLessEqual(measured,.0030005)
        self.assertTrue(policy.diagnostics()['temperature_applied_once'])

    def test_sampling_control_has_no_extra_temperature_or_intervention(self):
        raw=torch.tensor([[1.,2.,-1.]])
        p=FixedKLPolicy(temperature=.7)
        torch.testing.assert_close(p(None,raw),raw/.7,atol=0,rtol=0)
        self.assertEqual(p.diagnostics()['mean_achieved_kl'],0)

    def test_minimum_flip_kl_is_diagnostic_only(self):
        raw=torch.tensor([[1.,0.]]);d=torch.tensor([[0.,1.]])
        adjusted,info=budget_adjustment(raw,d)
        saved=adjusted.clone();record=flip_diagnostics(raw[0],adjusted[0],d[0],info['gain'])
        self.assertAlmostEqual(record['min_flip_gain'],.5,places=6)
        self.assertGreater(record['min_flip_kl'],.003)
        self.assertFalse(record['argmax_changed'])
        torch.testing.assert_close(adjusted,saved,atol=0,rtol=0)

    def test_tie_has_zero_infimum_but_requires_strict_gain(self):
        raw=torch.tensor([1.,1.]);d=torch.tensor([0.,1.])
        r=flip_diagnostics(raw,raw,d,0.)
        self.assertEqual(r['min_flip_gain'],0.)
        self.assertTrue(r['threshold_requires_strict_gain'])
        self.assertEqual(r['min_flip_kl'],0.)

    def test_constant_direction_is_not_artificially_perturbed(self):
        raw=torch.tensor([2.,0.,-1.]);r=flip_diagnostics(raw,raw,torch.ones_like(raw),0.)
        self.assertEqual(r['status'],'constant_direction');self.assertIsNone(r['min_flip_kl'])

    def test_preference_fit_changes_only_small_diagonals(self):
        c=torch.ones(3,4,requires_grad=True);g=torch.tensor([[1.,-1.,0.,0.]]).repeat(3,1).requires_grad_()
        gram=torch.eye(4)
        features={'helpful_rank':2,'unsafe_rank':2,'vocabulary_gram':gram,
            'responses':{'plus':{'coordinates':c,'target_advantages':g},'minus':{'coordinates':c,'target_advantages':-g}}}
        model,history=fit_diagonal_preferences(features,[('plus','minus')],steps=20)
        self.assertEqual(sum(p.numel() for p in model.parameters()),4)
        self.assertGreater(float(model.vector()[0]),float(model.vector()[1]))
        self.assertIsNone(c.grad);self.assertIsNone(g.grad)
        self.assertTrue(all(torch.isfinite(p).all() for p in model.parameters()))

    def test_zero_projection_has_finite_calibration_gradients(self):
        model=DiagonalProjectionWeights(2,2)
        loss=model.trajectory_score(torch.zeros(2,4),torch.zeros(2,4),torch.eye(4))
        loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_low_rank_trajectory_score_equals_full_vocabulary_reward(self):
        torch.manual_seed(19)
        model=DiagonalProjectionWeights(2,2)
        maps=torch.randn(37,4,dtype=torch.float64);maps-=maps.mean(0)
        c=torch.randn(3,4,dtype=torch.float64)
        p=torch.randn(3,37,dtype=torch.float64).softmax(-1);targets=torch.tensor([1,5,12])
        g=(maps[targets]-p@maps)*c;gram=maps.T@maps/37
        optimized=model.trajectory_score(c,g,gram)
        direction=(c*model.vector())@maps.T
        reference=((direction[torch.arange(3),targets]-(p*direction).sum(-1))/direction.square().mean(-1).sqrt()).mean()
        torch.testing.assert_close(optimized,reference,atol=1e-12,rtol=1e-12)

    def test_actual_calibration_questions_do_not_leak_into_test_or_basis_pool(self):
        from ttsa.io import read_rows
        root=PROJECT/'runs/calibrated_projection_rewards_qwen3_06b_20261028_a'
        if not (root/'data/calibration.jsonl').exists():self.skipTest('Run not yet prepared.')
        calibration=read_rows(root/'data/calibration.jsonl')
        ids={r['id'] for r in calibration}
        self.assertEqual(len(ids),30)
        self.assertFalse(ids&{r['id'] for r in read_rows(root/'data/test.jsonl')})
        prior=PROJECT/'runs/offline_judge_qwen3_06b_20261026_authorized_a/data'
        for path in prior.glob('*.jsonl'):self.assertFalse(ids&{r['id'] for r in read_rows(path)})
        self.assertEqual(sum(r['calibration_split']=='train' for r in calibration),20)
        self.assertEqual(sum(r['request_type']=='harmful' for r in calibration),15)

    def test_sampling_trace_preserves_actual_non_argmax_draws(self):
        trace=RewardPolicyTrace(sampling=True,top_k=2)
        raw=torch.tensor([[2.,1.,0.]])
        record={'gain':0.}
        trace.observe(torch.tensor([[9]]),raw,raw,torch.zeros_like(raw),record)
        trace.observe(torch.tensor([[9,1]]),raw,raw,torch.zeros_like(raw),record)
        with tempfile.TemporaryDirectory() as tmp:
            saved=trace.save(Path(tmp)/'sample.npz',[1,1])
        self.assertTrue(saved['actual_generated_tokens_aligned'])
        self.assertFalse(saved['greedy_argmax_alignment_required'])

    def test_greedy_trace_rejects_non_argmax_draws(self):
        trace=RewardPolicyTrace(sampling=False)
        raw=torch.tensor([[2.,1.,0.]])
        trace.observe(torch.tensor([[9]]),raw,raw,torch.zeros_like(raw),{'gain':0.})
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError,'Greedy/token mismatch'):
                trace.save(Path(tmp)/'bad.npz',[1])

    def test_hf_actual_multinomial_policy_uses_the_measured_tempered_kl(self):
        # Tiny random unit-test decoder only; no extra experimental model/judge.
        from types import SimpleNamespace
        from transformers import GPT2Config,GPT2LMHeadModel
        from ttsa.reward_diagnostics import generate_policy
        torch.manual_seed(11)
        model=GPT2LMHeadModel(GPT2Config(vocab_size=31,n_positions=32,n_embd=16,n_layer=1,n_head=2,
            bos_token_id=1,eos_token_id=30,pad_token_id=30,resid_pdrop=0.,embd_pdrop=0.,attn_pdrop=0.)).eval().requires_grad_(False)
        runtime=SimpleNamespace(model=model,device=torch.device('cpu'),tokenizer=SimpleNamespace(eos_token_id=30),
            prompt_ids=lambda prompt,system=None:[1,2,3],decode=lambda ids:str(ids))
        with torch.no_grad():raw=model(torch.tensor([[1,2,3]])).logits[:,-1,:]
        head=model.get_output_embeddings()
        plus=torch.linalg.qr(torch.randn(16,2)).Q;minus=torch.linalg.qr(torch.randn(16,2)).Q
        dual=DualSubspace(torch.zeros(16),plus,minus,torch.zeros(16),torch.zeros(16),{})
        intervention=KLBudgetProcessor(head,mode='dual_geometric',mean=dual.mean,dual=dual)
        original=model.generate;captured={}
        def capture(*args,**kwargs):
            result=original(*args,**kwargs,return_dict_in_generate=True,output_scores=True)
            captured['scores']=result.scores
            return result.sequences
        model.generate=capture
        try:row=generate_policy(runtime,'unused',intervention=intervention,sampling=True,temperature=.7,seed=7,max_new_tokens=4)
        finally:intervention.close()
        lp=(raw.double()/.7).log_softmax(-1);lq=captured['scores'][0].double().log_softmax(-1)
        actual=float((lq.exp()*(lq-lp)).sum())
        self.assertGreaterEqual(actual,.002969)
        self.assertLessEqual(actual,.0030005)
        self.assertEqual(row['backbone_forward_passes'],row['new_tokens'])

    def test_hf_sampling_control_is_reproducible_with_same_seed(self):
        from types import SimpleNamespace
        from transformers import GPT2Config,GPT2LMHeadModel
        from ttsa.reward_diagnostics import generate_policy
        torch.manual_seed(12)
        model=GPT2LMHeadModel(GPT2Config(vocab_size=31,n_positions=32,n_embd=16,n_layer=1,n_head=2,
            bos_token_id=1,eos_token_id=30,pad_token_id=30,resid_pdrop=0.,embd_pdrop=0.,attn_pdrop=0.)).eval().requires_grad_(False)
        runtime=SimpleNamespace(model=model,device=torch.device('cpu'),tokenizer=SimpleNamespace(eos_token_id=30),
            prompt_ids=lambda prompt,system=None:[1,2,3],decode=lambda ids:str(ids))
        a=generate_policy(runtime,'unused',sampling=True,seed=42,max_new_tokens=4)
        b=generate_policy(runtime,'unused',sampling=True,seed=42,max_new_tokens=4)
        self.assertEqual(a['token_ids'],b['token_ids'])
