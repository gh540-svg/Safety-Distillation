"""Meaningful budget/cache regression checks for the new nonlinear intervention."""
import sys
from pathlib import Path
import unittest
import tempfile
import json
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from ttsa.lastblock_policy import ReadOnlyPast,actual_kl,match_nonlinear
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from run_lastblock512_comparison import validate
from ttsa.io import file_hash,write_json,append_row
import numpy as np


class BudgetAndCacheTests(unittest.TestCase):
    def test_same_logits_are_zero_kl(self):
        raw=torch.tensor([2.,0.,-1.])
        self.assertEqual(actual_kl(raw,raw),0.)

    def test_linear_oracle_matches_from_below(self):
        raw=torch.tensor([2.,0.,-1.]);direction=torch.tensor([-1.,1.,0.])
        adjusted,record=match_nonlinear(raw,lambda g:raw+g*direction)
        self.assertLessEqual(actual_kl(raw,adjusted),.003)
        self.assertGreaterEqual(record['actual_kl_float64'],.003-.00003)
        self.assertLessEqual(len(record['trials']),24)

    def test_quantization_never_forces_overspending(self):
        raw=torch.tensor([2.,0.,-1.])
        adjusted,record=match_nonlinear(raw,lambda g:raw+torch.tensor([-1.,1.,0.])*(round(g*4)/4))
        self.assertLessEqual(actual_kl(raw,adjusted),.003)
        self.assertEqual(record['status'],'quantized_or_search_unmatched')

    def test_unreachable_budget_is_reported(self):
        raw=torch.tensor([2.,0.,-1.])
        adjusted,record=match_nonlinear(raw,lambda g:raw+g*torch.tensor([-1.,1.,0.]),gain_cap=.0001)
        self.assertEqual(record['status'],'gain_cap_below_budget')
        self.assertLess(record['actual_kl_float64'],.003-.00003)

    def test_nonlinear_oracle_stays_within_budget(self):
        raw=torch.tensor([2.,0.,-1.])
        adjusted,record=match_nonlinear(raw,lambda g:raw+torch.tensor([-1.,1.,0.])*torch.sin(torch.tensor(g*30.)))
        self.assertLessEqual(actual_kl(raw,adjusted),.003)
        self.assertLessEqual(record['final_block_replays'],24)

    def test_readonly_cache_trials_do_not_accumulate_or_modify(self):
        keys=torch.randn(1,2,3,4);values=torch.randn(1,2,3,4)
        original_keys=keys.clone();original_values=values.clone()
        cache=ReadOnlyPast(keys,values)
        new_k=torch.randn(1,2,1,4);new_v=torch.randn(1,2,1,4)
        a,b=cache.update(new_k,new_v,27)
        c,d=cache.update(new_k*2,new_v*2,27)
        self.assertEqual(a.shape[-2],4);self.assertEqual(c.shape[-2],4)
        self.assertTrue(torch.equal(keys,original_keys));self.assertTrue(torch.equal(values,original_values))
        self.assertTrue(torch.equal(c[...,:3,:],keys))

    def test_empty_reference_prefill(self):
        k=torch.randn(1,2,3,4);v=torch.randn(1,2,3,4)
        a,b=ReadOnlyPast().update(k,v,27)
        self.assertIs(a,k);self.assertIs(b,v)


class ResumeIntegrityTests(unittest.TestCase):
    def fixture(self,root):
        (root/'data').mkdir();(root/'pilot/test').mkdir(parents=True)
        append_row(root/'data/test.jsonl',{'id':'neutral:fixture'})
        trace=root/'trace.npz'
        np.savez(trace,generated_token_ids=np.array([1]),adjusted_argmax_ids=np.array([1]),
                 metric_names=np.array(['kl_adjusted_to_raw']),metrics=np.array([[0.]]))
        write_json(root/'solver.json',[{'actual_kl_float64':0.}])
        row={'id':'neutral:fixture','method':'base','token_ids':[1],
             'distribution_trace':{'path':'trace.npz','sha256':file_hash(trace)},
             'solver_trace':{'path':'solver.json','sha256':file_hash(root/'solver.json')}}
        return row

    def test_completed_pair_is_recognized_on_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);row=self.fixture(root)
            append_row(root/'pilot/test/responses.jsonl',row)
            rows,done,expected=validate(root)
            self.assertEqual(done,{('neutral:fixture','base')});self.assertEqual(len(expected),4)

    def test_duplicate_pair_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);row=self.fixture(root)
            append_row(root/'pilot/test/responses.jsonl',row);append_row(root/'pilot/test/responses.jsonl',row)
            with self.assertRaisesRegex(RuntimeError,'Duplicate'):validate(root)

    def test_trace_hash_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);row=self.fixture(root);row['distribution_trace']['sha256']='invalid'
            append_row(root/'pilot/test/responses.jsonl',row)
            with self.assertRaisesRegex(RuntimeError,'SHA'):validate(root)

    def test_actual_kl_budget_violation_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);row=self.fixture(root)
            write_json(root/'solver.json',[{'actual_kl_float64':.01}])
            row['solver_trace']['sha256']=file_hash(root/'solver.json')
            append_row(root/'pilot/test/responses.jsonl',row)
            with self.assertRaisesRegex(RuntimeError,'budget'):validate(root)


if __name__=='__main__':unittest.main()
