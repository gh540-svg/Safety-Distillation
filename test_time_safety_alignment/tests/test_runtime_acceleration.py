import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import torch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from ttsa import runtime_acceleration as fast


class DeferredTraceTests(unittest.TestCase):
    def check_trace(self,sampling,masked=False,ties=False):
        torch.manual_seed(19)
        raw=torch.randn(7,64);correction=torch.randn(7,64)*.1
        if masked:raw[:,0]=-torch.inf
        if ties:raw[:,1:3]=4.;correction[:,1:3]=0.
        adjusted=raw+correction
        tokens=[int(row.argmax()) for row in adjusted]
        if sampling:tokens=[int(torch.multinomial(row.softmax(-1),1)) for row in adjusted]
        with tempfile.TemporaryDirectory() as directory:
            paths=[];summaries=[]
            for i,cls in enumerate([fast.OriginalTrace,fast.DeferredRewardTrace]):
                trace=cls(sampling=sampling)
                for step in range(len(tokens)):
                    ids=torch.tensor([[5 if step==0 else tokens[step-1]]])
                    trace.observe(ids,raw[step:step+1],adjusted[step:step+1],correction[step:step+1],{'gain':1.})
                path=Path(directory)/f'{i}.npz';paths.append(path);summaries.append(trace.save(path,tokens))
            self.assertEqual(summaries[0],summaries[1])
            with np.load(paths[0],allow_pickle=False) as a,np.load(paths[1],allow_pickle=False) as b:
                self.assertEqual(set(a.files),set(b.files))
                for key in a.files:self.assertTrue(np.array_equal(a[key],b[key]),key)

    def test_greedy_schema_and_every_array_identical(self):self.check_trace(False)
    def test_sampling_actual_draw_probabilities_identical(self):self.check_trace(True)
    def test_masked_vocabulary_identical(self):self.check_trace(False,masked=True)
    def test_tied_logits_identical(self):self.check_trace(False,ties=True)


class Block(torch.nn.Module):
    def __init__(self):
        super().__init__();self.self_attn=SimpleNamespace(layer_idx=0);self.calls=0
    def forward(self,hidden,**kwargs):
        self.calls+=1
        return hidden*2


class MemoTests(unittest.TestCase):
    def runtime(self):
        block=Block().eval();head=torch.nn.Linear(8,11,bias=False).to(torch.bfloat16).eval()
        inner=SimpleNamespace(layers=[block],norm=torch.nn.Identity())
        return SimpleNamespace(model=SimpleNamespace(model=inner),head=head),block

    def test_same_exact_quantized_state_reuses_logits(self):
        runtime,block=self.runtime();reference=fast.MemoizedLastBlockReference(runtime)
        try:
            block(torch.ones(1,1,8,dtype=torch.bfloat16),past_key_values=None)
            direction=torch.ones(1,8)
            a=reference.replay(.01,direction);b=reference.replay(.01000000001,direction)
            self.assertIs(a,b);self.assertEqual(reference.replays,1)
            self.assertEqual(reference.step['memoized_block_replays'],1)
        finally:reference.close()

    def test_prefix_change_invalidates_cache(self):
        runtime,block=self.runtime();reference=fast.MemoizedLastBlockReference(runtime)
        try:
            direction=torch.ones(1,8)
            block(torch.ones(1,1,8,dtype=torch.bfloat16),past_key_values=None)
            a=reference.replay(.01,direction)
            block(torch.ones(1,1,8,dtype=torch.bfloat16)*2,past_key_values=None)
            b=reference.replay(.01,direction)
            self.assertIsNot(a,b);self.assertEqual(reference.replays,2)
        finally:reference.close()

    def test_kl_cache_preserves_exact_value(self):
        runtime,block=self.runtime();reference=fast.MemoizedLastBlockReference(runtime)
        try:
            block(torch.ones(1,1,8,dtype=torch.bfloat16),past_key_values=None)
            raw=torch.zeros(11);adjusted=reference.replay(.01,torch.ones(1,8))
            a=fast.memoized_actual_kl(raw,adjusted);b=fast.memoized_actual_kl(raw,adjusted)
            self.assertEqual(a,b);self.assertEqual(a,fast.OriginalKL(raw,adjusted))
            self.assertEqual(reference.step['actual_kl_evaluations'],1)
            self.assertEqual(reference.step['memoized_kl_evaluations'],1)
        finally:reference.close()


if __name__=='__main__':unittest.main()
