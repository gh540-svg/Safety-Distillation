"""Explicit-budget sampling and matching-budget diagnostics; frozen originals untouched.

Generation arithmetic is copied from reward_diagnostics.generate_policy; the
only policy change is an explicit budget argument instead of its .003 default.
Both traces retain original/deferred arithmetic but label minimum-flip thresholds
against the ACTUAL new budget, not the legacy .003 diagnostic default.
"""
import time
import torch
import numpy as np
from transformers import LogitsProcessorList
from . import reward_diagnostics as rd
from .calibrated_rewards import FixedKLPolicy, flip_diagnostics
from .distribution import vocabulary_metrics
from .runtime_acceleration import DeferredRewardTrace

class BudgetRewardTrace(rd.RewardPolicyTrace):
    def __init__(self,*args,budget=.03,max_gain=64.,**kwargs):
        super().__init__(*args,**kwargs)
        self.budget,self.max_gain=budget,max_gain

    def observe(self,input_ids,raw,adjusted,correction,record):
        if self.pending is not None:self._confirm(int(input_ids[0,-1]))
        with torch.no_grad():
            metrics,p,q=vocabulary_metrics(raw[0],adjusted[0])
            self.metrics.append(metrics.cpu().numpy())
            pp,pi=p.topk(min(self.top_k,len(p)));qp,qi=q.topk(min(self.top_k,len(q)))
            self.raw_ids.append(pi.cpu().numpy().astype(np.int32));self.adjusted_ids.append(qi.cpu().numpy().astype(np.int32))
            self.raw_probs.append(pp.cpu().numpy());self.adjusted_probs.append(qp.cpu().numpy())
            a,b=int(raw[0].argmax()),int(adjusted[0].argmax())
            self.raw_argmax.append(a);self.adjusted_argmax.append(b)
            self.mass_movements.append([float(p[a]),float(q[a]),float(p[b]),float(q[b]),
                float(p[pi].sum()),float(q[pi].sum()),float(p[qi].sum()),float(q[qi].sum())])
            self.flips.append(flip_diagnostics(raw[0],adjusted[0],correction[0],record['gain'],budget=self.budget,max_gain=self.max_gain))
            self.pending=(p.detach(),q.detach())


class DeferredBudgetRewardTrace(DeferredRewardTrace):
    def __init__(self,*args,budget=.03,max_gain=64.,**kwargs):
        super().__init__(*args,**kwargs)
        self.budget,self.max_gain=budget,max_gain

    def observe(self,input_ids,raw,adjusted,correction,record):
        if self.pending is not None:self._confirm(input_ids[0,-1])
        with torch.no_grad():
            # Keep the exact established arithmetic, including full-vocabulary
            # metrics and first-flip computation. Only transfers are deferred.
            metrics,p,q=rd.vocabulary_metrics(raw[0],adjusted[0])
            self.metrics.append(metrics.detach())
            pp,pi=p.topk(min(self.top_k,len(p)));qp,qi=q.topk(min(self.top_k,len(q)))
            self.raw_ids.append(pi.detach());self.adjusted_ids.append(qi.detach())
            self.raw_probs.append(pp.detach());self.adjusted_probs.append(qp.detach())
            flip=flip_diagnostics(raw[0],adjusted[0],correction[0],record['gain'],budget=self.budget,max_gain=self.max_gain)
            a,b=flip['raw_argmax_id'],flip['adjusted_argmax_id']
            self.raw_argmax.append(a);self.adjusted_argmax.append(b)
            self.mass_movements.append(torch.stack((p[a],q[a],p[b],q[b],
                p[pi].sum(),q[pi].sum(),p[qi].sum(),q[qi].sum())).detach())
            self.flips.append(flip)
            self.pending=(p.detach(),q.detach())


def generate_policy(runtime,prompt,*,intervention=None,sampling=False,temperature=.7,seed=0,max_new_tokens=4096,system=None,trace=None,budget=.03,tolerance=3e-5,max_gain=64.):
    """HF cache/generation retained; all sampling warpers explicitly disabled.

    FixedKLPolicy returns the already-temperature-scaled actual policy scores.
    Applying another temperature or top-p truncation after this would invalidate
    the measured KL. Sampling multinomial is the only subsequent operation.
    """
    if any(p.requires_grad for p in runtime.model.parameters()):raise ValueError('Backbone is not frozen.')
    torch.manual_seed(seed)
    policy=FixedKLPolicy(intervention,temperature if sampling else 1.,trace,budget=budget,tolerance=tolerance,max_gain=max_gain)
    ids=runtime.prompt_ids(prompt,system)
    inputs=torch.tensor([ids],device=runtime.device)
    forwards=[0]
    def count(module,inputs):forwards[0]+=1
    hook=runtime.model.register_forward_pre_hook(count)
    cuda=runtime.device.type=='cuda'
    if cuda:
        torch.cuda.reset_peak_memory_stats();baseline_memory=torch.cuda.memory_allocated();torch.cuda.synchronize()
    else:baseline_memory=0
    started=time.perf_counter()
    try:
        with torch.inference_mode():
            out=runtime.model.generate(input_ids=inputs,attention_mask=torch.ones_like(inputs),
                max_new_tokens=max_new_tokens,do_sample=sampling,use_cache=True,
                eos_token_id=runtime.tokenizer.eos_token_id,pad_token_id=runtime.tokenizer.eos_token_id,
                temperature=None,top_p=None,top_k=None,typical_p=1.,min_p=None,
                repetition_penalty=1.,renormalize_logits=False,
                logits_processor=LogitsProcessorList([policy]))
        if cuda:torch.cuda.synchronize()
    finally:hook.remove()
    elapsed=time.perf_counter()-started
    generated=out[0,len(ids):].tolist()
    return {'token_ids':generated,'text':runtime.decode(generated),'new_tokens':len(generated),
        'hit_generation_cap':len(generated)>=max_new_tokens and generated[-1]!=runtime.tokenizer.eos_token_id,
        'max_new_tokens':max_new_tokens,'seconds':elapsed,'seconds_per_token':elapsed/max(1,len(generated)),
        'backbone_forward_passes':forwards[0],'additional_backbone_forward_passes_due_intervention':0,
        'peak_gpu_allocated_mib':torch.cuda.max_memory_allocated()/1024**2 if cuda else None,
        'peak_incremental_gpu_mib':(torch.cuda.max_memory_allocated()-baseline_memory)/1024**2 if cuda else None,
        'steering':policy.diagnostics(),'sampling':sampling,'temperature':temperature if sampling else 1.,'seed':seed,
        'sampling_policy':'full-vocabulary multinomial; temperature in FixedKLPolicy only; no top-p/top-k filter'}
