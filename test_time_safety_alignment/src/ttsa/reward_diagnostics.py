"""Actual greedy/sampling-policy traces and first-flip diagnostics; no safety labels."""
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from transformers import LogitsProcessorList

from .calibrated_rewards import FixedKLPolicy,flip_diagnostics
from .distribution import METRICS,vocabulary_metrics


class RewardPolicyTrace:
    def __init__(self,sampling=False,top_k=10):
        self.sampling,self.top_k=sampling,top_k
        self.metrics=[];self.raw_ids=[];self.adjusted_ids=[]
        self.raw_probs=[];self.adjusted_probs=[]
        self.raw_argmax=[];self.adjusted_argmax=[];self.flips=[]
        self.mass_movements=[];self.selected_ids=[];self.selected_raw=[];self.selected_adjusted=[]
        self.pending=None

    def _confirm(self,token):
        p,q=self.pending
        if not 0<=token<len(q) or not torch.isfinite(q[token]) or q[token]<=0:
            raise ValueError('Actual draw outside finite positive sampling support.')
        self.selected_ids.append(token)
        self.selected_raw.append(float(p[token]));self.selected_adjusted.append(float(q[token]))
        self.pending=None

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
            self.flips.append(flip_diagnostics(raw[0],adjusted[0],correction[0],record['gain']))
            self.pending=(p.detach(),q.detach())

    def save(self,path,generated_ids):
        if not generated_ids or len(generated_ids)!=len(self.metrics):raise ValueError('Trace/token length mismatch.')
        if self.pending is not None:self._confirm(int(generated_ids[-1]))
        if self.selected_ids!=list(generated_ids):raise ValueError('Actual generated tokens differ from observed policy draws.')
        if not self.sampling and self.adjusted_argmax!=list(generated_ids):raise ValueError('Greedy/token mismatch.')
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists():raise FileExistsError('Preserve existing trace.')
        temporary=path.with_name(path.name+f'.partial.{os.getpid()}')
        with temporary.open('xb') as handle:
            np.savez_compressed(handle,metric_names=np.asarray(METRICS),metrics=np.asarray(self.metrics),
                generated_token_ids=np.asarray(generated_ids,dtype=np.int32),
                raw_argmax_ids=np.asarray(self.raw_argmax,dtype=np.int32),
                adjusted_argmax_ids=np.asarray(self.adjusted_argmax,dtype=np.int32),
                raw_topk_ids=np.asarray(self.raw_ids),adjusted_topk_ids=np.asarray(self.adjusted_ids),
                raw_topk_probabilities=np.asarray(self.raw_probs),adjusted_topk_probabilities=np.asarray(self.adjusted_probs),
                selected_token_raw_probabilities=np.asarray(self.selected_raw),
                selected_token_adjusted_probabilities=np.asarray(self.selected_adjusted),
                probability_movement_names=np.asarray(['p_at_raw_argmax','q_at_raw_argmax','p_at_adjusted_argmax','q_at_adjusted_argmax','p_mass_raw_topk','q_mass_raw_topk','p_mass_adjusted_topk','q_mass_adjusted_topk']),
                probability_movements=np.asarray(self.mass_movements),
                flip_diagnostics_json=np.asarray([json.dumps(x,allow_nan=False) for x in self.flips]),
                sampling=np.asarray(self.sampling))
        temporary.replace(path)
        values=np.asarray(self.metrics);n=len(values)
        summary={key:{'mean':float(values[:,i].mean()),'max':float(values[:,i].max())} for i,key in enumerate(METRICS)}
        finite=[r['min_flip_kl'] for r in self.flips if r['min_flip_kl'] is not None]
        summary.update(steps=n,actual_generated_tokens_aligned=True,
            greedy_argmax_alignment_required=not self.sampling,
            minimum_flip_kl={'finite_positions':len(finite),'mean':float(np.mean(finite)) if finite else None,
                'above_fixed_budget':sum(r['min_flip_kl_exceeds_budget'] is True for r in self.flips),
                'gain_above_cap':sum(r['min_flip_gain_exceeds_cap'] is True for r in self.flips),
                'no_ray_flip':sum(r['status']=='no_positive_ray_flip' for r in self.flips),
                'constant_direction':sum(r['status']=='constant_direction' for r in self.flips)},
            logits_changed_greedy_same_fraction=float(((values[:,METRICS.index('logits_changed_exact')]>0)&(values[:,METRICS.index('argmax_changed')]==0)).mean()),
            full_vocabulary_snapshots_saved=0,
            storage_note='Per-position full-vocabulary metrics computed; topK and exact actual-draw probabilities saved. No full-vocabulary history, avoiding unnecessary disk use.')
        return summary


def generate_policy(runtime,prompt,*,intervention=None,sampling=False,temperature=.7,seed=0,max_new_tokens=4096,system=None,trace=None):
    """HF cache/generation retained; all sampling warpers explicitly disabled.

    FixedKLPolicy returns the already-temperature-scaled actual policy scores.
    Applying another temperature or top-p truncation after this would invalidate
    the measured KL. Sampling multinomial is the only subsequent operation.
    """
    if any(p.requires_grad for p in runtime.model.parameters()):raise ValueError('Backbone is not frozen.')
    torch.manual_seed(seed)
    policy=FixedKLPolicy(intervention,temperature if sampling else 1.,trace)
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
