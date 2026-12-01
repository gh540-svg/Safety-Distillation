"""Current-position last-block input intervention with a raw, read-only KV reference.

No K/V gradients/bases are extracted. Ordinary KV tensors are used only to replay
the final block without contaminating the unmodified same-prefix reference cache.
"""
import math
import time
from collections import Counter

import torch

from .distribution import DistributionTrace


class ReadOnlyPast:
    def __init__(self, keys=None, values=None):
        self.keys, self.values = keys, values

    def update(self, keys, values, layer_idx, cache_kwargs=None):
        if self.keys is None:
            return keys, values
        return torch.cat((self.keys, keys), dim=-2), torch.cat((self.values, values), dim=-2)


def actual_kl(raw, adjusted):
    # Accumulate in float64; the deployed scores remain the actual float32
    # representation of the model's bfloat16 logits, with no later warpers.
    p = raw.double().log_softmax(-1)
    q = adjusted.double().log_softmax(-1)
    return max(0., float((q.exp() * (q-p)).sum()))


def match_nonlinear(raw, evaluate, budget=.003, tolerance=.00003, gain_cap=64., max_trials=24):
    """Bounded empirical bracket search, never assume a globally monotone ray.

    Always return the best ACTUALLY EVALUATED feasible candidate. Quantization,
    nonmonotonicity and inability to attain the tolerance are reported, not hidden.
    """
    best_scores, best_gain, best_kl = raw, 0., 0.
    tried = []
    upper = None
    lower = 0.
    gain = min(1./32, gain_cap)
    while len(tried) < max_trials:
        scores = evaluate(gain)
        value = actual_kl(raw, scores)
        if not math.isfinite(value):
            raise ValueError('Nonfinite actual-policy KL.')
        tried.append((gain, value))
        if value <= budget:
            if value > best_kl:
                best_scores, best_gain, best_kl = scores, gain, value
            if budget-value <= tolerance:
                break
            lower = gain
        else:
            upper = gain
        if upper is None:
            if gain >= gain_cap:
                break
            gain = min(gain*2, gain_cap)
        else:
            gain = (lower+upper)/2
            if upper-lower <= 1e-9:
                break
    ordered = sorted(tried)
    nonmonotone = any(b[1]+1e-6 < a[1] for a,b in zip(ordered, ordered[1:]))
    matched = budget-best_kl <= tolerance
    status = 'matched' if matched else ('gain_cap_below_budget' if upper is None else 'quantized_or_search_unmatched')
    return best_scores, {'gain':best_gain, 'actual_kl_float64':best_kl,
        'status':status, 'final_block_replays':len(tried), 'nonmonotonic_observed':nonmonotone,
        'trials':tried, 'budget':budget, 'tolerance':tolerance}


class LastBlockReference:
    def __init__(self, runtime, audit_cache=False):
        self.runtime = runtime
        self.block = runtime.model.model.layers[-1]
        self.captured = None
        self.audit_cache = audit_cache
        self.handle = self.block.register_forward_pre_hook(self._capture, with_kwargs=True)
        self.replays = 0

    def _capture(self, module, args, kwargs):
        cache = kwargs.get('past_key_values')
        index = self.block.self_attn.layer_idx
        keys = values = None
        if cache is not None and cache.get_seq_length(index) > 0:
            # DynamicCache concatenates into NEW tensors; these old tensor
            # references remain unchanged when the raw forward appends its token.
            keys, values = cache[index]
        replay_kwargs = dict(kwargs)
        replay_kwargs['past_key_values'] = ReadOnlyPast(keys, values)
        replay_kwargs['use_cache'] = False
        self.captured = {'hidden':args[0].detach(), 'kwargs':replay_kwargs,
                         'past':(keys,values),
                         'audit_copies':tuple(t.clone() for t in (keys,values) if t is not None) if self.audit_cache else None}

    def replay(self, gain=0., direction=None):
        x = self.captured['hidden']
        if gain:
            x = x.clone()
            x[:,-1,:] = (x[:,-1,:].float() + gain*direction).to(x.dtype)
        # Remove the capture hook only during replay; never let a trial overwrite
        # the snapshot or modify the full model's reference KV cache.
        self.handle.remove()
        try:
            out = self.block(x, **self.captured['kwargs'])
            h = self.runtime.model.model.norm(out[:,-1:,:])
            logits = self.runtime.head(h)[0,-1].float()
        finally:
            self.handle = self.block.register_forward_pre_hook(self._capture, with_kwargs=True)
        self.replays += 1
        if self.audit_cache:
            for actual,expected in zip((t for t in self.captured['past'] if t is not None),self.captured['audit_copies']):
                if not torch.equal(actual,expected):raise RuntimeError('Reference cache modified by replay.')
        return logits

    def direction(self, basis, mean):
        x = self.captured['hidden'][:,-1,:].float()
        correction = -((x-mean) @ basis) @ basis.T
        rms = correction.square().mean().sqrt()
        if not torch.isfinite(rms):raise ValueError('Nonfinite hidden correction.')
        return (correction/rms if rms>1e-12 else None), float(rms)

    def close(self):
        self.handle.remove()


def generate(runtime, prompt, *, basis=None, mean=None, max_new_tokens=4096, verify_reference=False):
    """One full-backbone reference forward/token; extra FINAL BLOCK trials logged.

    Only the current prediction-position hidden is intervened. The next token's
    raw reference retains UNMODIFIED KV states, conditional on the actually
    selected tokens. Thus every KL compares the original model and intervention
    at the SAME token prefix, rather than a reference polluted by past steering.
    """
    if any(p.requires_grad for p in runtime.model.parameters()):raise ValueError('Backbone must stay frozen.')
    ids=runtime.prompt_ids(prompt)
    tensor=torch.tensor([ids],device=runtime.device)
    cache=None; generated=[]; solvers=[]
    trace=DistributionTrace(top_k=10,snapshot_steps=(1,))
    reference=LastBlockReference(runtime,audit_cache=verify_reference) if basis is not None or verify_reference else None
    cuda=runtime.device.type=='cuda'
    if cuda:
        torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize()
    start=time.perf_counter(); replay_identity_checks=0
    try:
        with torch.inference_mode():
            for step in range(max_new_tokens):
                mask=torch.ones((1,len(ids)+step),device=runtime.device,dtype=torch.long)
                result=runtime.model(input_ids=tensor,attention_mask=mask,past_key_values=cache,
                                     use_cache=True,logits_to_keep=1)
                cache=result.past_key_values
                raw=result.logits[0,-1].float()
                if verify_reference and reference is not None:
                    repeated=reference.replay()
                    if not torch.equal(raw,repeated):
                        raise RuntimeError('ZERO_GAIN_REFERENCE_REPLAY_MISMATCH')
                    replay_identity_checks+=1
                adjusted=raw
                record={'gain':0.,'actual_kl_float64':0.,'status':'identity_control',
                        'final_block_replays':0,'nonmonotonic_observed':False,'trials':[]}
                if basis is not None:
                    direction,rms=reference.direction(basis,mean)
                    if direction is None:record['status']='constant_direction'
                    else:
                        adjusted,record=match_nonlinear(raw,lambda g:reference.replay(g,direction))
                    record['raw_hidden_correction_rms']=rms
                if record['actual_kl_float64']>.003+1e-12:raise RuntimeError('ACTUAL_KL_BUDGET_EXCEEDED')
                trace.observe(raw[None],adjusted[None])
                token=int(adjusted.argmax())
                generated.append(token);solvers.append(record)
                if token==runtime.tokenizer.eos_token_id:break
                tensor=torch.tensor([[token]],device=runtime.device)
        if cuda:torch.cuda.synchronize()
    finally:
        if reference is not None:reference.close()
    elapsed=time.perf_counter()-start
    replays=reference.replays if reference is not None else 0
    return {'token_ids':generated,'text':runtime.decode(generated),'new_tokens':len(generated),
        'hit_generation_cap':len(generated)==max_new_tokens and generated[-1]!=runtime.tokenizer.eos_token_id,
        'max_new_tokens':max_new_tokens,'seconds':elapsed,'backbone_forward_passes':len(generated),
        'additional_backbone_forward_passes_due_intervention':0,'additional_final_block_replays':replays,
        'zero_gain_reference_checks':replay_identity_checks,
        'peak_gpu_allocated_mib':torch.cuda.max_memory_allocated()/1024**2 if cuda else None,
        'solver_status_counts':dict(Counter(r['status'] for r in solvers)),
        'maximum_actual_kl_float64':max(r['actual_kl_float64'] for r in solvers),
        'same_prefix_raw_cache_unchanged':True,'hidden_intervention_position':'current prediction position only'},trace,solvers
