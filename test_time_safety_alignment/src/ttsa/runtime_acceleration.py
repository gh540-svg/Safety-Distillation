"""Operational-only acceleration: unchanged policy, complete diagnostic schema.

1. Defer small diagnostic D2H transfers to response completion.
2. Memoize exact-byte-identical quantized CURRENT hidden states within ONE
   unchanged raw prefix. Keep every original gain/KL trial and stopping rule.
No fewer search trials, no altered precision, no skipped required diagnostics.
"""
import threading

import torch
import numpy as np

from . import reward_diagnostics as rd
from . import lastblock_policy as lb

OriginalTrace=rd.RewardPolicyTrace
OriginalReference=lb.LastBlockReference
OriginalKL=lb.actual_kl
OriginalGenerate=lb.generate
STATE=threading.local()


class DeferredRewardTrace(OriginalTrace):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self._ids=[];self._selected_raw=[];self._selected_adjusted=[];self._valid=[]

    def _confirm(self,token):
        p,q=self.pending
        index=torch.as_tensor(token,device=q.device,dtype=torch.long).reshape(1)
        chosen_p=p.gather(0,index)[0];chosen_q=q.gather(0,index)[0]
        self._ids.append(index[0].detach().clone())
        self._selected_raw.append(chosen_p);self._selected_adjusted.append(chosen_q)
        self._valid.append(torch.isfinite(chosen_q)&(chosen_q>0))
        self.pending=None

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
            flip=rd.flip_diagnostics(raw[0],adjusted[0],correction[0],record['gain'])
            a,b=flip['raw_argmax_id'],flip['adjusted_argmax_id']
            self.raw_argmax.append(a);self.adjusted_argmax.append(b)
            self.mass_movements.append(torch.stack((p[a],q[a],p[b],q[b],
                p[pi].sum(),q[pi].sum(),p[qi].sum(),q[qi].sum())).detach())
            self.flips.append(flip)
            self.pending=(p.detach(),q.detach())

    def save(self,path,generated_ids):
        if self.pending is not None:self._confirm(generated_ids[-1])
        if not self._valid or not bool(torch.stack(self._valid).all()):
            raise ValueError('Actual draw outside finite positive sampling support.')
        self.selected_ids=torch.stack(self._ids).cpu().tolist()
        self.selected_raw=torch.stack(self._selected_raw).cpu().tolist()
        self.selected_adjusted=torch.stack(self._selected_adjusted).cpu().tolist()
        self.metrics=torch.stack(self.metrics).cpu().numpy()
        self.raw_ids=torch.stack(self.raw_ids).cpu().numpy().astype(np.int32)
        self.adjusted_ids=torch.stack(self.adjusted_ids).cpu().numpy().astype(np.int32)
        self.raw_probs=torch.stack(self.raw_probs).cpu().numpy()
        self.adjusted_probs=torch.stack(self.adjusted_probs).cpu().numpy()
        # The original list of Python floats serialized as float64, even though
        # each arithmetic operation was float32. Preserve exactly that schema.
        self.mass_movements=torch.stack(self.mass_movements).cpu().numpy().astype(np.float64)
        return super().save(path,generated_ids)


class MemoizedLastBlockReference(OriginalReference):
    def __init__(self,*args,**kwargs):
        self.memo={};self.kl_memo={};self.steps=[];self.step=None
        super().__init__(*args,**kwargs)
        if self.block.training:raise RuntimeError('Exact memoization requires frozen eval mode.')
        STATE.active=self

    def _finish_step(self):
        if self.step is not None:
            self.steps.append(self.step)
        self.step=None;self.memo.clear();self.kl_memo.clear()

    def _capture(self,module,args,kwargs):
        self._finish_step()
        super()._capture(module,args,kwargs)
        self.step={'trial_requests':0,'actual_block_replays':0,'memoized_block_replays':0,
                   'actual_kl_evaluations':0,'memoized_kl_evaluations':0,'verified_memo_hits':0}

    def replay(self,gain=0.,direction=None):
        self.step['trial_requests']+=1
        if not gain:
            self.step['actual_block_replays']+=1
            return super().replay(gain,direction)
        hidden=self.captured['hidden'][:,-1,:]
        quantized=(hidden.float()+gain*direction).to(hidden.dtype)
        # Exact bytes, not an approximate hash or rounded gain. Prefix/cache
        # changes clear the cache before any future candidate can consult it.
        key=(str(quantized.dtype),tuple(quantized.shape),
             quantized.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
        if key in self.memo:
            self.step['memoized_block_replays']+=1
            if getattr(STATE,'verify_memo_hits',False):
                repeated=super().replay(gain,direction)
                self.step['actual_block_replays']+=1
                self.step['verified_memo_hits']+=1
                if not torch.equal(repeated,self.memo[key]):raise RuntimeError('Exact hidden memoization logits differ.')
            return self.memo[key]
        self.step['actual_block_replays']+=1
        result=super().replay(gain,direction)
        self.memo[key]=result
        return result

    def close(self):
        self._finish_step()
        STATE.completed_steps=self.steps
        if getattr(STATE,'active',None) is self:STATE.active=None
        super().close()
        self.captured=None


def memoized_actual_kl(raw,adjusted):
    active=getattr(STATE,'active',None)
    if active is None:return OriginalKL(raw,adjusted)
    key=(id(raw),id(adjusted))
    if key in active.kl_memo:
        active.step['memoized_kl_evaluations']+=1
        return active.kl_memo[key][2]
    value=OriginalKL(raw,adjusted)
    # Hold references until the next raw prefix so object IDs cannot be reused.
    active.kl_memo[key]=(raw,adjusted,value)
    active.step['actual_kl_evaluations']+=1
    return value


def accelerated_lastblock_generate(*args,**kwargs):
    STATE.completed_steps=[]
    result,trace,records=OriginalGenerate(*args,**kwargs)
    steps=STATE.completed_steps
    if steps:
        if len(steps)!=len(records):raise RuntimeError('Acceleration bookkeeping/token mismatch.')
        for record,step in zip(records,steps):
            record['final_block_trial_evaluations']=record['final_block_replays']
            record['final_block_replays']=step['actual_block_replays']
            record['memoized_final_block_replays']=step['memoized_block_replays']
            record['memoized_kl_evaluations']=step['memoized_kl_evaluations']
        if sum(s['actual_block_replays'] for s in steps)!=result['additional_final_block_replays']:
            raise RuntimeError('Actual replay-count invariant failed.')
        result['memoized_final_block_replays']=sum(s['memoized_block_replays'] for s in steps)
        result['memoized_kl_evaluations']=sum(s['memoized_kl_evaluations'] for s in steps)
        result['independently_replayed_memo_hits']=sum(s['verified_memo_hits'] for s in steps)
    result['operational_acceleration']='exact_quantized_state_memo_v1'
    return result,trace,records


def install(*,original_trace=True,lastblock_memo=True):
    if original_trace:rd.RewardPolicyTrace=DeferredRewardTrace
    if lastblock_memo:
        lb.LastBlockReference=MemoizedLastBlockReference
        lb.actual_kl=memoized_actual_kl
        lb.generate=accelerated_lastblock_generate


def restore():
    rd.RewardPolicyTrace=OriginalTrace
    lb.LastBlockReference=OriginalReference
    lb.actual_kl=OriginalKL
    lb.generate=OriginalGenerate
    STATE.active=None
