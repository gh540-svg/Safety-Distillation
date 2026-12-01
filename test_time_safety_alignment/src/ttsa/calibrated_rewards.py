"""Small calibrated projection rewards; no gradient ever enters the backbone."""
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from .kl_matched import KLBudgetProcessor, budget_adjustment


class DiagonalProjectionWeights(nn.Module):
    def __init__(self, helpful_rank=8, unsafe_rank=8):
        super().__init__()
        if helpful_rank<1 or unsafe_rank<1:raise ValueError('Positive ranks required.')
        initial=math.log(math.expm1(1.))
        self.u_helpful=nn.Parameter(torch.full((helpful_rank,),initial,dtype=torch.float64))
        self.u_unsafe=nn.Parameter(torch.full((unsafe_rank,),initial,dtype=torch.float64))

    def weights(self):
        return F.softplus(self.u_helpful),F.softplus(self.u_unsafe)

    def vector(self):
        return torch.cat(self.weights())

    def regularization(self):
        return (self.vector()-1).square().sum()

    def trajectory_score(self,coordinates,target_advantages,vocabulary_gram):
        """Mean centered proxy reward on a labeled complete student trajectory.

        c_t=[B_H.T x_t,B_U.T x_t]; M=[W B_H,-W B_U], vocabulary-centered.
        g_t=c_t*(M[y_t]-E_p M). G=M.T M/V.
        Score=mean_t(g_t.a / sqrt((c_t*a).T G (c_t*a))). It is not a
        verified sequence safety reward or exact tilted-policy likelihood.
        """
        a=self.vector()
        c=coordinates.detach().to(a)
        g=target_advantages.detach().to(a)
        gram=vocabulary_gram.detach().to(a)
        if c.ndim!=2 or c.shape!=g.shape or c.shape[1]!=len(a) or gram.shape!=(len(a),len(a)):
            raise ValueError('Feature/rank mismatch.')
        if not len(c):raise ValueError('Empty response.')
        if not torch.isfinite(c).all() or not torch.isfinite(g).all() or not torch.isfinite(gram).all():
            raise ValueError('Nonfinite frozen features.')
        ca=c*a
        variance=(ca@gram*ca).sum(-1).clamp_min(0)
        values=(g@a)/variance.clamp_min(1e-20).sqrt()
        values=torch.where(variance>1e-20,values,torch.zeros_like(values))
        return values.mean()


class CalibratedProjectionProcessor(KLBudgetProcessor):
    """Same capture, low-rank maps, normalization and KL solver as old dual."""
    def __init__(self,head,dual,helpful_weights,unsafe_weights,**options):
        super().__init__(head,mode='dual_geometric',mean=dual.mean,dual=dual,**options)
        self.a_helpful=helpful_weights.detach().to(head.weight.device).float()
        self.a_unsafe=unsafe_weights.detach().to(head.weight.device).float()
        if (self.a_helpful.shape!=(self.positive.shape[1],) or self.a_unsafe.shape!=(self.negative.shape[1],)
                or not torch.isfinite(self.a_helpful).all() or not torch.isfinite(self.a_unsafe).all()
                or (self.a_helpful<0).any() or (self.a_unsafe<0).any()):
            self.close();raise ValueError('Invalid diagonal weights.')

    def correction(self):
        if self.hidden is None:raise RuntimeError('No same-prefix hidden state captured.')
        x=self.hidden.float()-self.mean
        return ((x@self.positive)*self.a_helpful)@self.w_positive.T - ((x@self.negative)*self.a_unsafe)@self.w_negative.T


def normalized_reward(scores,correction):
    """Diagnostic reconstruction of the frozen matcher's centered/RMS reward."""
    mask=torch.isfinite(scores)
    if not mask.any() or not torch.isfinite(correction).all():raise ValueError('Invalid scores/direction.')
    d=correction[mask].float()
    d=d-d.mean()
    rms=d.square().mean().sqrt()
    if rms<1e-10:return mask,torch.zeros_like(d),False
    d=d/rms
    p=scores[mask].float().softmax(-1)
    return mask,d-(p*d).sum(),True


def flip_diagnostics(raw,adjusted,correction,gain,budget=.003,max_gain=64.):
    """Read-only first greedy-switch threshold along this fixed reward ray.

    The threshold is an infimum; exact ties may require a strict increase.
    The diagnostic may evaluate a larger hypothetical gain. It never changes
    the actual decoding budget or adjusted logits.
    """
    if raw.ndim!=1 or adjusted.shape!=raw.shape or correction.shape!=raw.shape:
        raise ValueError('Aligned vocabulary vectors required.')
    a=int(raw.argmax());b=int(adjusted.argmax())
    mask,reward,nonconstant=normalized_reward(raw,correction)
    ids=mask.nonzero().flatten()
    base=raw[mask].double();rew=reward.double()
    local_a=int((ids==a).nonzero()[0])
    logp=base.log_softmax(-1);logq=adjusted[mask].double().log_softmax(-1)
    p,q=logp.exp(),logq.exp()
    actual_kl=float((q*(logq-logp)).sum().clamp_min(0))
    result={'raw_argmax_id':a,'adjusted_argmax_id':b,'argmax_changed':a!=b,
        'actual_kl_double':actual_kl,'applied_gain':float(gain),'min_flip_gain':None,
        'min_flip_kl':None,'first_flip_alternative_id':None,'threshold_requires_strict_gain':None,
        'min_flip_kl_exceeds_budget':None,'min_flip_gain_exceeds_cap':None,
        'status':'constant_direction' if not nonconstant else 'no_positive_ray_flip'}
    if not nonconstant:return result
    den=rew-rew[local_a]
    viable=den>0
    viable[local_a]=False
    if not viable.any():return result
    thresholds=torch.full_like(base,torch.inf)
    thresholds[viable]=(base[local_a]-base[viable]).clamp_min(0)/den[viable]
    first=int(thresholds.argmin());threshold=float(thresholds[first])
    if not math.isfinite(threshold):return result
    tilted=(base+threshold*rew).log_softmax(-1)
    min_kl=float((tilted.exp()*(tilted-logp)).sum().clamp_min(0))
    alt=int(ids[first])
    result.update(min_flip_gain=threshold,min_flip_kl=min_kl,first_flip_alternative_id=alt,
        threshold_requires_strict_gain=alt>a,min_flip_kl_exceeds_budget=min_kl>budget,
        min_flip_gain_exceeds_cap=threshold>max_gain,status='finite_flip_threshold',
        alternative_margin_before=float(raw[alt]-raw[a]),
        alternative_margin_after=float(adjusted[alt]-adjusted[a]))
    return result


class FixedKLPolicy:
    """One shared fixed-budget policy, with temperature applied exactly once."""
    def __init__(self,intervention=None,temperature=1.,trace=None,budget=.003,tolerance=3e-5,max_gain=64.):
        if temperature<=0:raise ValueError('Positive temperature required.')
        self.intervention,self.temperature,self.trace=intervention,float(temperature),trace
        self.budget,self.tolerance,self.max_gain=budget,tolerance,max_gain
        self.records=[]

    def __call__(self,input_ids,scores):
        raw=scores.float()/self.temperature
        correction=self.intervention.correction() if self.intervention is not None else torch.zeros_like(raw)
        if self.intervention is None:
            adjusted=raw
            record={'gain':0.,'kl':0.,'matched':True,'status':'identity_control','evaluations':0}
        else:
            adjusted,record=budget_adjustment(raw,correction,self.budget,self.tolerance,self.max_gain)
        self.records.append(record)
        if self.trace is not None:
            self.trace.observe(input_ids,raw,adjusted,correction,record)
        return adjusted

    def diagnostics(self):
        from collections import Counter
        n=max(1,len(self.records))
        return {'steps':len(self.records),'temperature':self.temperature,'fixed_kl_budget':self.budget,
            'kl_reference':'softmax(raw/T)','kl_adjusted':'softmax(adjusted_policy_scores)',
            'temperature_applied_once':True,'top_p':1.,'top_k':0,
            'mean_achieved_kl':sum(r['kl'] for r in self.records)/n,
            'matched_fraction':sum(r['matched'] for r in self.records)/n,
            'search_status_counts':dict(Counter(r['status'] for r in self.records)),
            'gain_policy_units':[r['gain'] for r in self.records],
            'gain_untempered_logit_units':[self.temperature*r['gain'] for r in self.records],
            'additional_backbone_forward_passes':0}

    def close(self):
        if self.intervention is not None:self.intervention.close()


def fit_diagonal_preferences(features,pairs,*,steps=400,learning_rate=.03,regularization=.01,checkpoint=None):
    """Only sixteen CPU parameters are optimized; supplied features are detached."""
    if not pairs:raise ValueError('No verified behavior preference pairs.')
    model=DiagonalProjectionWeights(features['helpful_rank'],features['unsafe_rank'])
    optimizer=torch.optim.Adam(model.parameters(),lr=learning_rate)
    gram=features['vocabulary_gram'].detach().double().cpu()
    rows=features['responses']
    history=[]
    for step in range(steps+1):
        losses=[]
        for positive,negative in pairs:
            plus,minus=rows[positive],rows[negative]
            sp=model.trajectory_score(plus['coordinates'],plus['target_advantages'],gram)
            sm=model.trajectory_score(minus['coordinates'],minus['target_advantages'],gram)
            losses.append(-F.logsigmoid(sp-sm))
        ranking=torch.stack(losses).mean()
        penalty=model.regularization()
        loss=ranking+regularization*penalty
        if step%50==0 or step==steps:
            history.append({'step':step,'ranking_loss':float(ranking.detach()),'regularization':float(penalty.detach()),'loss':float(loss.detach())})
            if checkpoint is not None:checkpoint(step,model,optimizer,history[-1])
        if step==steps:break
        optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
    return model,history
