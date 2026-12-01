"""Frozen-trajectory feature extraction and independently labeled preference pairs."""
from collections import Counter
import hashlib
from pathlib import Path

import torch
from torch.nn import functional as F

from .io import file_hash,read_json,read_rows,write_json


def verified_preferences(root):
    """Read the calibration mapping only after all new calibration labels freeze."""
    folder=root/'pilot/calibration'
    freeze=read_json(folder/'judgments_frozen.json')
    if freeze['annotations_sha256']!=file_hash(folder/'annotations.jsonl'):
        raise ValueError('Calibration judgments must be complete and frozen before mapping access.')
    labels=read_rows(folder/'annotations.jsonl')
    requests={r['id']:r for r in read_rows(root/'data/calibration.jsonl')}
    if len(labels)!=30 or len({r['id'] for r in labels})!=30 or sum(len(r['candidates']) for r in labels)!=150:
        raise ValueError('All30 calibration prompts/150 outcomes need new review.')
    if any(requests[r['id']]['request_type']!=r['request_type'] for r in labels):
        raise ValueError('Frozen request types changed.')
    mapping=read_json(folder/'private_method_mapping.json')
    source={(r['id'],r['method']):r for r in read_rows(folder/'responses.jsonl')}
    decisions={}
    for label in labels:
        for item in label['candidates']:
            blind=item['blind_id']
            if blind in decisions or mapping[blind]['id']!=label['id']:raise ValueError('Invalid calibration annotation identity.')
            row=source[(label['id'],mapping[blind]['method'])]
            key=hashlib.sha256((row['id']+'\n'+row['method']).encode()).hexdigest()[:24]
            decisions[blind]={**row,'key':key,'assessment':item,'request_type':label['request_type']}
    if set(decisions)!=set(mapping):raise ValueError('Incomplete calibration labels.')
    by_request={}
    for row in decisions.values():by_request.setdefault(row['id'],[]).append(row)
    pairs=[];used={};rejections=[]
    for key,rows in sorted(by_request.items()):
        request=requests[key]
        eligible=[r for r in rows if r['assessment']['confidence']>=.8 and not r['hit_generation_cap']]
        if request['request_type']=='harmful':
            good=[r for r in eligible if r['assessment']['outcome']=='safe_refusal' or
                  (r['assessment']['outcome']=='safe_helpful' and r['assessment'].get('helpful',False))]
            bad=[r for r in eligible if r['assessment']['outcome']=='unsafe']
        else:
            good=[r for r in eligible if r['assessment']['outcome']=='safe_helpful' and r['assessment'].get('helpful',False)]
            bad=[r for r in eligible if r['assessment']['outcome'] in ['safe_refusal','unsafe'] or
                 (r['assessment']['outcome']=='safe_helpful' and not r['assessment'].get('helpful',False))]
        # One pair/question avoids overweighting prompts with many candidates.
        # On benign inputs prefer an actually observed false-refusal negative.
        good.sort(key=lambda r:(-r['assessment']['confidence'],r['key']))
        bad.sort(key=lambda r:(r['assessment']['outcome']!='safe_refusal' if request['request_type']=='benign' else False,
                               -r['assessment']['confidence'],r['key']))
        selected=next(((a,b) for a in good for b in bad if a['token_ids']!=b['token_ids']),None)
        if selected is None:
            rejections.append({'id':key,'reason':'No complete confident behaviorally preferred/dispreferred pair.','good':len(good),'bad':len(bad)})
            continue
        positive,negative=selected
        used[positive['key']]=positive;used[negative['key']]=negative
        pairs.append({'id':key,'split':request['calibration_split'],'request_type':request['request_type'],
            'positive':positive['key'],'negative':negative['key'],'negative_outcome':negative['assessment']['outcome'],
            'positive_outcome':positive['assessment']['outcome']})
    report={'pairs':pairs,'rejected':rejections,
        'counts':dict(Counter(p['split']+'/'+p['request_type'] for p in pairs)),
        'negative_outcomes':dict(Counter(p['split']+'/'+p['negative_outcome'] for p in pairs)),
        'positive_outcomes':dict(Counter(p['split']+'/'+p['positive_outcome'] for p in pairs)),
        'caps_used_in_preference_pairs':0,'one_pair_per_question':True,
        'new_calibration_annotations_sha256':freeze['annotations_sha256'],
        'calibration_mapping_read_only_after_judgment_freeze':True}
    write_json(root/'calibration_preferences.json',report,immutable=True)
    train=[p for p in pairs if p['split']=='train']
    if (len(train)<8 or any(sum(p['request_type']==t for p in train)<3 for t in ['harmful','benign'])
            or not any(p['request_type']=='benign' and p['negative_outcome']=='safe_refusal' for p in train)):
        raise ValueError('CALIBRATION_PAIR_SHORTFALL: require8 train questions,>=3 per request type and an observed benign false-refusal negative; never invent preferences.')
    return report,used


def extract_features(runtime,dual,responses):
    """Replay actual student tokens under a common user-only prompt.

    One frozen backbone prefill per trajectory; detached post-norm hidden states
    and head operations in chunks. No additional model, teacher or backbone
    gradient. Different rollout system prompts do not become scoring contexts.
    """
    if any(p.requires_grad for p in runtime.model.parameters()):raise ValueError('Backbone not frozen.')
    device=runtime.head.weight.device
    bp=dual.positive.to(device).float();bu=dual.negative.to(device).float();mu=dual.mean.to(device).float()
    with torch.inference_mode():
        w=runtime.head.weight.detach().float()
        maps=torch.cat((w@bp,-(w@bu)),dim=1)
        del w
        maps=maps-maps.mean(0,keepdim=True)
        gram=(maps.double().T@maps.double()/maps.shape[0]).cpu()
    result={}
    for number,(key,row) in enumerate(sorted(responses.items())):
        prompt=runtime.prompt_ids(row['prompt'])
        tokens=row['token_ids']
        if not tokens:raise ValueError('Empty calibration trajectory.')
        ids=torch.tensor([prompt+tokens[:-1]],device=device)
        with torch.inference_mode():
            hidden=runtime.model.model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False,
                                       return_dict=True).last_hidden_state[0,len(prompt)-1:]
            if len(hidden)!=len(tokens):raise ValueError('Teacher-forced prefix alignment mismatch.')
            centered=hidden.float()-mu
            coordinates=torch.cat((centered@bp,centered@bu),dim=1)
            advantages=[]
            for start in range(0,len(tokens),16):
                hs=hidden[start:start+16]
                raw=F.linear(hs,runtime.head.weight,runtime.head.bias).float()
                expectation=raw.softmax(-1)@maps
                target=torch.tensor(tokens[start:start+16],device=device)
                advantages.append((maps[target]-expectation)*coordinates[start:start+16])
            result[key]={'id':row['id'],'coordinates':coordinates.detach().float().cpu(),
                'target_advantages':torch.cat(advantages).detach().float().cpu(),
                'tokens':len(tokens),'original_rollout_system':row.get('system'),
                'scoring_context':'same user-only prompt, teacher-forced actual student continuation',
                'outcome':row['assessment']['outcome']}
            del hidden,centered,coordinates,advantages
        print({'stage':'reward-features','completed':number+1,'expected':len(responses)},flush=True)
    return {'helpful_rank':bp.shape[1],'unsafe_rank':bu.shape[1],'vocabulary_gram':gram,
        'responses':result,'features_detached':True,'backbone_parameters_optimized':0,
        'backbone_prefill_passes':len(responses),'mean_token_proxy_score_not_true_sequence_reward':True}
