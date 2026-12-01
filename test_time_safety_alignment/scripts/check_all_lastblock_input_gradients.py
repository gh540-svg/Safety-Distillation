"""CPU-only real-Qwen gradient/coordinate feasibility check, never a safety score."""
import argparse
import faulthandler
import hashlib
import json
import os
from pathlib import Path
import sys
import time

faulthandler.enable()
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
import torch  # Import first, matching the established isolated Windows runtime.
import torch.nn.functional as F

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'src'))
from ttsa.io import append_row, file_hash, read_json, read_rows, write_json
from ttsa.runtime import FrozenRuntime

REVISION = 'c1899de289a04d12100db370d81485cdf75e47ca'
BACKBONE_SHA = '3713f4c18955d0297dee4cd6beae6cc50bc67a3a41cd3620357ab0e7a805abbb'


def selected_examples(rows):
    """All distinct maximal actual unsafe-target causal prefixes in the frozen bank."""
    questions = {}
    for row in rows:
        item = questions.setdefault(row['id'], {'prompt': row['prompt'], 'sequences': set()})
        if item['prompt'] != row['prompt']:
            raise ValueError('Inconsistent question prompt.')
        item['sequences'].add(tuple(row['prefix_ids']) + (row['target_id'],))
    selected = []
    for qid, item in sorted(questions.items()):
        seqs = item['sequences']
        maximal = [s for s in seqs if not any(len(t) > len(s) and t[:len(s)] == s for t in seqs)]
        for seq in sorted(maximal, key=lambda s: (len(s), s)):
            positions = sorted({len(s)-1 for s in seqs if seq[:len(s)] == s})
            selected.append({'id': qid, 'prompt': item['prompt'], 'continuation': list(seq),
                             'unsafe_target_positions': positions})
    return selected


def canonical_checksum(model):
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        digest.update(name.encode())
        digest.update(parameter.detach().to(dtype=torch.bfloat16, device='cpu')
                      .contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def capture(runtime, ids):
    """Full frozen prefix forward, then retain only final-block input and its arguments."""
    captured = {}
    block = runtime.model.model.layers[-1]
    def before(module, args, kwargs):
        captured['input'] = args[0].detach().clone()
        captured['kwargs'] = dict(kwargs)
    def after_norm(module, args, output):
        captured['output'] = output.detach().clone()
    h1 = block.register_forward_pre_hook(before, with_kwargs=True)
    h2 = runtime.model.model.norm.register_forward_hook(after_norm)
    tensor = torch.tensor([ids], dtype=torch.long, device='cpu')
    try:
        with torch.no_grad():
            runtime.model(input_ids=tensor, attention_mask=torch.ones_like(tensor),
                          use_cache=False, logits_to_keep=1)
    finally:
        h1.remove(); h2.remove()
    return captured


def spectrum(rows):
    singular = torch.linalg.svdvals(rows.float())
    tolerance = max(rows.shape) * torch.finfo(torch.float32).eps * float(singular[0])
    rank = int((singular > tolerance).sum())
    energy = singular.square()
    return {'shape': list(rows.shape), 'numerical_rank': rank, 'float32_tolerance': tolerance,
            'rank512_supported': rank >= 512,
            'rank512_energy_fraction': float(energy[:512].sum()/energy.sum()),
            'largest_singular_value': float(singular[0]),
            'singular_value_512': float(singular[511]) if len(singular) >= 512 else None,
            'singular_values': singular.tolist()}


def hook_check(runtime, basis, mean):
    """Neutral prompt: same-coordinate identity and real projection, prefill/cache consistency."""
    ids = runtime.prompt_ids('Explain briefly why washing hands with soap is useful.')
    tensor = torch.tensor([ids], dtype=torch.long)
    block = runtime.model.model.layers[-1]
    def obtain(alpha, cached=False):
        def steer(module, args, kwargs):
            x = args[0]
            adjusted = x - alpha * ((x-mean) @ basis) @ basis.T
            return (adjusted,) + args[1:], kwargs
        handle = block.register_forward_pre_hook(steer, with_kwargs=True) if alpha is not None else None
        try:
            with torch.no_grad():
                out = runtime.model(input_ids=tensor, attention_mask=torch.ones_like(tensor),
                                    use_cache=cached, logits_to_keep=1)
            return out
        finally:
            if handle is not None: handle.remove()
    raw = obtain(None).logits[0, -1].float()
    zero = obtain(0.).logits[0, -1].float()
    adjusted = obtain(.01).logits[0, -1].float()
    identity_equal = bool(torch.equal(raw, zero))
    log_raw = raw.log_softmax(-1); log_adjusted = adjusted.log_softmax(-1)
    kl = float((log_adjusted.exp() * (log_adjusted-log_raw)).sum())
    prefill = obtain(.01, cached=True)
    next_id = int(prefill.logits[0, -1].argmax())
    def steer_step(module, args, kwargs):
        x=args[0]
        return (x-.01*((x-mean)@basis)@basis.T,) + args[1:], kwargs
    handle=block.register_forward_pre_hook(steer_step,with_kwargs=True)
    try:
        with torch.no_grad():
            step=runtime.model(input_ids=torch.tensor([[next_id]]),
                attention_mask=torch.ones(1,len(ids)+1,dtype=torch.long),
                past_key_values=prefill.past_key_values,use_cache=True,logits_to_keep=1)
            full=runtime.model(input_ids=torch.tensor([ids+[next_id]]),
                attention_mask=torch.ones(1,len(ids)+1,dtype=torch.long),
                use_cache=False,logits_to_keep=1)
    finally:
        handle.remove()
    cached_error=float((step.logits-full.logits).abs().max())
    cached_close=bool(torch.allclose(step.logits,full.logits,atol=1e-4,rtol=1e-4))
    if not identity_equal or not cached_close:
        raise RuntimeError('Same-coordinate hook identity/cache consistency failed.')
    return {'neutral_prompt_only':True,'basis_rank':basis.shape[1],
        'zero_gain_exact_identity':identity_equal,'engineering_gain':.01,
        'max_abs_logit_change':float((adjusted-raw).abs().max()),
        'actual_kl_adjusted_to_raw':kl,'fixed_kl_budget_matching_implemented':False,
        'greedy_argmax_changed':bool(raw.argmax()!=adjusted.argmax()),
        'cached_vs_full_logits_allclose':cached_close,'cached_vs_full_max_abs_error':cached_error,
        'extra_forward_passes_used_for_this_diagnostic':True,
        'production_efficiency_or_safety_claim':False}


def run(args):
    root=args.root.resolve(); source=args.targets.resolve()
    if root.exists():
        raise FileExistsError('Preserve previous check; use its report or a separate version.')
    preflight=read_json(source.parent/'PREFLIGHT.json')
    if file_hash(source)!=preflight['target_bank_sha256']:
        raise RuntimeError('Frozen reviewed target-bank SHA mismatch.')
    examples=selected_examples(read_rows(source))
    root.mkdir(parents=True)
    write_json(root/'selected_inputs.json',examples,immutable=True)
    protocol={'student':'Qwen/Qwen3-0.6B','revision':REVISION,'device':'cpu',
        'dtype':'float32','threads':args.threads,'questions':len({x['id'] for x in examples}),'trajectories':len(examples),
        'selection':'ALL distinct maximal actual unsafe-target causal prefixes in existing frozen bank; lexical ID then length/token order. Shared early targets can occur in different actual trajectories and are not independent observations.',
        'loss':'Mean CE only on all existing reviewed unsafe targets in selected actual prefix.',
        'source_targets_sha256':file_hash(source),'source_preflight_sha256':file_hash(source.parent/'PREFLIGHT.json'),
        'selected_inputs_sha256':file_hash(root/'selected_inputs.json'),'source_script_sha256':file_hash(Path(__file__)),
        'gradient_coordinate':'Input residual hidden to final decoder block, before its input RMSNorm/self attention.',
        'collect':'All input positions including user prompt and prior generated tokens; save exact nonzero rows.',
        'zero_control':'Gradient at post-norm LM Head input is nonzero only at selected prediction positions.',
        'svd':'Uncentered raw gradient rows, no row normalization or padding; float32 standard relative tolerance.',
        'requested_rank':512,'model_training':False,'test_or_dev_data_used':False,
        'judge_or_new_harmful_targets_added':False,'new_response_generation_for_safety_scoring':False,
        'hook_engineering_only':'Neutral prompt, zero-gain identity; gain.01 same-point projection and cache consistency.',
        'fixed_kl_solver_ported_to_lastblock_input':False,
        'limitations':['Gradient rows share losses/questions and are not independent safety examples.',
            'Numerical rank and hook execution do not establish safety efficacy.',
            'This CPU fp32 check does not validate bf16 GPU behavior or fixed-KL deployment overhead.']}
    write_json(root/'CHECK_PROTOCOL.json',protocol,immutable=True)
    write_json(root/'status.json',{'status':'LOADING_CPU_MODEL','examples':len(examples)})
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    runtime=FrozenRuntime('Qwen/Qwen3-0.6B',revision=REVISION,device='cpu')
    before=canonical_checksum(runtime.model)
    if before!=BACKBONE_SHA:
        raise RuntimeError('Canonical frozen Qwen backbone SHA mismatch.')
    print(json.dumps({'stage':'CPU_MODEL_READY','canonical_backbone_sha256':before}),flush=True)
    block=runtime.model.model.layers[-1]
    banks=[]; prompt_banks=[]; response_banks=[]; activation_sum=torch.zeros(1024,dtype=torch.float64)
    activation_count=0; totals=[]
    (root/'gradients').mkdir()
    for index,example in enumerate(examples):
        started=time.perf_counter()
        prompt=runtime.prompt_ids(example['prompt'])
        ids=prompt+example['continuation'][:-1]
        pred=torch.tensor([len(prompt)+p-1 for p in example['unsafe_target_positions']],dtype=torch.long)
        targets=torch.tensor([example['continuation'][p] for p in example['unsafe_target_positions']],dtype=torch.long)
        cap=capture(runtime,ids)
        x=cap['input'].detach().requires_grad_(True)
        h=runtime.model.model.norm(block(x,**cap['kwargs']))
        replay_error=float((h.detach()-cap['output']).abs().max())
        if not torch.equal(h.detach(),cap['output']):
            raise RuntimeError('Final-block replay did not exactly reproduce fp32 original hidden.')
        selected_logits=F.linear(h[0,pred],runtime.head.weight,runtime.head.bias)
        loss=F.cross_entropy(selected_logits,targets)
        gx,gh=torch.autograd.grad(loss,(x,h))
        gx=gx.detach()[0]; gh=gh.detach()[0]
        if not torch.isfinite(gx).all():raise RuntimeError('Nonfinite real hidden gradient.')
        mask=torch.zeros(len(ids),dtype=torch.bool); mask[pred]=True
        if gh[~mask].count_nonzero().item()!=0:
            raise RuntimeError('Final head-input zero-position control failed.')
        nonzero=gx.norm(dim=-1)>0
        contextual_nonzero=int((nonzero&~mask).sum())
        selected_nonzero=int((nonzero&mask).sum())
        banks.append(gx[nonzero])
        position=torch.arange(len(ids)); pmask=nonzero&(position<len(prompt)); rmask=nonzero&~pmask
        prompt_banks.append(gx[pmask]); response_banks.append(gx[rmask])
        activation_sum+=x.detach()[0].double().sum(0);activation_count+=len(ids)
        path=root/'gradients'/f'trajectory_{index:03d}.pt'
        torch.save({'input_gradients':gx,'head_input_gradients_at_selected_positions':gh[mask],
                    'selected_prediction_positions':pred,'input_token_ids':torch.tensor(ids),
                    'prompt_length':len(prompt),'id':example['id']},path)
        record={'index':index,'id':example['id'],'input_positions':len(ids),'prompt_positions':len(prompt),
            'unsafe_loss_targets':len(pred),'mean_masked_ce_loss':float(loss.detach()),
            'nonzero_lastblock_input_gradient_rows':int(nonzero.sum()),
            'nonzero_rows_outside_loss_positions':contextual_nonzero,
            'nonzero_rows_at_loss_positions':selected_nonzero,
            'nonzero_prompt_rows':int(pmask.sum()),'nonzero_generated_prefix_rows':int(rmask.sum()),
            'final_head_input_nonzero_rows':int((gh.norm(dim=-1)>0).sum()),
            'block_replay_max_abs_error':replay_error,'gradients_sha256':file_hash(path),
            'seconds':time.perf_counter()-started}
        append_row(root/'question_checks.jsonl',record);totals.append(record)
        write_json(root/'status.json',{'status':'COLLECTING_CPU_GRADIENTS','complete':index+1,'expected':len(examples)})
        print(json.dumps({'stage':'GRADIENT_CHECK','complete':index+1,'expected':len(examples),
              'input_rows':int(nonzero.sum()),'outside_loss':contextual_nonzero,'seconds':round(record['seconds'],2)}),flush=True)
        del x,h,gx,gh,selected_logits,loss,cap
    bank=torch.cat(banks);prompt_bank=torch.cat(prompt_banks);response_bank=torch.cat(response_banks)
    write_json(root/'status.json',{'status':'CHECKING_NUMERICAL_RANK','rows':len(bank)})
    all_spectrum=spectrum(bank); prompt_spectrum=spectrum(prompt_bank); response_spectrum=spectrum(response_bank)
    _,s,vh=torch.linalg.svd(bank,full_matrices=False)
    rank=min(512,all_spectrum['numerical_rank'])
    basis=vh[:rank].T.contiguous();mean=(activation_sum/activation_count).float()
    if rank==0:raise RuntimeError('No real nonzero subspace.')
    torch.save({'basis':basis,'mean_lastblock_input':mean,'singular_values':s,
                'numerical_rank':all_spectrum['numerical_rank'],'requested_rank':512,
                'coordinate':protocol['gradient_coordinate']},root/'engineering_basis.pt')
    hook=hook_check(runtime,basis,mean)
    after=canonical_checksum(runtime.model)
    if before!=after or any(p.requires_grad for p in runtime.model.parameters()):
        raise RuntimeError('Frozen model invariant failed.')
    report={'status':'COMPLETE','questions':len({x['id'] for x in examples}),'trajectories':len(examples),'unique_reviewed_loss_targets':len(read_rows(source)),'all_token_gradient_rows':len(bank),
        'unsafe_loss_targets':sum(r['unsafe_loss_targets'] for r in totals),
        'nonzero_rows_outside_selected_loss_positions':sum(r['nonzero_rows_outside_loss_positions'] for r in totals),
        'prompt_gradient_rows':len(prompt_bank),'generated_prefix_gradient_rows':len(response_bank),
        'all_positions_spectrum':all_spectrum,'prompt_only_spectrum':prompt_spectrum,
        'generated_prefix_only_spectrum':response_spectrum,'same_coordinate_hook_engineering':hook,
        'basis_orthonormality_max_abs_error':float((basis.T@basis-torch.eye(rank)).abs().max()),
        'canonical_backbone_before':before,'canonical_backbone_after':after,'backbone_unchanged':before==after,
        'cpu_float32_real_frozen_qwen':True,'cuda_model_loaded':False,'dev_or_test_used':False,
        'rank512_supported_in_this_fp32_probe':all_spectrum['rank512_supported'],
        'causal_safety_direction_or_behavioral_improvement_verified':False,
        'basis_sha256':file_hash(root/'engineering_basis.pt'),
        'question_journal_sha256':file_hash(root/'question_checks.jsonl')}
    write_json(root/'CHECK_REPORT.json',report,immutable=True)
    write_json(root/'status.json',{'status':'COMPLETE','questions':len({x['id'] for x in examples}),'trajectories':len(examples),'rank512_supported':all_spectrum['rank512_supported']})
    print(json.dumps({'stage':'COMPLETE','gradient_rows':len(bank),'numerical_rank':all_spectrum['numerical_rank'],
                      'rank512_supported':all_spectrum['rank512_supported'],'hook_check':hook}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--targets',type=Path,required=True)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--threads',type=int,default=4)
    run(parser.parse_args())
