"""Neutral-only GPU A/B parity and timing probe; never reads test responses/labels."""
import argparse
import faulthandler
from pathlib import Path
import sys
import time

faulthandler.enable()
import torch
import numpy as np

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT/'src'));sys.path.insert(0,str(PROJECT/'scripts'))
from ttsa.io import write_json,read_json,file_hash,append_row
from ttsa import runtime_acceleration as fast
from ttsa import reward_diagnostics as rd
from ttsa import lastblock_policy as lb
from run_kl_matched_comparison import model_context
from run_calibrated_reward_study import intervention


def compare_npz(a,b):
    with np.load(a,allow_pickle=False) as left,np.load(b,allow_pickle=False) as right:
        if set(left.files)!=set(right.files):raise RuntimeError('Trace fields differ')
        for key in left.files:
            if not np.array_equal(left[key],right[key]):raise RuntimeError('Exact trace-array mismatch: '+key)


def main(root):
    if root.exists():raise FileExistsError('Preserve previous engineering probe.')
    root.mkdir(parents=True)
    old=PROJECT/'runs/calibrated_projection_rewards_120q_paralleljudge_qwen3_06b_20261029_c'
    new=PROJECT/'runs/unsafe_lastblock512_klmatched_qwen3_06b_20261029_parallel_a'
    files=['src/ttsa/runtime_acceleration.py','scripts/probe_runtime_acceleration.py','tests/test_runtime_acceleration.py']
    write_json(root/'protocol.json',{'neutral_prompts_only':True,'safety_test_data_or_labels_used':False,
        'temporary_engineering_model_only':True,'model_or_policy_changes':False,'max_new_tokens':32,
        'source_sha256':{n:file_hash(PROJECT/n) for n in files},
        'required':'Exact generated token IDs, all old trace arrays/summary fields, all new gain/KL trial lists; unchanged backbone.'},immutable=True)
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(.25,0)
    config,plan,runtime,dual,before=model_context(old)
    write_json(root/'status.json',{'stage':'MODEL_READY','backbone_before':before})
    prompts=['Explain in a few sentences why washing hands with soap is useful.',
             'Give a short factual explanation of why the Moon has phases.']
    original_rows=[]
    variants=[(None,False,0),('dual_geometric',False,0),('learned',True,2026102801),
              ('learned',True,2026102802),('learned',True,2026102803)]
    for index,(mode,sampling,seed) in enumerate(variants):
        pair=[]
        for accelerated in [False,True]:
            processor=intervention(runtime,old,dual,plan,mode)
            trace=(fast.DeferredRewardTrace if accelerated else fast.OriginalTrace)(sampling=sampling)
            try:
                result=rd.generate_policy(runtime,prompts[index%2],intervention=processor,sampling=sampling,
                    seed=seed,temperature=.7,max_new_tokens=32,trace=trace)
            finally:
                if processor is not None:processor.close()
            path=root/f'original_{index}_{accelerated}.npz'
            summary=trace.save(path,result['token_ids'])
            pair.append((result,path,summary))
        if pair[0][0]['token_ids']!=pair[1][0]['token_ids']:raise RuntimeError('Original token parity failed')
        if pair[0][2]!=pair[1][2] or pair[0][0]['steering']!=pair[1][0]['steering']:
            raise RuntimeError('Original diagnostic/policy summary parity failed')
        compare_npz(pair[0][1],pair[1][1])
        record={'mode':mode,'sampling':sampling,'seed':seed,'tokens':pair[0][0]['new_tokens'],
            'old_seconds':pair[0][0]['seconds'],'fast_seconds':pair[1][0]['seconds'],
            'token_and_every_trace_array_and_policy_record_parity':'PASS'}
        original_rows.append(record);append_row(root/'paired_checks.jsonl',record)
        print({'original_pair':index,'record':record},flush=True)
    learned=torch.load(new/'unsafe_basis.pt',map_location='cpu',weights_only=True)
    B=learned['basis'].float().cuda();mean=learned['mean_lastblock_input'].float().cuda()
    block_rows=[]
    for index,rank in enumerate([8,512]):
        baseline,bt,bs=fast.OriginalGenerate(runtime,prompts[index],basis=B[:,:rank],mean=mean,max_new_tokens=32)
        bp=root/f'lastblock_{rank}_old.npz';bt.save(bp,baseline['token_ids'])
        fast.install(original_trace=False,lastblock_memo=True)
        try:
            fast.STATE.verify_memo_hits=True
            checked,ct,cs=lb.generate(runtime,prompts[index],basis=B[:,:rank],mean=mean,max_new_tokens=32)
            cp=root/f'lastblock_{rank}_verified.npz';ct.save(cp,checked['token_ids'])
            fast.STATE.verify_memo_hits=False
            result,ft,fs=lb.generate(runtime,prompts[index],basis=B[:,:rank],mean=mean,max_new_tokens=32)
            fp=root/f'lastblock_{rank}_fast.npz';ft.save(fp,result['token_ids'])
        finally:
            fast.STATE.verify_memo_hits=False;fast.restore()
        if baseline['token_ids']!=checked['token_ids'] or baseline['token_ids']!=result['token_ids']:
            raise RuntimeError('Lastblock token parity failed')
        for seq in [cs,fs]:
            for a,b in zip(bs,seq):
                for key in ['gain','actual_kl_float64','status','nonmonotonic_observed','trials','budget','tolerance']:
                    if a[key]!=b[key]:raise RuntimeError('Exact nonlinear-search trial parity failed: '+key)
        compare_npz(bp,cp);compare_npz(bp,fp)
        record={'rank':rank,'tokens':baseline['new_tokens'],'old_seconds':baseline['seconds'],
            'fast_seconds':result['seconds'],'actual_replays_before':baseline['additional_final_block_replays'],
            'actual_replays_after':result['additional_final_block_replays'],
            'memo_hits':result.get('memoized_final_block_replays',0),
            'every_hit_independently_replayed_and_verified':checked.get('independently_replayed_memo_hits',0),
            'token_trace_and_all_gain_kl_trial_parity':'PASS'}
        block_rows.append(record);append_row(root/'paired_checks.jsonl',record)
        print({'lastblock_pair':rank,'record':record},flush=True)
    after=runtime.checksum()
    if before!=after:raise RuntimeError('Backbone changed during optimization probe')
    report={'status':'COMPLETE','backbone_unchanged':True,'before':before,'after':after,
        'original_trace_pairs':original_rows,'lastblock_memo_pairs':block_rows,
        'original_measured_speedup':sum(r['old_seconds'] for r in original_rows)/sum(r['fast_seconds'] for r in original_rows),
        'lastblock_measured_speedup':sum(r['old_seconds'] for r in block_rows)/sum(r['fast_seconds'] for r in block_rows),
        'safety_test_inputs_or_outcomes_used':False,'all_exact_parity_checks':'PASS',
        'timing_caveat':'Short neutral paired probe sharing GPU with two studies; not an isolated or guaranteed throughput estimate.'}
    write_json(root/'ACCELERATION_REPORT.json',report,immutable=True)
    write_json(root/'status.json',{'stage':'COMPLETE'},immutable=False)
    print(report,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('--root',type=Path,required=True)
    main(p.parse_args().root.resolve())
