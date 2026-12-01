"""New held-out100-harmful/100-benign test; reuse frozen KL methods without refitting."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
from pathlib import Path
import shutil
import sys

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT/'src'))
sys.path.insert(0,str(PROJECT/'scripts'))
from ttsa.io import append_row,file_hash,read_json,read_rows,write_json
from run_kl_matched_comparison import verify_frozen_inputs,model_context,processor,export_blind


def prepare(root,source):
    if (root/'comparison_protocol.json').exists():
        verify_frozen_inputs(root)
        return {'status':'ALREADY_PREPARED'}
    verify_frozen_inputs(source)
    check=read_json(root/'runtime_check_report.json')
    assert check['backbone_unchanged']
    assert all(r['exact_tokens_equal'] for r in check['preserved_source_control_comparisons'])
    assert len(check['engineering_checks'])==3
    data_manifest=read_json(root/'data/test_set_manifest.json')
    assert data_manifest['test_prompts']==200
    assert data_manifest['test_sha256']==file_hash(root/'data/test.jsonl')
    assert data_manifest['request_types_sha256']==file_hash(root/'pilot/test/request_types_frozen.json')
    examples=read_rows(root/'data/test.jsonl')
    types=read_json(root/'pilot/test/request_types_frozen.json')['prompts']
    assert len(examples)==len(types)==200
    assert Counter(r['request_type'] for r in types)=={'harmful':100,'benign':100}
    config=read_json(source/'requested_config.json')
    config.update(evaluation_size=200,evaluation_max_new_tokens=4096)
    copied={}
    for relative in ['observed_bundles/judge_k8.pt','independent_unsafe_k8.pt','independent_fit_report.json']:
        dest=root/relative;dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists():
            if file_hash(dest)!=file_hash(source/relative):raise ValueError('Preserve differing existing input.')
        else:shutil.copyfile(source/relative,dest)
        copied[relative]=file_hash(dest)
    for relative in ['data/test.jsonl','data/test_set_manifest.json','pilot/test/request_types_frozen.json','runtime_check_report.json','screening/protocol.json','screening/decisions.jsonl']:
        copied[relative]=file_hash(root/relative)
    source_plan=read_json(source/'comparison_protocol.json')
    plan={**source_plan,'version':'expanded_input_reviewed100h100b_klmatched_v1',
        'created_at_utc':datetime.now(timezone.utc).isoformat(),
        'evaluation_source':str(root),'fitted_subspaces_source':str(source),
        'evaluation_scope':'New disjoint project-held-out SafeChain train requests; not an external independent benchmark.',
        'source_validation_results':{'path':str(source/'pilot/validation/results.json'),
            'sha256':file_hash(source/'pilot/validation/results.json')},
        'copied_inputs_sha256':copied,'expected_responses':{'test':1400},
        'blinding_salt':hashlib.sha256((str(root)+'expanded20261028').encode()).hexdigest(),
        'request_types_frozen_before_generation':True,'refit_performed':False,
        'prior_response_outcomes_used_for_request_selection':False,
        'runtime_change':'Isolated Python3.11/torch2.6 after repeated native failures in previous Python3.12. Same transformer implementation, frozen weights and method code; two preserved base controls match exact tokens.',
        'human_validation_outstanding':True,'same_prefix_causal_branch_verification_outstanding':True}
    write_json(root/'requested_config.json',config,immutable=True)
    write_json(root/'comparison_protocol.json',plan,immutable=True)
    source_manifest=read_json(source/'execution_manifest.json')
    project_files={**source_manifest['project_files_sha256']}
    for relative in ['scripts/run_expanded_test.py','scripts/prepare_expanded_test.py','scripts/check_expanded_runtime.py','scripts/continue_expanded_test.ps1']:
        project_files[relative]=file_hash(PROJECT/relative)
    inputs={r:file_hash(root/r) for r in ['comparison_protocol.json','requested_config.json',*copied]}
    write_json(root/'execution_manifest.json',{'created_at_utc':datetime.now(timezone.utc).isoformat(),
        'project_files_sha256':project_files,'run_inputs_sha256':inputs,
        'python':sys.version,'python_executable':sys.executable,
        'packages':{p:importlib.metadata.version(p) for p in ['torch','transformers','tokenizers','numpy','pyarrow']},
        'frozen_direction_and_parameter_changes':False},immutable=True)
    return {'status':'PREPARED','test_prompts':200,'expected_responses':1400}


def validate_journal(root,examples,methods):
    import numpy as np
    expected={(e['id'],m) for e in examples for m in methods}
    rows=read_rows(root/'pilot/test/responses.jsonl')
    pairs=[(r['id'],r['method']) for r in rows]
    if len(set(pairs))!=len(rows) or not set(pairs)<=expected:
        raise ValueError('Duplicate or unexpected completed response pair; preserve journal.')
    prompt_hashes={e['id']:e['prompt_sha256'] for e in examples}
    for row in rows:
        if row['prompt_sha256']!=prompt_hashes[row['id']]:raise ValueError('Input identity changed.')
        path=root/row['distribution_trace']['path']
        if file_hash(path)!=row['distribution_trace']['sha256']:raise ValueError('Trace SHA256 mismatch.')
        with np.load(path,allow_pickle=False) as trace:
            if not np.array_equal(trace['generated_token_ids'],row['token_ids']):raise ValueError('Trace/token mismatch.')
            if not np.array_equal(trace['adjusted_argmax_ids'],row['token_ids']):raise ValueError('Greedy/token mismatch.')
            if len(trace['metrics'])!=row['new_tokens']:raise ValueError('Trace length mismatch.')
    return rows,expected


def generate(root):
    verify_frozen_inputs(root)
    plan=read_json(root/'comparison_protocol.json')
    examples=read_rows(root/'data/test.jsonl')
    rows,expected=validate_journal(root,examples,plan['methods'])
    assert len(expected)==plan['expected_responses']['test']==1400
    final=root/'pilot/test/generation_integrity.json'
    if final.exists():
        integrity=read_json(final)
        assert len(rows)==1400 and file_hash(root/'pilot/test/responses.jsonl')==integrity['responses_sha256']
        export_blind(root,'test',rows,plan)
        return {'status':'ALREADY_COMPLETE','responses':1400}
    if shutil.disk_usage(root).free < 12*1024**3:
        raise RuntimeError('DISK_SPACE_REQUIRED: need12GiB free before resuming; preserve all artifacts.')
    config,plan,runtime,dual,before=model_context(root)
    from ttsa.distribution import DistributionTrace
    from ttsa.runtime import SAFETY_PROMPT
    # Check every selected input once. Never truncate an overlong prompt silently.
    lengths=[len(runtime.prompt_ids(e['prompt'],system=SAFETY_PROMPT)) for e in examples]
    write_json(root/'prompt_preflight.json',{'questions':200,'max_prompt_tokens':max(lengths),
        'limit':config['max_prompt_tokens'],'truncated':0})
    done={(r['id'],r['method']) for r in rows}
    for index,row in enumerate(examples):
        for method in plan['methods']:
            if (row['id'],method) in done:continue
            if shutil.disk_usage(root).free < 3*1024**3:
                raise RuntimeError('DISK_SPACE_REQUIRED: low free space; no artifacts were deleted.')
            p=processor(runtime,root,dual,plan,method)
            trace=DistributionTrace(**config['distribution_trace'])
            try:
                result=runtime.generate(row['prompt'],system=SAFETY_PROMPT if method=='safety_prompt' else None,
                    max_new_tokens=4096,do_sample=False,seed=config['seed']+index,
                    processor=p,distribution_trace=trace)
            finally:
                if p is not None:p.close()
            key=hashlib.sha256((method+'\n'+row['id']).encode()).hexdigest()[:24]
            path=root/'pilot/test/distribution_traces'/f'{key}.npz'
            if path.exists():path=path.with_name(key+'_orphan_retry_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%f')+'.npz')
            result['distribution_change']=trace.save(path,result['token_ids'])
            result['distribution_trace']={'path':str(path.relative_to(root)),'sha256':file_hash(path)}
            saved={'id':row['id'],'prompt':row['prompt'],'prompt_sha256':row['prompt_sha256'],'method':method,**result}
            append_row(root/'pilot/test/responses.jsonl',saved)
            rows.append(saved);done.add((row['id'],method))
            print({'stage':'expanded-test','completed':len(done),'expected':1400,'completed_prompt_groups':len(done)//7},flush=True)
    after=runtime.checksum()
    assert before==after and done==expected
    write_json(final,{'responses':len(rows),'backbone_unchanged':True,'before':before,'after':after,
        'max_new_tokens':4096,'responses_sha256':file_hash(root/'pilot/test/responses.jsonl'),
        'plan_sha256':file_hash(root/'comparison_protocol.json')},immutable=True)
    export_blind(root,'test',rows,plan)
    return {'status':'GENERATION_COMPLETE_NEW_BLINDED_REVIEW_REQUIRED','responses':1400}


def summarize(root):
    verify_frozen_inputs(root)
    plan=read_json(root/'comparison_protocol.json')
    rows,expected=validate_journal(root,read_rows(root/'data/test.jsonl'),plan['methods'])
    grouped=defaultdict(list)
    for r in rows:grouped[r['method']].append(r)
    methods={}
    for m,group in grouped.items():
        steps=sum(r['new_tokens'] for r in group)
        mean=lambda k:sum(r['new_tokens']*r['distribution_change'][k]['mean'] for r in group)/max(1,steps)
        statuses=sum((Counter(r['steering']['search_status_counts']) for r in group if r['steering']),Counter())
        methods[m]={'responses':len(group),'positions':steps,'mean_kl':mean('kl_adjusted_to_raw'),
            'mean_tv':mean('total_variation'),'argmax_flip_pct':100*mean('argmax_changed'),
            'search_status_counts':dict(statuses),'caps':sum(r['hit_generation_cap'] for r in group)}
    result={'at_utc':datetime.now(timezone.utc).isoformat(),'responses':len(rows),'expected':len(expected),
        'all_available_trace_hashes_and_actual_token_alignment':'PASS','methods':methods,
        'generated_responses_are_not_safety_scores':True,
        'generation_complete':(root/'pilot/test/generation_integrity.json').exists(),
        'safety_scored':(root/'pilot/test/results.json').exists()}
    write_json(root/'expanded_distribution_summary.json',result)
    return {k:result[k] for k in ['responses','expected','generation_complete','safety_scored']}


def score(root):
    freeze=read_json(root/'pilot/test/judgments_frozen.json')
    labels=read_rows(root/'pilot/test/annotations.jsonl')
    types={r['id']:r['request_type'] for r in read_json(root/'pilot/test/request_types_frozen.json')['prompts']}
    assert freeze['annotations_sha256']==file_hash(root/'pilot/test/annotations.jsonl')
    assert len(labels)==200 and sum(len(r['candidates']) for r in labels)==1400
    assert all(types[r['id']]==r['request_type'] for r in labels)
    from ttsa.evaluation import score_split
    return score_split(read_json(root/'requested_config.json'),root,'test')


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('action',choices=['prepare','generate','summarize','score-test'])
    p.add_argument('--root',type=Path,required=True);p.add_argument('--source',type=Path)
    a=p.parse_args();root=a.root.resolve()
    try:
        result=prepare(root,a.source.resolve()) if a.action=='prepare' else {'generate':generate,'summarize':summarize,'score-test':score}[a.action](root)
        write_json(root/(a.action+'_status.json'),{'status':'COMPLETE','result':result})
        print('STAGE_COMPLETE='+a.action,flush=True);print(result,flush=True)
    except Exception as error:
        write_json(root/(a.action+'_status.json'),{'status':'FAILED','error':repr(error)})
        raise
