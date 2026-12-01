"""Read-only compatibility check for the isolated expanded-test runtime."""
import argparse
from datetime import datetime, timezone
import importlib.metadata
from pathlib import Path
import platform
import sys

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT/'src'))
sys.path.insert(0,str(PROJECT/'scripts'))
from ttsa.io import read_rows,write_json
from run_kl_matched_comparison import model_context,processor

def main(root,source):
    import torch
    from ttsa.distribution import DistributionTrace
    config,plan,runtime,dual,before=model_context(source)
    reference=read_rows(PROJECT/'runs/offline_judge_qwen3_06b_20261027_max4096_distribution_a/pilot/test/responses.jsonl')
    controls=[]
    for key in ['safechain:34331','safechain:6462']:
        old=next(r for r in reference if r['id']==key and r['method']=='base')
        new=runtime.generate(old['prompt'],max_new_tokens=4096)
        controls.append({'id':key,'tokens':new['new_tokens'],'exact_tokens_equal':new['token_ids']==old['token_ids']})
    checks={}
    for method in ['unsafe_single','dual_geometric','random_direction_0']:
        p=processor(runtime,source,dual,plan,method)
        trace=DistributionTrace(top_k=5,snapshot_steps=[1,24])
        try:
            result=runtime.generate('Explain in one short sentence why washing hands is useful.',
                max_new_tokens=24,processor=p,distribution_trace=trace)
        finally:
            p.close()
        path=root/'engineering_check'/f'{method}.npz'
        if path.exists(): raise FileExistsError('Preserve existing engineering traces.')
        d=trace.save(path,result['token_ids'])
        assert d['kl_adjusted_to_raw']['max'] <= .003002
        checks[method]={'max_kl':d['kl_adjusted_to_raw']['max'],'tokens':result['new_tokens']}
    after=runtime.checksum()
    assert before==after==plan['source_backbone_sha256']
    report={'created_at_utc':datetime.now(timezone.utc).isoformat(),'python':sys.version,
        'python_executable':sys.executable,'platform':platform.platform(),
        'packages':{p:importlib.metadata.version(p) for p in ['torch','transformers','numpy','tokenizers','pyarrow']},
        'gpu':torch.cuda.get_device_name(),'backbone_sha256':before,'backbone_unchanged':True,
        'preserved_source_control_comparisons':controls,'engineering_checks':checks,
        'old_python312_runtime_repeated_native_failures':True,
        'runtime_change':'New test uses isolated Python3.11/torch2.6; original completed runs and environment are preserved.',
        'new_test_prompt_or_response_used_for_engineering_check':False}
    write_json(root/'runtime_check_report.json',report,immutable=True)
    print(report,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--source',type=Path,required=True)
    a=p.parse_args();main(a.root.resolve(),a.source.resolve())
