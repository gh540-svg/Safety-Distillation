"""Verified operational adapter; original frozen experiment files remain intact."""
import argparse
from datetime import datetime,timezone
import faulthandler
import hashlib
import os
from pathlib import Path
import runpy
import sys

faulthandler.enable()
import torch

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT/'src'));sys.path.insert(0,str(PROJECT/'scripts'))
from ttsa import io


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--kind',choices=['original','lastblock'],required=True)
    p.add_argument('--root',type=Path,required=True)
    a=p.parse_args();root=a.root.resolve()
    ext=io.read_json(root/'ACCELERATION_EXTENSION.json')
    if ext['kind']!=a.kind or Path(ext['root']).resolve()!=root:raise RuntimeError('Acceleration root/kind mismatch')
    for name,digest in ext['source_sha256'].items():
        if io.file_hash(PROJECT/name)!=digest:raise RuntimeError('Acceleration source SHA mismatch')
    proof=Path(ext['proof_report'])
    if io.file_hash(proof)!=ext['proof_report_sha256'] or io.read_json(proof)['all_exact_parity_checks']!='PASS':
        raise RuntimeError('Acceleration parity proof missing/changed')
    journal=root/'pilot/test/responses.jsonl'
    with journal.open('rb') as handle:
        if hashlib.sha256(handle.read(ext['preserved_journal_prefix_bytes'])).hexdigest()!=ext['preserved_journal_prefix_sha256']:
            raise RuntimeError('Previously completed response prefix changed')
    from ttsa import runtime_acceleration as acceleration
    acceleration.install(original_trace=a.kind=='original',lastblock_memo=a.kind=='lastblock')
    target=(root/'pilot/test/responses.jsonl').resolve()
    original_append=io.append_row
    def marked_append(path,value):
        if Path(path).resolve()==target and 'method' in value and 'token_ids' in value:
            value={**value,'runtime_acceleration_extension_sha256':io.file_hash(root/'ACCELERATION_EXTENSION.json')}
        return original_append(path,value)
    io.append_row=marked_append
    io.write_json(root/'acceleration_entries'/f'entry_{os.getpid()}.json',{
        'pid':os.getpid(),'kind':a.kind,'time_utc':datetime.now(timezone.utc).isoformat(),
        'extension_sha256':io.file_hash(root/'ACCELERATION_EXTENSION.json'),
        'completed_pairs_at_start':len(io.read_rows(target)),
        'policy_model_rank_KL_seed_and_max_tokens_changed':False},immutable=True)
    script=PROJECT/'scripts'/('run_calibrated_reward_study_v2.py' if a.kind=='original' else 'run_lastblock512_comparison.py')
    sys.argv=[str(script),'evaluate','--root',str(root)]
    print('VERIFIED_RUNTIME_ACCELERATION '+a.kind,flush=True)
    runpy.run_path(str(script),run_name='__main__')


if __name__=='__main__':main()
