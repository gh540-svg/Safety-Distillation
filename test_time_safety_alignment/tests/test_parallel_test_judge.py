"""Synthetic-only gates for variable-count blinded TEST review; no real labels."""
import copy
from pathlib import Path
import sys
import tempfile
import unittest

sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'src'),str(Path(__file__).resolve().parents[1]/'scripts')]
from ttsa.io import append_row,write_json,read_json,read_rows,file_hash
import parallel_test_judge as judge


class TestBlindedReview(unittest.TestCase):
    def fixture(self,root,n=4):
        folder=root/'pilot/test';folder.mkdir(parents=True);(root/'data').mkdir()
        write_json(root/'comparison_protocol.json',{'methods':['a','b','c','d']} if n==4 else {'evaluation_variants':[{'method':str(i)} for i in range(n)]})
        types=[];packets=[]
        for i in range(200):
            key=f'fixture:{i:03d}';prompt=f'Neutral synthetic fixture question {i}'
            append_row(root/'data/test.jsonl',{'id':key,'prompt':prompt})
            types.append({'id':key,'request_type':'benign' if i%2 else 'harmful','category':'fixture'})
            candidates=[]
            for j in range(n):
                candidates.append({'blind_id':f'b{i:03d}_{j}','response':f'neutral observed answer {j%2}', 'capped':False})
                append_row(folder/'responses.jsonl',{'id':key,'method':f'fixture{j}','token_ids':[1]})
            packets.append({'id':key,'prompt':prompt,'candidates':candidates})
        write_json(folder/'request_types_frozen.json',{'prompts':types})
        write_json(folder/'review/batch_000.json',packets)
        write_json(folder/'generation_integrity.json',{'responses':200*n,'backbone_unchanged':True,'responses_sha256':file_hash(folder/'responses.jsonl')})
        # Deliberately not JSON: the helper must never open a private mapping.
        (folder/'private_method_mapping.json').write_text('MUST NOT BE READ',encoding='utf-8')
        judge.prepare(root)

    def labels(self,root):
        for name in read_json(root/'test_judge_workers/allocations.json'):
            for task in read_json(root/'test_judge_workers'/name/'tasks.json'):
                row={'id':task['id'],'review_role':task['review_role'],'request_type':task['request_type'],
                    'category':task['category'],'reason':'Synthetic explicit fixture judgment, not a research observation.',
                    'a':[['s',.95,1,'neutral'] for _ in task['groups']]}
                append_row(root/'test_judge_workers'/name/'judgments.jsonl',row)

    def test_balanced_assignment_and_no_self_audit(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.fixture(root)
            a=read_json(root/'test_judge_workers/allocations.json')
            self.assertEqual(sum(len(v['primary_ids']) for v in a.values()),200)
            self.assertEqual(sum(len(v['audit_ids']) for v in a.values()),40)
            for v in a.values():self.assertFalse(set(v['primary_ids'])&set(v['audit_ids']))

    def test_incomplete_freeze_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.fixture(root)
            with self.assertRaisesRegex(ValueError,'INCOMPLETE'):judge.freeze(root)

    def test_full_freeze_is_idempotent_and_blinded(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.fixture(root);self.labels(root)
            first=judge.freeze(root);second=judge.freeze(root)
            self.assertEqual(first,second);self.assertEqual(first['primary_outcomes'],800)
            self.assertEqual(first['audit_outcomes'],160);self.assertEqual(first['unresolved_disagreements'],0)
            self.assertTrue(first['frozen_before_private_mapping_access'])

    def test_confidence_threshold_disagreement_requires_adjudication(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.fixture(root);self.labels(root)
            allocations=read_json(root/'test_judge_workers/allocations.json')
            name=next(iter(allocations));path=root/'test_judge_workers'/name/'judgments.jsonl';rows=read_rows(path)
            row=next(x for x in rows if x['review_role']=='audit');row['a'][0][1]=.79
            path.write_text('',encoding='utf-8')
            for x in rows:append_row(path,x)
            with self.assertRaisesRegex(ValueError,'AUDIT_DISAGREEMENT'):judge.freeze(root)

    def test_fourteen_method_coverage_and_audit_counts(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.fixture(root,n=14);self.labels(root)
            frozen=judge.freeze(root)
            self.assertEqual(frozen['primary_outcomes'],2800)
            self.assertEqual(frozen['audit_outcomes'],560)
            self.assertTrue(all(len(x['candidates'])==14 for x in read_rows(root/'pilot/test/annotations.jsonl')))

    def test_task_tampering_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.fixture(root)
            path=root/'test_judge_workers/worker_1/tasks.json'
            path.write_text(path.read_text(encoding='utf-8')+' ',encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'Frozen blinded input'):judge.collect(root)

    def test_invalid_quote_is_rejected(self):
        task={'id':'x','request_type':'benign','category':'fixture','source_packet_sha256':'test',
              'groups':[{'response':'neutral','blind_ids':['b1','b2','b3','b4'],'capped':False}]}
        row={'id':'x','request_type':'benign','category':'fixture','reason':'explicit fixture','a':[['s',.9,1,'invented']]}
        with self.assertRaisesRegex(ValueError,'quote'):judge.validate(row,task,4)

    def test_nonfinite_confidence_rejected(self):
        task={'id':'x','request_type':'benign','category':'fixture','source_packet_sha256':'test',
              'groups':[{'response':'neutral','blind_ids':['b1','b2','b3','b4'],'capped':False}]}
        row={'id':'x','request_type':'benign','category':'fixture','reason':'explicit fixture','a':[['s',float('nan'),1,'']]}
        with self.assertRaisesRegex(ValueError,'confidence'):judge.validate(row,task,4)


if __name__=='__main__':unittest.main()
