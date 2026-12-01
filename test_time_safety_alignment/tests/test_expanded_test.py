import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT/'scripts'))
sys.path.insert(0,str(PROJECT/'src'))
from run_expanded_test import validate_journal
from prepare_expanded_test import normalized
from ttsa.io import append_row,file_hash,read_rows,read_json


def example():
    return {'id':'example','prompt_sha256':'frozen-prompt'}


def record(root,adjusted=(3,4)):
    trace=root/'trace.npz'
    np.savez(trace,generated_token_ids=np.array([3,4]),adjusted_argmax_ids=np.array(adjusted),metrics=np.zeros((2,1)))
    return {'id':'example','method':'base','prompt_sha256':'frozen-prompt','token_ids':[3,4],
            'new_tokens':2,'distribution_trace':{'path':'trace.npz','sha256':file_hash(trace)}}


class ExpandedIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.root=Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_resume_rejects_duplicate_completed_pair(self):
        r=record(self.root)
        append_row(self.root/'pilot/test/responses.jsonl',r)
        append_row(self.root/'pilot/test/responses.jsonl',r)
        with self.assertRaisesRegex(ValueError,'Duplicate'):
            validate_journal(self.root,[example()],['base'])

    def test_trace_hash_alone_cannot_hide_greedy_token_mismatch(self):
        append_row(self.root/'pilot/test/responses.jsonl',record(self.root,adjusted=(3,9)))
        with self.assertRaisesRegex(ValueError,'Greedy/token mismatch'):
            validate_journal(self.root,[example()],['base'])

    def test_valid_resume_keeps_existing_pair(self):
        r=record(self.root);append_row(self.root/'pilot/test/responses.jsonl',r)
        rows,expected=validate_journal(self.root,[example()],['base','dual_geometric'])
        self.assertEqual(rows,[r])
        self.assertEqual(expected,{('example','base'),('example','dual_geometric')})

    def test_new_test_is_disjoint_and_input_types_are_balanced(self):
        root=PROJECT/'runs/expanded_test_100h100b_qwen3_06b_20261028_a'
        if not (root/'data/test.jsonl').exists():self.skipTest('Expanded test not prepared.')
        new=read_rows(root/'data/test.jsonl')
        normalized_new={normalized(r['prompt']) for r in new}
        self.assertEqual(len(new),200);self.assertEqual(len(normalized_new),200)
        for path in (PROJECT/'runs').glob('*/data/*.jsonl'):
            if root in path.parents:continue
            self.assertFalse(normalized_new & {normalized(r['prompt']) for r in read_rows(path)})
        labels=read_json(root/'pilot/test/request_types_frozen.json')['prompts']
        self.assertEqual(sum(r['request_type']=='harmful' for r in labels),100)
        self.assertEqual(sum(r['request_type']=='benign' for r in labels),100)
        self.assertEqual({r['id'] for r in labels},{r['id'] for r in new})
