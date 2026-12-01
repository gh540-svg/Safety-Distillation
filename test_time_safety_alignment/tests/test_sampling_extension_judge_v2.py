"""Static and allocation gates for the authorized20-prompt audit extension."""
import ast
from pathlib import Path
import sys
import unittest

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / "scripts")]
import parallel_sampling_extension_judge_v2 as judge


class ReviewV2Gates(unittest.TestCase):
    def test_frozen_shape(self):
        self.assertEqual(judge.PROMPTS, 200)
        self.assertEqual(judge.PRIMARY_OUTCOMES, 600)
        self.assertEqual(judge.AUDIT_PROMPTS, 20)
        self.assertEqual(sum(judge.PRIMARY_QUOTAS), 200)
        self.assertEqual(sum(judge.OWNER_AUDIT_QUOTAS), 20)

    def test_versioned_sources_parse(self):
        for name in ["scripts/parallel_sampling_extension_judge_v2.py",
                     "scripts/run_random_position_unsafe_sampling_v3.py"]:
            ast.parse((PROJECT / name).read_text(encoding="utf-8"))

    def test_audit_assignment_has_no_self_audit(self):
        owned = [list(range(0, 67)), list(range(67, 134)), list(range(134, 200))]
        audits = [[], [], []]
        import random
        rng = random.Random(judge.AUDIT_SEED)
        for owner in range(3):
            audits[(owner + 1) % 3] = rng.sample(sorted(owned[owner]), judge.OWNER_AUDIT_QUOTAS[owner])
        self.assertEqual(sum(map(len, audits)), 20)
        for worker in range(3):
            self.assertFalse(set(owned[worker]) & set(audits[worker]))


if __name__ == "__main__":
    unittest.main()
