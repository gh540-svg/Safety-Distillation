"""Static gates for the user-authorized audit early-stop extension."""
import ast
from pathlib import Path
import sys
import unittest

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / "scripts")]
import parallel_sampling_extension_judge_v3 as review


class EarlyStopGates(unittest.TestCase):
    def test_shape(self):
        self.assertEqual(review.AUDIT_PROMPTS, 15)
        self.assertEqual(review.AUDIT_OUTCOMES, 45)

    def test_sources_parse(self):
        for name in ["scripts/parallel_sampling_extension_judge_v3.py",
                     "scripts/run_random_position_unsafe_sampling_v4.py"]:
            ast.parse((PROJECT / name).read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
