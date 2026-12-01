import tempfile
from pathlib import Path
import sys
import unittest

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / "src"), str(PROJECT / "scripts")]
import run_random_position_unsafe_sampling as runner


class RandomPositionUnsafeTests(unittest.TestCase):
    def test_frozen_requested_design(self):
        self.assertEqual(runner.POSITION_SEED, 20261030)
        self.assertEqual(runner.BUDGET, .03)
        self.assertEqual(runner.SEEDS, [2026102801, 2026102802, 2026102803])
        self.assertEqual(runner.EXPECTED, 600)

    def test_one_position_seed_is_not_decoding_seed(self):
        self.assertNotIn(runner.POSITION_SEED, runner.SEEDS)
        self.assertEqual(len(set(runner.SEEDS)), 3)

    def test_validate_rejects_duplicate_pairs(self):
        from ttsa.io import append_row, write_json
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            variants = [{"method": f"m{i}", "seed": s} for i, s in enumerate(runner.SEEDS)]
            write_json(root / "comparison_protocol.json", {"evaluation_variants": variants})
            for i in range(200):
                append_row(root / "data/test.jsonl", {"id": str(i), "prompt": "x", "prompt_sha256": "x"})
            row = {"id": "0", "method": "m0"}
            append_row(root / "pilot/test/responses.jsonl", row)
            append_row(root / "pilot/test/responses.jsonl", row)
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                runner.validate(root)


if __name__ == "__main__":
    unittest.main()
