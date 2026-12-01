"""Review-only v3 wrapper for the user-authorized 20-prompt audit plan."""
import argparse
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / "src"), str(PROJECT / "scripts")]
from ttsa.io import file_hash, read_json
import run_random_position_unsafe_sampling_v2 as v2

REVIEW_EXTENSION = "REVIEW_PROTOCOL_EXTENSION_v2.json"


def verify_review(root):
    v2.verify(root)
    extension = read_json(root / REVIEW_EXTENSION)
    for name, digest in extension["project_files_sha256"].items():
        if file_hash(PROJECT / name) != digest:
            raise ValueError("Frozen review-v2 source changed:" + name)
    for name, digest in extension["bound_run_files_sha256"].items():
        if file_hash(root / name) != digest:
            raise ValueError("Review-v2 bound run file changed:" + name)
    return extension


def score(root):
    verify_review(root)
    from parallel_sampling_extension_judge_v2 import freeze
    frozen = freeze(root)
    if (frozen["primary_outcomes"], frozen["audit_outcomes"],
            frozen["audit_prompts"], frozen["unresolved_disagreements"]) != (600, 60, 20, 0):
        raise ValueError("Complete fresh600+60 review and all full-text adjudications required.")
    from ttsa.evaluation import score_split
    return score_split(read_json(root / "requested_config.json"), root, "test")


def report(root):
    verify_review(root)
    frozen = read_json(root / "pilot/test/judgments_frozen.json")
    if (frozen["primary_outcomes"], frozen["audit_outcomes"], frozen["audit_prompts"]) != (600, 60, 20):
        raise ValueError("Final report requires the authorized20-prompt audit freeze.")
    return v2.report(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("action", choices=["score-test", "report"])
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args(); root = args.root.resolve()
    import torch
    print(json.dumps(score(root) if args.action == "score-test" else report(root), ensure_ascii=True), flush=True)
