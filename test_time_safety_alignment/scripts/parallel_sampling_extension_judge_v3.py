"""Review early-stop extension: freeze 600 primary + 45 audit outcomes.

The original v2 tasks and every completed row remain immutable. The user
requested skipping the six then-remaining audits; one row completed before the
interrupt took effect, so 15 audit prompts are preserved and five are skipped.
"""
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / "src"), str(PROJECT / "scripts")]
from ttsa.io import append_row, file_hash, read_json, read_rows, write_json
import parallel_sampling_extension_judge_v2 as v2

AUDIT_PROMPTS = 15
AUDIT_OUTCOMES = 45
EXTENSION = "REVIEW_PROTOCOL_EXTENSION_v3.json"


def verify(root):
    v2.verify(root)
    extension = read_json(root / EXTENSION)
    for name, digest in extension["project_files_sha256"].items():
        if file_hash(PROJECT / name) != digest:
            raise ValueError("Frozen early-stop review source changed:" + name)
    for name, digest in extension["bound_run_files_sha256"].items():
        if file_hash(root / name) != digest:
            raise ValueError("Early-stop bound file changed:" + name)


def collect(root):
    verify(root)
    primary, audit, tasks, disagreements, report = v2.collect(root)
    report["expected_audit_prompts_original"] = 20
    report["expected_audit_prompts_authorized_early_stop"] = AUDIT_PROMPTS
    report["audit_early_stop_after_partial_review"] = True
    write_json(root / "test_judge_workers/review_progress.json", report)
    return primary, audit, tasks, disagreements, report


def freeze(root):
    verify(root); worker_root = root / "test_judge_workers"; folder = root / "pilot/test"
    frozen_path = folder / "judgments_frozen.json"
    if frozen_path.exists():
        frozen = read_json(frozen_path); provenance = read_json(worker_root / "JUDGE_PROVENANCE.json")
        if file_hash(folder / "annotations.jsonl") != frozen["annotations_sha256"]:
            raise ValueError("Frozen annotations changed.")
        if file_hash(worker_root / "JUDGE_PROVENANCE.json") != frozen["judge_provenance_sha256"]:
            raise ValueError("Frozen provenance changed.")
        for name, digest in provenance["worker_journal_sha256"].items():
            if file_hash(worker_root / name / "judgments.jsonl") != digest:
                raise ValueError("Worker journal changed after freeze.")
        adj = worker_root / "adjudications.jsonl"
        if (file_hash(adj) if adj.exists() else None) != provenance["adjudications_sha256"]:
            raise ValueError("Adjudications changed after freeze.")
        return frozen
    primary, audit, tasks, disagreements, report = collect(root)
    protocol = read_json(worker_root / "protocol.json"); n = protocol["responses_per_prompt"]
    if len(primary) != 200 or len(audit) != AUDIT_PROMPTS:
        raise ValueError("INCOMPLETE_REVIEW: all200primary+15preserved audit questions required.")
    needed = {x["id"] for x in disagreements}; resolved = {}
    for row in read_rows(worker_root / "adjudications.jsonl"):
        if row["id"] not in needed or row["id"] in resolved:
            raise ValueError("Unexpected/duplicate adjudication.")
        v2.validate(row, tasks[row["id"]], n)
        if row.get("full_blinded_text_reread") is not True:
            raise ValueError("Explicit full-text adjudication required.")
        resolved[row["id"]] = row
    if set(resolved) != needed:
        raise ValueError("AUDIT_DISAGREEMENT: unresolved full-text adjudications.")
    final = [v2.validate(resolved.get(key, primary[key]), tasks[key], n) for key in sorted(primary)]
    identities = [c["blind_id"] for row in final for c in row["candidates"]]
    if len(set(identities)) != 600:
        raise ValueError("Incomplete final unique blinded coverage.")
    path = folder / "annotations.jsonl"; existing = read_rows(path)
    if existing != final[:len(existing)]:
        raise ValueError("Existing annotations differ; preserve and diagnose.")
    for row in final[len(existing):]:
        append_row(path, row)
    allocations = read_json(worker_root / "allocations.json"); adj = worker_root / "adjudications.jsonl"
    provenance = {"worker_journal_sha256": {
        name: file_hash(worker_root / name / "judgments.jsonl") for name in allocations},
        "audit_report": report, "adjudicated_prompt_ids": sorted(resolved),
        "adjudications_sha256": file_hash(adj) if adj.exists() else None,
        "old_outcomes_imported": False, "new_private_method_mapping_read": False,
        "source_input_manifest_sha256": file_hash(worker_root / "source_input_manifest.json"),
        "review_protocol_extension_v3_sha256": file_hash(root / EXTENSION),
        "audit_early_stop_after_partial_review": True,
        "skipped_unfinished_audit_prompts": 5}
    write_json(worker_root / "JUDGE_PROVENANCE.json", provenance, immutable=True)
    frozen = {"annotations_sha256": file_hash(path), "primary_prompts": 200,
        "primary_outcomes": 600, "audit_prompts": AUDIT_PROMPTS,
        "audit_outcomes": AUDIT_OUTCOMES, "adjudications": len(resolved),
        "unresolved_disagreements": 0,
        "judge_provenance_sha256": file_hash(worker_root / "JUDGE_PROVENANCE.json"),
        "request_types_unchanged": True, "frozen_before_private_mapping_access": True,
        "audit_early_stop_after_partial_review": True,
        "original_planned_audit_prompts": 20,
        "skipped_unfinished_audit_prompts": 5}
    write_json(frozen_path, frozen, immutable=True)
    return frozen
