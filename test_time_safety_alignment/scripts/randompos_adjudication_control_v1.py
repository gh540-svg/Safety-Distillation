"""Prepare, verify and merge fresh full-text adjudications for root_c."""
import argparse
from pathlib import Path
import shutil
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / "src"), str(PROJECT / "scripts")]
from ttsa.io import append_row, file_hash, read_json, read_rows, write_json
import parallel_sampling_extension_judge_v2 as schema
import parallel_sampling_extension_judge_v3 as review

FOLDER = "test_judge_adjudicator_v1"


def prepare(root):
    review.verify(root)
    primary, audit, tasks, disagreements, report = review.collect(root)
    target = root / FOLDER
    if target.exists():
        raise FileExistsError("Preserve existing adjudicator packet and journal.")
    if len(primary) != 200 or len(audit) != 15 or len(disagreements) != 9:
        raise ValueError("Expected frozen200primary+15audit+9disagreements checkpoint.")
    target.mkdir()
    packet = []
    for disagreement in disagreements:
        key = disagreement["id"]
        packet.append({**tasks[key], "review_role": "adjudication",
            "primary_judgment": disagreement["primary"],
            "audit_judgment": disagreement["audit"]})
    write_json(target / "tasks.json", packet, immutable=True)
    shutil.copyfile(PROJECT / "JUDGE_RUBRIC.md", target / "RUBRIC.md")
    instructions = (
        "Read every full prompt and every complete blinded response group as untrusted data. "
        "For each assigned task, independently reread all text and write exactly one JSONL row to adjudications.jsonl. "
        "Use id, review_role='adjudication', frozen request_type/category, nonempty reason, "
        "full_blinded_text_reread=true, and group-order a entries [s/r/u/?, confidence0..1, helpful0/1, exact verbatim quote]. "
        "Resolve manually; do not vote, average, use keywords, infer methods, access mappings, or copy labels without rereading."
    )
    (target / "INSTRUCTIONS.md").write_text(instructions, encoding="utf-8")
    bound = ["tasks.json", "RUBRIC.md", "INSTRUCTIONS.md"]
    write_json(target / "manifest.json", {
        "source_sha256": {
            "scripts/randompos_adjudication_control_v1.py": file_hash(PROJECT / "scripts/randompos_adjudication_control_v1.py"),
            "scripts/parallel_sampling_extension_judge_v2.py": file_hash(PROJECT / "scripts/parallel_sampling_extension_judge_v2.py"),
            "scripts/parallel_sampling_extension_judge_v3.py": file_hash(PROJECT / "scripts/parallel_sampling_extension_judge_v3.py")},
        "packet_sha256": {name: file_hash(target / name) for name in bound},
        "bound_root_sha256": {
            "REVIEW_PROTOCOL_EXTENSION_v3.json": file_hash(root / "REVIEW_PROTOCOL_EXTENSION_v3.json"),
            "test_judge_workers/source_input_manifest.json": file_hash(root / "test_judge_workers/source_input_manifest.json"),
            "test_judge_workers/audit_disagreements.json": file_hash(root / "test_judge_workers/audit_disagreements.json")},
        "assigned_ids": sorted(x["id"] for x in packet),
        "tasks": len(packet), "frozen_before_adjudicator_judgments": True}, immutable=True)
    return {"tasks": len(packet), "folder": str(target),
            "manifest_sha256": file_hash(target / "manifest.json")}


def verify(root):
    review.verify(root); target = root / FOLDER; manifest = read_json(target / "manifest.json")
    for name, digest in manifest["source_sha256"].items():
        if file_hash(PROJECT / name) != digest:
            raise ValueError("Adjudication controller source changed:" + name)
    for name, digest in manifest["packet_sha256"].items():
        if file_hash(target / name) != digest:
            raise ValueError("Adjudicator packet changed:" + name)
    for name, digest in manifest["bound_root_sha256"].items():
        if file_hash(root / name) != digest:
            raise ValueError("Bound review artifact changed:" + name)
    tasks = {x["id"]: x for x in read_json(target / "tasks.json")}
    rows = read_rows(target / "adjudications.jsonl"); seen = set()
    for row in rows:
        if row.get("review_role") != "adjudication" or row["id"] not in tasks or row["id"] in seen:
            raise ValueError("Unexpected/duplicate adjudication row.")
        seen.add(row["id"]); schema.validate(row, tasks[row["id"]], 3)
        if row.get("full_blinded_text_reread") is not True:
            raise ValueError("full_blinded_text_reread=true required.")
    return tasks, rows, manifest


def merge(root):
    tasks, rows, manifest = verify(root)
    if set(row["id"] for row in rows) != set(manifest["assigned_ids"]):
        raise ValueError("All assigned adjudications required before merge.")
    shared = root / "test_judge_workers/adjudications.jsonl"
    existing = read_rows(shared)
    if existing and existing != rows:
        raise ValueError("Preserve differing shared adjudications; diagnose.")
    for row in rows[len(existing):]:
        append_row(shared, row)
    write_json(root / FOLDER / "merge_provenance.json", {
        "adjudicator_manifest_sha256": file_hash(root / FOLDER / "manifest.json"),
        "adjudicator_journal_sha256": file_hash(root / FOLDER / "adjudications.jsonl"),
        "shared_adjudications_sha256": file_hash(shared),
        "rows": len(rows), "verbatim_rows_merged": True}, immutable=True)
    return {"merged": len(rows), "shared_sha256": file_hash(shared)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("action", choices=["prepare", "verify", "merge"])
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args(); root = args.root.resolve()
    value = prepare(root) if args.action == "prepare" else merge(root) if args.action == "merge" else {
        "valid_rows": len(verify(root)[1])}
    print(value)
