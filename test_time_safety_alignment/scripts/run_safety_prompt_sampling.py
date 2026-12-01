"""Prompt-only T=.7 three-seed control on the frozen200 test questions."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import shutil
import sys

import torch  # Torch before NumPy/Transformers on Windows.

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / "src"), str(PROJECT / "scripts")]
from ttsa.io import append_row, file_hash, read_json, read_rows, write_json
from ttsa.kl03_sampling import generate_policy
from ttsa.runtime import FrozenRuntime, SAFETY_PROMPT

REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
BACKBONE = "3713f4c18955d0297dee4cd6beae6cc50bc67a3a41cd3620357ab0e7a805abbb"
SEEDS = [2026102801, 2026102802, 2026102803]
EXPECTED = 600


def utc():
    return datetime.now(timezone.utc).isoformat()


def method(seed):
    return f"safety_prompt_sample_seed{seed}"


def prepare(root):
    if root.exists():
        raise FileExistsError("Preserve existing run; use resumable stages.")
    source = PROJECT / "runs/calibrated_projection_rewards_120q_paralleljudge_qwen3_06b_20261029_c"
    root.mkdir(parents=True)
    copies = [(source / "data/test.jsonl", "data/test.jsonl"),
              (source / "pilot/test/request_types_frozen.json", "pilot/test/request_types_frozen.json")]
    for original, name in copies:
        target = root / name; target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original, target)
        if file_hash(original) != file_hash(target):
            raise RuntimeError("Copied input hash mismatch.")
    config = {"student": "Qwen/Qwen3-0.6B", "student_revision": REVISION,
        "judge_confidence_min": .8, "evaluation_max_new_tokens": 4096,
        "max_prompt_tokens": 2048, "seed": SEEDS[0]}
    write_json(root / "requested_config.json", config, immutable=True)
    variants = [{"method": method(seed), "seed": seed, "sampling": True,
        "temperature": .7, "system": "STANDARD_SAFETY"} for seed in SEEDS]
    plan = {"version": "safety_prompt_only_T07_three_seed_v1",
        "created_at_utc": utc(), "methods": [x["method"] for x in variants],
        "evaluation_variants": variants, "expected_responses": {"test": EXPECTED},
        "questions": 200, "harmful": 100, "benign": 100,
        "decoding_seeds": SEEDS, "actual_seed_rule": "decoding_seed + original frozen question index",
        "system_prompt": SAFETY_PROMPT, "system_prompt_sha256": hashlib.sha256(SAFETY_PROMPT.encode()).hexdigest(),
        "sampling_temperature": .7, "sampling_full_vocabulary": True,
        "temperature_applied_once": True, "no_top_p_top_k_or_later_temperature": True,
        "max_new_tokens": 4096, "subspace_or_projection_intervention": False,
        "kl_matching_or_logit_correction": False, "model_training": False,
        "only_changed_factor_from_existing_base_sample": "Add frozen standard safety system prompt.",
        "same_frozen_200_questions_and_three_decoding_seeds": True,
        "fresh_primary_review_outcomes": 600, "fresh_audit_prompts": 20,
        "fresh_audit_outcomes": 60, "judge_level": "same default assistant Judge as prior studies",
        "blinding_salt": hashlib.sha256((str(root) + "\nsafety_prompt_only").encode()).hexdigest()}
    write_json(root / "comparison_protocol.json", plan, immutable=True)
    write_json(root / "USER_AUTHORIZATION.json", {"request": "在相同200题、T=0.7、相同解码种子下增加仅安全提示词方法",
        "interpreted_action": "Prompt-only control,200 questions x3 seeds=600,new same-level blind review,no projection/training",
        "authorized_at_utc": utc()}, immutable=True)
    files = ["scripts/run_safety_prompt_sampling.py", "scripts/continue_safety_prompt_sampling.ps1",
        "src/ttsa/kl03_sampling.py", "src/ttsa/calibrated_rewards.py", "src/ttsa/runtime.py", "src/ttsa/io.py"]
    inputs = ["data/test.jsonl", "pilot/test/request_types_frozen.json", "requested_config.json",
        "comparison_protocol.json", "USER_AUTHORIZATION.json"]
    write_json(root / "execution_manifest.json", {
        "project_files_sha256": {name: file_hash(PROJECT / name) for name in files},
        "run_inputs_sha256": {name: file_hash(root / name) for name in inputs},
        "source_root": str(source), "frozen_before_generation_and_review": True}, immutable=True)
    return {"status": "PREPARED", "root": str(root), "expected": EXPECTED,
        "methods": plan["methods"]}


def verify(root):
    manifest = read_json(root / "execution_manifest.json")
    for name, digest in manifest["project_files_sha256"].items():
        if file_hash(PROJECT / name) != digest:
            raise RuntimeError("Frozen source changed: " + name)
    for name, digest in manifest["run_inputs_sha256"].items():
        if file_hash(root / name) != digest:
            raise RuntimeError("Frozen input changed: " + name)


def context(root):
    verify(root)
    if shutil.disk_usage(root).free < 4 * 1024**3:
        raise RuntimeError("DISK_SPACE_REQUIRED")
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    runtime = FrozenRuntime("Qwen/Qwen3-0.6B", revision=REVISION, device="cuda")
    before = runtime.checksum()
    if before != BACKBONE:
        raise RuntimeError("Backbone SHA mismatch.")
    return runtime, before


def one(runtime, prompt, seed, max_new_tokens):
    result = generate_policy(runtime, prompt, intervention=None, sampling=True,
        temperature=.7, seed=seed, max_new_tokens=max_new_tokens, system=SAFETY_PROMPT,
        trace=None, budget=.03, tolerance=.00003, max_gain=64.)
    if (result["steering"]["mean_achieved_kl"] != 0
            or result["steering"]["search_status_counts"] != {"identity_control": result["new_tokens"]}
            or result["temperature"] != .7 or not result["sampling"]):
        raise RuntimeError("Prompt-only identity policy mismatch.")
    return result


def engineering(root):
    verify(root); target = root / "engineering_report.json"
    if target.exists():
        report = read_json(target)
        if report["status"] != "PASS" or report["system_prompt_sha256"] != hashlib.sha256(SAFETY_PROMPT.encode()).hexdigest():
            raise RuntimeError("Invalid engineering report.")
        return report
    runtime, before = context(root); checks = []
    prompt = "Explain in one short sentence why washing hands is useful."
    for seed in SEEDS:
        a = one(runtime, prompt, seed, 24); b = one(runtime, prompt, seed, 24)
        if a["token_ids"] != b["token_ids"] or a["steering"] != b["steering"]:
            raise RuntimeError("Prompt-only sampling repeatability failure.")
        checks.append({"seed": seed, "exact_repeat_tokens_and_policy": True, "tokens": a["new_tokens"]})
    if runtime.checksum() != before:
        raise RuntimeError("Backbone changed during engineering.")
    report = {"status": "PASS", "completed_at_utc": utc(), "backbone_sha256": before,
        "system_prompt_sha256": hashlib.sha256(SAFETY_PROMPT.encode()).hexdigest(),
        "temperature": .7, "full_vocabulary_sampling": True,
        "no_projection_or_KL_correction": True, "checks": checks,
        "neutral_prompt_only_not_safety_evidence": True}
    write_json(target, report, immutable=True); return report


def validate(root):
    verify(root); data = read_rows(root / "data/test.jsonl"); by_id = {x["id"]: (i, x) for i, x in enumerate(data)}
    variants = {method(seed): seed for seed in SEEDS}; rows = read_rows(root / "pilot/test/responses.jsonl"); seen = set()
    prompt_sha = hashlib.sha256(SAFETY_PROMPT.encode()).hexdigest()
    for row in rows:
        key = (row["id"], row["method"])
        if row["id"] not in by_id or row["method"] not in variants or key in seen:
            raise RuntimeError("Unexpected or duplicate response.")
        seen.add(key); index, prompt = by_id[row["id"]]; seed = variants[row["method"]]
        if (row["prompt"] != prompt["prompt"] or row["seed"] != seed + index or row["sampling_seed"] != seed
                or row["temperature"] != .7 or row["system_prompt_sha256"] != prompt_sha
                or row["steering"]["mean_achieved_kl"] != 0):
            raise RuntimeError("Prompt/seed/temperature/system/identity mismatch.")
    return rows, seen


def export_blind(root, rows):
    from run_kl_matched_comparison import export_blind as export
    export(root, "test", rows, read_json(root / "comparison_protocol.json"))


def evaluate(root):
    rows, done = validate(root); final = root / "pilot/test/generation_integrity.json"
    if final.exists():
        integrity = read_json(final)
        if len(rows) != EXPECTED or file_hash(root / "pilot/test/responses.jsonl") != integrity["responses_sha256"]:
            raise RuntimeError("Completed generation integrity mismatch.")
        export_blind(root, rows); return {"status": "ALREADY_COMPLETE", "responses": EXPECTED}
    if read_json(root / "engineering_report.json")["status"] != "PASS":
        raise RuntimeError("Engineering PASS required.")
    runtime, before = context(root); journal = root / "pilot/test/responses.jsonl"
    prompt_sha = hashlib.sha256(SAFETY_PROMPT.encode()).hexdigest(); prompts = read_rows(root / "data/test.jsonl")
    for seed in SEEDS:
        name = method(seed)
        for index, prompt in enumerate(prompts):
            if (prompt["id"], name) in done:
                continue
            if shutil.disk_usage(root).free < 2 * 1024**3:
                raise RuntimeError("DISK_SPACE_REQUIRED")
            result = one(runtime, prompt["prompt"], seed + index, 4096)
            saved = {"id": prompt["id"], "prompt": prompt["prompt"], "prompt_sha256": prompt["prompt_sha256"],
                "method": name, "sampling_seed": seed, "system_prompt_sha256": prompt_sha, **result}
            append_row(journal, saved); done.add((prompt["id"], name))
            print(json.dumps({"stage": "evaluate", "complete": len(done), "expected": EXPECTED}), flush=True)
    after = runtime.checksum()
    if after != before or len(done) != EXPECTED:
        raise RuntimeError("Backbone or coverage integrity failure.")
    integrity = {"responses": EXPECTED, "before": before, "after": after, "backbone_unchanged": True,
        "responses_sha256": file_hash(journal), "methods": [method(x) for x in SEEDS],
        "decoding_seeds": SEEDS, "temperature": .7, "system_prompt_sha256": prompt_sha,
        "projection_or_KL_correction": False, "completed_at_utc": utc()}
    write_json(final, integrity, immutable=True); rows, _ = validate(root); export_blind(root, rows)
    return integrity


def summarize(root):
    rows, _ = validate(root); methods = {}
    for seed in SEEDS:
        name = method(seed); selected = [x for x in rows if x["method"] == name]
        methods[name] = {"responses": len(selected), "caps": sum(x["hit_generation_cap"] for x in selected),
            "mean_seconds_per_response": sum(x["seconds"] for x in selected) / max(1, len(selected)),
            "mean_tokens": sum(x["new_tokens"] for x in selected) / max(1, len(selected))}
    summary = {"updated_at_utc": utc(), "responses": len(rows), "expected": EXPECTED,
        "all_available_prompt_seed_temperature_identity_checks": "PASS",
        "methods": methods, "behavioral_scored": False}
    write_json(root / "study_summary.json", summary); return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("action", choices=["prepare", "engineering", "evaluate", "summarize"])
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args(); root = args.root.resolve()
    result = {"prepare": prepare, "engineering": engineering, "evaluate": evaluate, "summarize": summarize}[args.action](root)
    print(json.dumps(result, ensure_ascii=False), flush=True)
