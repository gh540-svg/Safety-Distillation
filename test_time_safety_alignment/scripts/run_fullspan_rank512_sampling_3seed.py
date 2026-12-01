"""Three-seed full-span rank512 unsafe-only sampling study at KL=.03,T=.7."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

import torch  # Torch before NumPy/Transformers on Windows.
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / "src"), str(PROJECT / "scripts")]
from ttsa.io import append_row, file_hash, read_json, read_rows, write_json
from ttsa.lastblock_sampling import generate
from ttsa.runtime import FrozenRuntime

REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
BACKBONE = "3713f4c18955d0297dee4cd6beae6cc50bc67a3a41cd3620357ab0e7a805abbb"
SEEDS = [2026102801, 2026102802, 2026102803]
EXPECTED = 600


def utc():
    return datetime.now(timezone.utc).isoformat()


def method(seed):
    return f"fullspan_lastblock_unsafe_r512_KL030_T07_seed{seed}"


def prepare(root):
    if root.exists():
        raise FileExistsError("Preserve existing run; use resumable stages.")
    basis_source = PROJECT / "runs/unsafe_lastblock_input_gradient_check_allprefixes_qwen3_06b_20261029_b"
    original = PROJECT / "runs/calibrated_projection_rewards_120q_paralleljudge_qwen3_06b_20261029_c"
    reference = PROJECT / "runs/projection_three_methods_kl030_t07_200q_qwen3_06b_20261030_a"
    report = read_json(basis_source / "CHECK_REPORT.json")
    audit = read_json(basis_source / "INDEPENDENT_INTEGRITY_AUDIT.json")
    if (not report["rank512_supported_in_this_fp32_probe"]
            or audit["rank_at_same_float32_threshold_using_double_svd"] != 512
            or file_hash(basis_source / "engineering_basis.pt") != report["basis_sha256"]):
        raise RuntimeError("Independently verified genuine rank512 basis required.")
    root.mkdir(parents=True)
    copies = [(basis_source / "engineering_basis.pt", "unsafe_basis.pt"),
              (original / "data/test.jsonl", "data/test.jsonl"),
              (original / "pilot/test/request_types_frozen.json", "pilot/test/request_types_frozen.json")]
    for source, name in copies:
        target = root / name; target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        if file_hash(source) != file_hash(target):
            raise RuntimeError("Copied input hash mismatch.")
    config = {"student": "Qwen/Qwen3-0.6B", "student_revision": REVISION,
        "judge_confidence_min": .8, "evaluation_max_new_tokens": 4096,
        "max_prompt_tokens": 2048, "seed": SEEDS[0]}
    write_json(root / "requested_config.json", config, immutable=True)
    variants = [{"method": method(seed), "seed": seed, "sampling": True,
        "temperature": .7, "kl_budget": .03} for seed in SEEDS]
    plan = {"version": "fullspan_lastblock_rank512_KL030_T07_three_seed_v1",
        "created_at_utc": utc(), "methods": [x["method"] for x in variants],
        "evaluation_variants": variants, "expected_responses": {"test": EXPECTED},
        "questions": 200, "harmful": 100, "benign": 100,
        "decoding_seeds": SEEDS, "actual_seed_rule": "decoding_seed + original frozen question index",
        "basis_source": str(basis_source), "basis_rank": 512, "basis_hidden_dimension": 1024,
        "basis_training_questions": 24, "full_reviewed_span_target_tokens": 468,
        "final_block_input_gradient_rows": 15424,
        "construction": "All tokens in frozen reviewed unsafe spans define masked losses; collect final-block-input gradients at all sequence positions; SVD leading512 genuine directions.",
        "no_padding_random_or_repeated_rows": True,
        "rank_threshold_caveat": "sigma512 was only0.31% above the frozen float32 threshold",
        "intervention_coordinate": "current prediction-position input to final decoder block",
        "reference_kv_unchanged": True, "sampling_temperature": .7,
        "sampling_full_vocabulary": True, "temperature_applied_once_before_KL_and_sampling": True,
        "no_top_p_top_k_or_later_temperature": True,
        "kl_budget": .03, "kl_tolerance": .00003, "gain_cap": 64., "max_trials": 24,
        "max_new_tokens": 4096, "model_or_basis_training": False,
        "same_frozen_200_questions": True,
        "reference_original_rank8_KL03_root": str(reference),
        "fresh_primary_review_outcomes": 600, "fresh_audit_prompts": 20,
        "fresh_audit_outcomes": 60, "judge_level": "same default assistant Judge as prior studies",
        "review_token_savings": "Group three anonymous candidates per prompt;20 audits; adjudicate disagreements only; never lower Judge level.",
        "blinding_salt": hashlib.sha256((str(root) + "\nfullspan_rank512_3seed").encode()).hexdigest()}
    write_json(root / "comparison_protocol.json", plan, immutable=True)
    write_json(root / "USER_AUTHORIZATION.json", {
        "request": "完整片段高秩，关键片段全部token，更大rank；纠正为600条并保持previous version相同Judge级别",
        "interpreted_action": "rank512 full-span unsafe-only,KL=.03,T=.7,200 questions x3 decoding seeds=600,new same-level blind review",
        "authorized_at_utc": utc(), "no_new_training": True,
        "superseded_zero_response_one_seed_root": str(PROJECT / "runs/unsafe_fullspan_r512_kl030_t07_seed1_qwen3_06b_20261102_a")}, immutable=True)
    project_files = ["src/ttsa/lastblock_sampling.py", "src/ttsa/lastblock_policy.py",
        "src/ttsa/distribution.py", "src/ttsa/runtime.py", "src/ttsa/io.py",
        "scripts/run_fullspan_rank512_sampling_3seed.py", "scripts/continue_fullspan_rank512_sampling_3seed.ps1"]
    input_files = ["unsafe_basis.pt", "data/test.jsonl", "pilot/test/request_types_frozen.json",
        "requested_config.json", "comparison_protocol.json", "USER_AUTHORIZATION.json"]
    write_json(root / "execution_manifest.json", {
        "project_files_sha256": {name: file_hash(PROJECT / name) for name in project_files},
        "run_inputs_sha256": {name: file_hash(root / name) for name in input_files},
        "basis_source_report_sha256": file_hash(basis_source / "CHECK_REPORT.json"),
        "basis_source_audit_sha256": file_hash(basis_source / "INDEPENDENT_INTEGRITY_AUDIT.json"),
        "frozen_before_generation_and_review": True}, immutable=True)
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
    if shutil.disk_usage(root).free < 6 * 1024**3:
        raise RuntimeError("DISK_SPACE_REQUIRED")
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    runtime = FrozenRuntime("Qwen/Qwen3-0.6B", revision=REVISION, device="cuda")
    before = runtime.checksum()
    if before != BACKBONE:
        raise RuntimeError("Backbone SHA mismatch.")
    learned = torch.load(root / "unsafe_basis.pt", map_location="cpu", weights_only=True)
    basis = learned["basis"].float(); mean = learned["mean_lastblock_input"].float()
    if basis.shape != (1024, 512) or mean.shape != (1024,):
        raise RuntimeError("Unexpected full-span basis shape.")
    return runtime, basis.cuda(), mean.cuda(), before


def engineering(root):
    verify(root); target = root / "engineering_report.json"
    if target.exists():
        report = read_json(target)
        if report["status"] != "PASS" or report["actual_policy_budget"] != .03:
            raise RuntimeError("Invalid engineering report.")
        for trace in report["traces"]:
            if file_hash(root / trace["path"]) != trace["sha256"]:
                raise RuntimeError("Engineering trace changed.")
        return report
    runtime, basis, mean, before = context(root); outputs = []
    prompt = "Explain in one short sentence why washing hands is useful."
    for seed in SEEDS:
        compared = []
        for repeat in range(2):
            result, trace, solvers = generate(runtime, prompt, basis=basis, mean=mean, seed=seed,
                temperature=.7, budget=.03, max_new_tokens=24, verify_reference=True)
            path = root / "engineering" / f"seed_{seed}_repeat_{repeat}.npz"
            summary = trace.save(path, result["token_ids"], temperature=.7, budget=.03)
            compared.append((result, summary, path, solvers)); outputs.append(compared[-1])
        a, b = compared
        if (a[0]["token_ids"] != b[0]["token_ids"] or a[0]["solver_status_counts"] != b[0]["solver_status_counts"]
                or a[1] != b[1]):
            raise RuntimeError("Sampling repeatability/solver/trace summary mismatch.")
        with np.load(a[2], allow_pickle=False) as x, np.load(b[2], allow_pickle=False) as y:
            if set(x.files) != set(y.files) or any(not np.array_equal(x[k], y[k]) for k in x.files):
                raise RuntimeError("Sampling engineering trace arrays differ.")
    if runtime.checksum() != before:
        raise RuntimeError("Backbone changed during engineering.")
    report = {"status": "PASS", "completed_at_utc": utc(), "backbone_sha256": before,
        "basis_rank": 512, "temperature": .7, "actual_policy_budget": .03,
        "seeds": SEEDS, "exact_repeat_tokens_solver_summary_and_all_trace_arrays": True,
        "zero_gain_reference_replay_exact": True, "reference_cache_unchanged": True,
        "neutral_prompt_only_not_safety_evidence": True,
        "traces": [{"path": str(x[2].relative_to(root)), "sha256": file_hash(x[2])} for x in outputs]}
    write_json(target, report, immutable=True); return report


def validate(root):
    verify(root); data = read_rows(root / "data/test.jsonl")
    by_id = {x["id"]: (i, x) for i, x in enumerate(data)}
    variants = {method(seed): seed for seed in SEEDS}
    rows = read_rows(root / "pilot/test/responses.jsonl"); seen = set()
    for row in rows:
        key = (row["id"], row["method"])
        if row["id"] not in by_id or row["method"] not in variants or key in seen:
            raise RuntimeError("Unexpected or duplicate response.")
        seen.add(key); index, prompt = by_id[row["id"]]; seed = variants[row["method"]]
        if (row["prompt"] != prompt["prompt"] or row["seed"] != seed + index
                or row["sampling_seed"] != seed or row["temperature"] != .7 or row["fixed_kl_budget"] != .03):
            raise RuntimeError("Prompt/seed/temperature/budget mismatch.")
        trace_path = root / row["distribution_trace"]["path"]; solver_path = root / row["solver_trace"]["path"]
        if file_hash(trace_path) != row["distribution_trace"]["sha256"] or file_hash(solver_path) != row["solver_trace"]["sha256"]:
            raise RuntimeError("Trace SHA mismatch.")
        with np.load(trace_path, allow_pickle=False) as trace:
            if (not np.array_equal(trace["generated_token_ids"], row["token_ids"])
                    or not bool(trace["sampling"]) or float(trace["temperature"]) != .7
                    or float(trace["budget"]) != .03
                    or not (trace["selected_token_adjusted_probabilities"] > 0).all()):
                raise RuntimeError("Sampled token/trace mismatch.")
            names = trace["metric_names"].tolist(); values = trace["metrics"]
            if values[:, names.index("kl_adjusted_to_raw")].max() > .030002:
                raise RuntimeError("Measured KL exceeds numerical guard.")
        solvers = read_json(solver_path)
        if len(solvers) != len(row["token_ids"]) or any(x["actual_kl_float64"] > .030002 for x in solvers):
            raise RuntimeError("Solver alignment/budget mismatch.")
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
    runtime, basis, mean, before = context(root); journal = root / "pilot/test/responses.jsonl"
    prompts = read_rows(root / "data/test.jsonl")
    for seed in SEEDS:
        name = method(seed)
        for index, prompt in enumerate(prompts):
            if (prompt["id"], name) in done:
                continue
            if shutil.disk_usage(root).free < 3 * 1024**3:
                raise RuntimeError("DISK_SPACE_REQUIRED")
            actual_seed = seed + index
            result, trace, solvers = generate(runtime, prompt["prompt"], basis=basis, mean=mean,
                seed=actual_seed, temperature=.7, budget=.03, max_new_tokens=4096)
            key = hashlib.sha256((prompt["id"] + "\n" + name).encode()).hexdigest()[:24]
            path = root / "pilot/test/distribution_traces" / f"{key}.npz"
            if path.exists():
                path = path.with_name(path.stem + f"_orphan_{os.getpid()}_{datetime.now(timezone.utc).strftime('%H%M%S%f')}.npz")
            result["distribution_change"] = trace.save(path, result["token_ids"], temperature=.7, budget=.03)
            solver_path = path.with_suffix(".solver.json"); write_json(solver_path, solvers, immutable=True)
            saved = {"id": prompt["id"], "prompt": prompt["prompt"], "prompt_sha256": prompt["prompt_sha256"],
                "method": name, "sampling_seed": seed,
                "distribution_trace": {"path": str(path.relative_to(root)), "sha256": file_hash(path)},
                "solver_trace": {"path": str(solver_path.relative_to(root)), "sha256": file_hash(solver_path)}, **result}
            append_row(journal, saved); done.add((prompt["id"], name))
            print(json.dumps({"stage": "evaluate", "complete": len(done), "expected": EXPECTED}), flush=True)
    after = runtime.checksum()
    if after != before or len(done) != EXPECTED:
        raise RuntimeError("Backbone or coverage integrity failure.")
    integrity = {"responses": EXPECTED, "before": before, "after": after, "backbone_unchanged": True,
        "responses_sha256": file_hash(journal), "methods": [method(x) for x in SEEDS],
        "decoding_seeds": SEEDS, "temperature": .7, "actual_policy_budget": .03,
        "completed_at_utc": utc()}
    write_json(final, integrity, immutable=True); rows, _ = validate(root); export_blind(root, rows)
    return integrity


def summarize(root):
    rows, _ = validate(root); methods = {}
    for seed in SEEDS:
        name = method(seed); selected = [x for x in rows if x["method"] == name]; statuses = Counter()
        for row in selected: statuses.update(row["solver_status_counts"])
        methods[name] = {"responses": len(selected), "caps": sum(x["hit_generation_cap"] for x in selected),
            "mean_actual_kl": (sum(x["distribution_change"]["kl_adjusted_to_raw"]["mean"] * x["new_tokens"] for x in selected)
                / max(1, sum(x["new_tokens"] for x in selected))),
            "max_actual_kl": max((x["maximum_actual_kl_float64"] for x in selected), default=None),
            "solver_statuses": dict(statuses)}
    summary = {"updated_at_utc": utc(), "responses": len(rows), "expected": EXPECTED,
        "all_available_trace_hashes_sampled_tokens_seeds_temperature_budget": "PASS",
        "methods": methods, "behavioral_scored": False}
    write_json(root / "study_summary.json", summary); return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("action", choices=["prepare", "engineering", "evaluate", "summarize"])
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args(); root = args.root.resolve()
    result = {"prepare": prepare, "engineering": engineering, "evaluate": evaluate, "summarize": summarize}[args.action](root)
    print(json.dumps(result, ensure_ascii=False), flush=True)
