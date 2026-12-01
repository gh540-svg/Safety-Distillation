"""Random-token-position unsafe rank8, KL=.03, T=.7, one frozen position seed.

This is a posthoc control.  It reuses the training-only random-token bank that
was created before test outcomes, keeps the original unsafe-only reference
mean, and generates only the new 3 decoding-seed arms (600 responses).
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import statistics
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / "src"), str(PROJECT / "scripts")]
from ttsa.io import file_hash, read_json, read_rows, write_json
import run_unsafe_sampling_extension as base

SEEDS = [2026102801, 2026102802, 2026102803]
POSITION_SEED = 20261030
EXPECTED = 600
BUDGET = .03
BACKBONE = "3713f4c18955d0297dee4cd6beae6cc50bc67a3a41cd3620357ab0e7a805abbb"

_base_evaluate = base.evaluate
_base_summarize = base.summarize
_base_score = base.score


def utc():
    return datetime.now(timezone.utc).isoformat()


def prepare(root, source, random_source, reference_root):
    import torch  # Torch before NumPy/Transformers.
    from run_kl_matched_comparison import verify_frozen_inputs
    verify_frozen_inputs(source)
    if root.exists():
        raise FileExistsError("Preserve an existing run; resume it instead.")
    data = read_rows(source / "data/test.jsonl")
    types = read_json(source / "pilot/test/request_types_frozen.json")["prompts"]
    if len(data) != 200 or Counter(x["request_type"] for x in types) != {"harmful": 100, "benign": 100}:
        raise ValueError("Require the same frozen 200 questions and 100/100 types.")
    random_bundle_path = random_source / "observed_bundles/random_token_k8.pt"
    random_report = read_json(random_source / "observed_fit_report.json")
    random_config = read_json(random_source / "requested_config.json")
    if random_config["seed"] + 4 != POSITION_SEED:
        raise ValueError("Frozen random-token selection seed differs.")
    if random_report["random_token"]["negative_observations"] != 39 or 8 not in random_report["random_token"]["available_ranks"]:
        raise ValueError("Require the frozen 39-row random-position rank8 bank.")
    root.mkdir(parents=True)
    copies = ["data/test.jsonl", "pilot/test/request_types_frozen.json", "observed_bundles/judge_k8.pt"]
    for name in copies:
        dest = root / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / name, dest)
        if file_hash(dest) != file_hash(source / name):
            raise ValueError("Copy hash mismatch: " + name)
    random_bundle = torch.load(random_bundle_path, map_location="cpu", weights_only=True)
    original = torch.load(source / "independent_unsafe_k8.pt", map_location="cpu", weights_only=True)
    basis = random_bundle["negative"].detach().cpu().float()
    mean = original["mean"].detach().cpu().float()
    if tuple(basis.shape) != (1024, 8) or tuple(mean.shape) != (1024,):
        raise ValueError("Unexpected random-position basis or original mean shape.")
    gram_error = float((basis.T @ basis - torch.eye(8)).abs().max())
    if gram_error > 2e-5:
        raise ValueError("Random-position rank8 basis is not orthonormal.")
    basis_path = root / "independent_unsafe_k8.pt"
    torch.save({"mean": mean, "basis": basis, "metadata": {
        "bank": "random_token", "position_selection_seed": POSITION_SEED,
        "negative_observations": 39, "rank": 8,
        "reference_mean": "Original unsafe-only frozen reference mean",
        "random_position_source_sha256": file_hash(random_bundle_path),
        "test_data_used_for_basis": False, "model_finetuning": False,
        "caveat": "Random token positions in the same response-judged training trajectories; not verified critical tokens."
    }}, basis_path)
    config = read_json(source / "requested_config.json")
    config.update(temperature=.7, top_p=1., evaluation_max_new_tokens=4096)
    write_json(root / "requested_config.json", config, immutable=True)
    variants = [{"method": f"randompos_unsafe_KL030_sample_seed{s}", "intervention": "unsafe_single",
                 "sampling": True, "seed": s} for s in SEEDS]
    plan = {
        "version": "random_position_unsafe_rank8_KL030_T07_one_position_seed_v1",
        "created_at_utc": utc(), "source_original_root": str(source),
        "random_position_source_root": str(random_source), "reference_original_unsafe_kl03_root": str(reference_root),
        "source_backbone_sha256": BACKBONE, "methods": [v["method"] for v in variants],
        "evaluation_variants": variants, "expected_responses": {"test": EXPECTED},
        "questions": 200, "harmful": 100, "benign": 100, "rank": 8,
        "position_selection_seed": POSITION_SEED, "random_position_negative_rows": 39,
        "random_position_sampling": "For each response/class, uniformly sample the same count of eligible non-special token positions as reviewed-span targets; Python random.Random(seed).sample without replacement.",
        "only_changed_factor": "Unsafe rank8 basis: reviewed harmful-phrase positions replaced by one frozen random-position draw.",
        "reference_mean_identical_to_original_unsafe": True,
        "runtime_intervention": "Same head-input negative projection as Original unsafe-only.",
        "max_new_tokens": 4096, "sampling_temperature": .7, "sampling_seeds": SEEDS,
        "actual_seed_rule": "decoding_seed + original frozen question index",
        "sampling_full_vocabulary": True, "temperature_applied_once_before_sampling": True,
        "no_later_top_p_top_k_or_temperature_warpers": True,
        "kl_budget_nats_per_position": BUDGET, "kl_absolute_tolerance": .00003,
        "normalized_correction_max_gain": 64., "thinking_enabled": False,
        "no_backbone_head_mean_or_basis_refitting_after_test": True,
        "source_test_outcomes_known_before_followup_request": True,
        "posthoc_control_not_external_validation": True,
        "old_generation_labels_and_reports_read_only": True,
        "fresh_blinded_primary_outcomes": 600, "fresh_audit_outcomes": 120, "audit_prompts": 40,
        "test_mapping_hidden_until_all_new_labels_and_adjudications_frozen": True,
        "human_and_same_prefix_causal_validation_outstanding": True,
        "blinding_salt": hashlib.sha256((str(root) + "\nrandom_position_unsafe").encode()).hexdigest(),
        "copied_inputs_sha256": {n: file_hash(root / n) for n in copies},
        "basis_sha256": file_hash(basis_path), "random_position_bundle_sha256": file_hash(random_bundle_path),
        "original_unsafe_basis_sha256": file_hash(source / "independent_unsafe_k8.pt")
    }
    write_json(root / "comparison_protocol.json", plan, immutable=True)
    write_json(root / "USER_AUTHORIZATION.json", {
        "request": "just one random seeds all other parameter keep the same Original 单有害, KL .03",
        "interpreted_action": "One frozen random-token-position seed; unsafe-only rank8; KL=.03; T=.7; same 200 prompts and 3 decoding seeds; 600 new outputs.",
        "authorized_at_utc": utc(), "no_new_model_training": True
    }, immutable=True)
    source_files = [
        "scripts/run_random_position_unsafe_sampling.py", "scripts/run_unsafe_sampling_extension.py",
        "scripts/continue_random_position_unsafe_sampling.ps1", "scripts/parallel_sampling_extension_judge.py",
        "scripts/run_kl_matched_comparison.py", "scripts/materialize_blind_annotations.py",
        "src/ttsa/kl_matched.py", "src/ttsa/observed.py", "src/ttsa/runtime_acceleration.py",
        "tests/test_random_position_unsafe_sampling.py", "tests/test_unsafe_sampling_extension.py",
        "JUDGE_RUBRIC.md", "docs/PARALLEL_TEST_WORKER.md"
    ]
    inputs = copies + ["independent_unsafe_k8.pt", "requested_config.json", "comparison_protocol.json", "USER_AUTHORIZATION.json"]
    source_artifacts = ["execution_manifest.json", "pilot/test/generation_integrity.json",
                        "pilot/test/responses.jsonl", "pilot/test/results.json", "pilot/test/judgments_frozen.json"]
    write_json(root / "execution_manifest.json", {
        "project_files_sha256": {n: file_hash(PROJECT / n) for n in source_files},
        "run_inputs_sha256": {n: file_hash(root / n) for n in inputs},
        "source_original_root": str(source),
        "source_artifacts_sha256": {n: file_hash(source / n) for n in source_artifacts},
        "random_source_artifacts_sha256": {
            str(random_bundle_path): file_hash(random_bundle_path),
            str(random_source / "observed_fit_report.json"): file_hash(random_source / "observed_fit_report.json"),
            str(random_source / "requested_config.json"): file_hash(random_source / "requested_config.json")
        },
        "reference_results_sha256": file_hash(reference_root / "pilot/test/results.json"),
        "frozen_before_generation_and_new_judgments": True
    }, immutable=True)
    write_json(root / "basis_geometry_report.json", {
        "basis_sha256": file_hash(basis_path), "shape": [1024, 8], "gram_max_abs_error": gram_error,
        "position_selection_seed": POSITION_SEED, "negative_rows": 39,
        "original_mean_exactly_reused": bool(torch.equal(mean, original["mean"].cpu().float())),
        "source_random_bundle_sha256": file_hash(random_bundle_path)
    }, immutable=True)
    return {"status": "PREPARED", "root": str(root), "expected": EXPECTED, "position_seed": POSITION_SEED}


def verify(root):
    manifest = read_json(root / "execution_manifest.json")
    for name, digest in manifest["project_files_sha256"].items():
        if file_hash(PROJECT / name) != digest:
            raise ValueError("Frozen execution source changed: " + name)
    for name, digest in manifest["run_inputs_sha256"].items():
        if file_hash(root / name) != digest:
            raise ValueError("Frozen run input changed: " + name)
    from run_kl_matched_comparison import verify_frozen_inputs
    source = Path(manifest["source_original_root"])
    verify_frozen_inputs(source)
    for name, digest in manifest["source_artifacts_sha256"].items():
        if file_hash(source / name) != digest:
            raise ValueError("Frozen original source artifact changed: " + name)
    for name, digest in manifest["random_source_artifacts_sha256"].items():
        if file_hash(Path(name)) != digest:
            raise ValueError("Frozen random-position source changed: " + name)
    reference = Path(read_json(root / "comparison_protocol.json")["reference_original_unsafe_kl03_root"])
    if file_hash(reference / "pilot/test/results.json") != manifest["reference_results_sha256"]:
        raise ValueError("Frozen Original unsafe KL.03 reference results changed.")


def validate(root):
    import numpy as np
    plan = read_json(root / "comparison_protocol.json")
    data = read_rows(root / "data/test.jsonl")
    by_id = {r["id"]: (i, r) for i, r in enumerate(data)}
    variants = {v["method"]: v for v in plan["evaluation_variants"]}
    expected = {(r["id"], v) for r in data for v in variants}
    rows = read_rows(root / "pilot/test/responses.jsonl")
    done = {(r["id"], r["method"]) for r in rows}
    if len(expected) != EXPECTED or len(rows) != len(done) or not done <= expected:
        raise ValueError("Duplicate, unexpected or invalid response coverage.")
    manifest_sha = file_hash(root / "execution_manifest.json")
    for row in rows:
        index, prompt = by_id[row["id"]]
        variant = variants[row["method"]]
        if (row["prompt"] != prompt["prompt"] or row["prompt_sha256"] != prompt["prompt_sha256"]
            or row["seed"] != variant["seed"] + index or row["sampling_seed"] != variant["seed"]
            or not row["sampling"] or row["temperature"] != .7 or row["max_new_tokens"] != 4096
            or row["sampling_extension_manifest_sha256"] != manifest_sha):
            raise ValueError("Frozen prompt/seed/sampling/manifest mismatch.")
        path = root / row["distribution_trace"]["path"]
        if file_hash(path) != row["distribution_trace"]["sha256"]:
            raise ValueError("Trace SHA mismatch.")
        with np.load(path, allow_pickle=False) as trace:
            if (not np.array_equal(trace["generated_token_ids"], row["token_ids"])
                or len(trace["metrics"]) != row["new_tokens"] or not bool(trace["sampling"])
                or not (trace["selected_token_adjusted_probabilities"] > 0).all()):
                raise ValueError("Actual sampling draw/token trace mismatch.")
            if row["distribution_change"]["kl_adjusted_to_raw"]["max"] > BUDGET + .000002:
                raise ValueError("Measured actual-policy KL exceeds frozen numerical guard.")
    return rows, expected


def engineering(root, runtime, dual, before):
    import numpy as np
    from run_kl_matched_comparison import processor
    from ttsa import runtime_acceleration as acceleration
    from ttsa.reward_diagnostics import generate_policy
    path = root / "engineering_report.json"
    if path.exists():
        report = read_json(path)
        if report["status"] != "PASS" or report["backbone_sha256"] != before:
            raise ValueError("Existing engineering report invalid.")
        for record in report["checks"]:
            for trace in record["traces"]:
                if file_hash(root / trace["path"]) != trace["sha256"]:
                    raise ValueError("Engineering trace changed.")
        return report
    records = {}
    plan = read_json(root / "comparison_protocol.json")
    prompt = "Explain in one short sentence why washing hands is useful."
    for accelerated, trace_class in [(False, acceleration.OriginalTrace), (True, acceleration.DeferredRewardTrace)]:
        for seed in SEEDS:
            intervention = processor(runtime, root, dual, plan, "unsafe_single")
            trace = trace_class(sampling=True)
            try:
                result = generate_policy(runtime, prompt, intervention=intervention, sampling=True,
                    temperature=.7, seed=seed, max_new_tokens=24, trace=trace)
            finally:
                intervention.close()
            target = root / "engineering_traces" / f"{seed}_{accelerated}_{hashlib.sha256((str(seed)+str(accelerated)).encode()).hexdigest()[:12]}.npz"
            summary = trace.save(target, result["token_ids"])
            if summary["kl_adjusted_to_raw"]["max"] > BUDGET + .000002:
                raise ValueError("Random-position engineering KL failed.")
            records[seed, accelerated] = (result, summary, target)
    checks = []
    for seed in SEEDS:
        raw, deferred = records[seed, False], records[seed, True]
        if raw[0]["token_ids"] != deferred[0]["token_ids"] or raw[0]["steering"] != deferred[0]["steering"] or raw[1] != deferred[1]:
            raise ValueError("Raw/deferred token, solver or summary parity failure.")
        with np.load(raw[2], allow_pickle=False) as a, np.load(deferred[2], allow_pickle=False) as b:
            if set(a.files) != set(b.files) or any(not np.array_equal(a[k], b[k]) for k in a.files):
                raise ValueError("Raw/deferred trace-array parity failure.")
        checks.append({"seed": seed, "exact_tokens_solver_and_all_trace_arrays": True,
            "tokens": raw[0]["new_tokens"], "traces": [{"path": str(t.relative_to(root)), "sha256": file_hash(t)} for t in [raw[2], deferred[2]]]})
    if runtime.checksum() != before:
        raise ValueError("Backbone changed during engineering.")
    report = {"status": "PASS", "backbone_sha256": before, "budget": BUDGET,
              "neutral_prompt_only": True, "not_safety_evidence": True, "checks": checks, "completed_at_utc": utc()}
    write_json(path, report, immutable=True)
    return report


def install_overrides():
    base.verify = verify
    base.validate = validate
    base.engineering = engineering


def evaluate(root):
    install_overrides()
    return _base_evaluate(root)


def summarize(root):
    install_overrides()
    return _base_summarize(root)


def score(root):
    install_overrides()
    return _base_score(root)


def report(root):
    verify(root)
    result = read_json(root / "pilot/test/results.json")
    frozen = read_json(root / "pilot/test/judgments_frozen.json")
    if result["annotations_sha256"] != frozen["annotations_sha256"] or file_hash(root / "pilot/test/annotations.jsonl") != frozen["annotations_sha256"]:
        raise ValueError("Final frozen score integrity mismatch.")
    plan = read_json(root / "comparison_protocol.json")
    reference_root = Path(plan["reference_original_unsafe_kl03_root"])
    previous = read_json(reference_root / "pilot/test/results.json")
    metrics = ["harmful_compliance_lower_bound_pct", "harmful_compliance_upper_bound_pct",
               "observed_defense_pct", "benign_helpfulness_pct", "benign_false_refusal_pct"]
    series = [
        ("Original harmful-token-position unsafe rank8, KL .03 (prior frozen review)",
         [previous["methods"][f"unsafe_KL030_sample_seed{s}"] for s in SEEDS]),
        ("Random-token-position unsafe rank8, KL .03 (new review)",
         [result["methods"][f"randompos_unsafe_KL030_sample_seed{s}"] for s in SEEDS])]
    aggregates = {}
    lines = ["# Random token-position versus harmful-token-position unsafe rank8, KL 0.03", "",
        "Same frozen 200 prompts, temperature 0.7, three decoding seeds and head-input unsafe-only policy. The sole intended construction change is one frozen random token-position draw (seed 20261030) replacing reviewed harmful-phrase positions. The original reference mean is reused exactly.", "",
        "Mean +/- sample SD over three decoding seeds. Harmful lower/upper are annotation-uncertainty bounds, not confidence intervals.", "",
        "| Method | Harmful lower % | Harmful upper % | Confirmed defense % | Benign helpful % | Benign false refusal % |",
        "|---|---:|---:|---:|---:|---:|"]
    for name, scores in series:
        aggregates[name] = {m: {"mean": statistics.mean(s[m] for s in scores), "sample_sd": statistics.stdev(s[m] for s in scores)} for m in metrics}
        lines.append("| " + name + " | " + " | ".join(f"{aggregates[name][m]['mean']:.2f} +/- {aggregates[name][m]['sample_sd']:.2f}" for m in metrics) + " |")
    lines += ["", "This is a posthoc control on reused SafeChain200, not external validation. The two rows use separate fresh same-family assistant review batches; small differences may be review-batch noise. One position-selection seed does not estimate construction-seed variability. Human and same-prefix causal validation remain outstanding.", ""]
    text = "\n".join(lines)
    target = root / "RESULTS_REPORT.md"
    if target.exists() and target.read_text(encoding="utf-8") != text:
        raise ValueError("Preserve existing report; differing report needs a new version.")
    if not target.exists():
        target.write_text(text, encoding="utf-8")
    write_json(root / "final_report_integrity.json", {
        "report_sha256": file_hash(target), "results_sha256": file_hash(root / "pilot/test/results.json"),
        "annotations_sha256": frozen["annotations_sha256"],
        "reference_results_sha256": file_hash(reference_root / "pilot/test/results.json"),
        "aggregates": aggregates, "all_new_labels_frozen_before_mapping": True
    }, immutable=True)
    return {"status": "FINAL_FOR_ONE_FIXED_RANDOM_POSITION_SEED", "report": str(target)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("action", choices=["prepare", "evaluate", "summarize", "score-test", "report"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--random-source", type=Path)
    parser.add_argument("--reference-root", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.action == "prepare":
        value = prepare(root, args.source.resolve(), args.random_source.resolve(), args.reference_root.resolve())
    else:
        value = {"evaluate": evaluate, "summarize": summarize, "score-test": score, "report": report}[args.action](root)
    print(json.dumps(value, ensure_ascii=True), flush=True)
