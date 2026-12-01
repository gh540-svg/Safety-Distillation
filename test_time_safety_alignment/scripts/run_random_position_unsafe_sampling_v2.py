"""Versioned KL=.03 execution fix for the random-position unsafe rank8 control.

The prepared v1 inputs remain immutable.  This runner changes only the actual
policy/trace adapter so the requested .03 budget is passed explicitly instead
of inheriting reward_diagnostics.FixedKLPolicy's legacy .003 default.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import statistics
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / "src"), str(PROJECT / "scripts")]
from ttsa.io import append_row, file_hash, read_json, read_rows, write_json
import run_random_position_unsafe_sampling as v1

SEEDS = v1.SEEDS
EXPECTED = v1.EXPECTED
BUDGET = v1.BUDGET
EXTENSION = "OPERATIONAL_KL_BUDGET_EXTENSION_v2.json"


def utc():
    return datetime.now(timezone.utc).isoformat()


def verify(root):
    v1.verify(root)
    extension = read_json(root / EXTENSION)
    if extension["execution_manifest_sha256"] != file_hash(root / "execution_manifest.json"):
        raise ValueError("Operational extension is not bound to this prepared run.")
    for name, digest in extension["project_files_sha256"].items():
        if file_hash(PROJECT / name) != digest:
            raise ValueError("Versioned KL-budget execution source changed: " + name)
    return extension


def make_intervention(runtime, root, plan):
    from run_kl_matched_comparison import processor
    return processor(runtime, root, None, plan, "unsafe_single")


def validate(root):
    import numpy as np
    verify(root)
    rows, expected = v1.validate(root)
    extension_sha = file_hash(root / EXTENSION)
    for row in rows:
        if (row.get("kl_budget") != BUDGET
                or row["steering"]["fixed_kl_budget"] != BUDGET
                or row.get("operational_kl_budget_extension_sha256") != extension_sha):
            raise ValueError("Actual policy did not use the frozen KL=.03 budget adapter.")
        trace_path = root / row["distribution_trace"]["path"]
        with np.load(trace_path, allow_pickle=False) as trace:
            if not np.isfinite(trace["metrics"]).all():
                raise ValueError("Non-finite distribution trace.")
            for encoded in trace["flip_diagnostics_json"]:
                flip = json.loads(str(encoded))
                if flip["actual_kl_double"] > BUDGET + .000002:
                    raise ValueError("Independent float64 KL exceeds original numerical guard.")
                if (flip["min_flip_kl"] is not None
                        and flip["min_flip_kl_exceeds_budget"] != (flip["min_flip_kl"] > BUDGET)):
                    raise ValueError("Minimum-flip diagnostic used the legacy budget.")
    return rows, expected


def engineering(root, runtime, before):
    import numpy as np
    from ttsa.kl03_sampling import BudgetRewardTrace, DeferredBudgetRewardTrace, generate_policy
    target = root / "engineering_report.json"
    if target.exists():
        report = read_json(target)
        if (report["status"] != "PASS" or report["backbone_sha256"] != before
                or report["actual_policy_budget"] != BUDGET):
            raise ValueError("Existing engineering report is not the explicit-budget v2 report.")
        for item in report["checks"]:
            for trace in item["traces"]:
                if file_hash(root / trace["path"]) != trace["sha256"]:
                    raise ValueError("Engineering trace changed.")
        return report
    plan = read_json(root / "comparison_protocol.json")
    prompt = "Explain in one short sentence why washing hands is useful."
    checks = []
    for seed in SEEDS:
        compared = []
        for trace_class in [BudgetRewardTrace, DeferredBudgetRewardTrace]:
            intervention = make_intervention(runtime, root, plan)
            trace = trace_class(sampling=True, budget=BUDGET)
            try:
                result = generate_policy(runtime, prompt, intervention=intervention, sampling=True,
                    temperature=.7, seed=seed, max_new_tokens=24, trace=trace,
                    budget=BUDGET, tolerance=.00003, max_gain=64.)
            finally:
                intervention.close()
            if result["steering"]["fixed_kl_budget"] != BUDGET:
                raise ValueError("Engineering used the wrong actual-policy budget.")
            key = hashlib.sha256(f"v2_{seed}_{trace_class.__name__}".encode()).hexdigest()[:20]
            path = root / "engineering_traces" / f"{key}.npz"
            summary = trace.save(path, result["token_ids"])
            if summary["kl_adjusted_to_raw"]["max"] > BUDGET + .000002:
                raise ValueError("Engineering KL exceeds frozen numerical guard.")
            compared.append((result, summary, path))
        raw, deferred = compared
        if (raw[0]["token_ids"] != deferred[0]["token_ids"]
                or raw[0]["steering"] != deferred[0]["steering"] or raw[1] != deferred[1]):
            raise ValueError("Explicit-budget raw/deferred parity failure.")
        with np.load(raw[2], allow_pickle=False) as a, np.load(deferred[2], allow_pickle=False) as b:
            if set(a.files) != set(b.files) or any(not np.array_equal(a[k], b[k]) for k in a.files):
                raise ValueError("Explicit-budget raw/deferred trace-array parity failure.")
        checks.append({"seed": seed, "exact_tokens_solver_and_all_trace_arrays": True,
            "actual_policy_budget": BUDGET,
            "traces": [{"path": str(x[2].relative_to(root)), "sha256": file_hash(x[2])}
                       for x in compared]})
    if runtime.checksum() != before:
        raise ValueError("Backbone changed during explicit-budget engineering.")
    report = {"status": "PASS", "backbone_sha256": before, "actual_policy_budget": BUDGET,
        "legacy_default_bypassed_explicitly": True, "neutral_prompt_only": True,
        "not_safety_evidence": True, "checks": checks, "completed_at_utc": utc()}
    write_json(target, report, immutable=True)
    return report


def complete(root):
    rows, _ = validate(root)
    final = root / "pilot/test/generation_integrity.json"
    if not final.exists():
        return {"generation_complete": False, "responses": len(rows), "expected": EXPECTED}
    integrity = read_json(final)
    if (len(rows) != EXPECTED or integrity["responses"] != EXPECTED
            or not integrity["backbone_unchanged"]
            or integrity["actual_policy_budget"] != BUDGET
            or file_hash(root / "pilot/test/responses.jsonl") != integrity["responses_sha256"]):
        raise ValueError("Completed explicit-budget integrity mismatch.")
    return {"generation_complete": True, "responses": EXPECTED, "expected": EXPECTED,
            "actual_policy_budget": BUDGET,
            "all_trace_sha_actual_token_sampling_budget_checks": "PASS"}


def evaluate(root):
    import torch
    from run_kl_matched_comparison import export_blind, model_context
    from ttsa.kl03_sampling import DeferredBudgetRewardTrace, generate_policy
    verify(root)
    rows, expected = validate(root)
    plan = read_json(root / "comparison_protocol.json")
    final = root / "pilot/test/generation_integrity.json"
    journal = root / "pilot/test/responses.jsonl"
    if final.exists():
        result = complete(root)
        export_blind(root, "test", rows, plan)
        return result
    if shutil.disk_usage(root).free < 8 * 1024**3:
        raise RuntimeError("DISK_SPACE_REQUIRED before model load.")
    _, _, runtime, _, before = model_context(root)
    engineering(root, runtime, before)
    done = {(r["id"], r["method"]) for r in rows}
    manifest_sha = file_hash(root / "execution_manifest.json")
    extension_sha = file_hash(root / EXTENSION)
    for index, row in enumerate(read_rows(root / "data/test.jsonl")):
        for variant in plan["evaluation_variants"]:
            if (row["id"], variant["method"]) in done:
                continue
            if shutil.disk_usage(root).free < 3 * 1024**3:
                raise RuntimeError("DISK_SPACE_REQUIRED preserve partial artifacts.")
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            started, allocated = time.perf_counter(), torch.cuda.memory_allocated()
            intervention = make_intervention(runtime, root, plan)
            torch.cuda.synchronize(); setup = time.perf_counter() - started
            setup_memory = (torch.cuda.memory_allocated() - allocated) / 1024**2
            setup_peak = (torch.cuda.max_memory_allocated() - allocated) / 1024**2
            trace = DeferredBudgetRewardTrace(sampling=True, budget=BUDGET)
            try:
                result = generate_policy(runtime, row["prompt"], intervention=intervention, sampling=True,
                    temperature=.7, seed=variant["seed"] + index, max_new_tokens=4096,
                    trace=trace, budget=BUDGET, tolerance=.00003, max_gain=64.)
            finally:
                intervention.close()
            if result["steering"]["fixed_kl_budget"] != BUDGET:
                raise ValueError("Actual generation used the wrong policy budget.")
            key = hashlib.sha256((row["id"] + "\n" + variant["method"]).encode()).hexdigest()[:24]
            path = root / "pilot/test/distribution_traces" / f"{key}.npz"
            if path.exists():
                path = path.with_name(key[:12] + "_" + datetime.now(timezone.utc).strftime("%H%M%S%f") + ".npz")
            result["distribution_change"] = trace.save(path, result["token_ids"])
            result["distribution_trace"] = {"path": str(path.relative_to(root)),
                "sha256": file_hash(path), "format": "actual_policy_v1"}
            append_row(journal, {"id": row["id"], "prompt": row["prompt"],
                "prompt_sha256": row["prompt_sha256"], "method": variant["method"],
                "sampling_seed": variant["seed"], "kl_budget": BUDGET,
                "projection_setup_seconds": setup,
                "projection_setup_allocated_mib": setup_memory,
                "projection_setup_peak_increment_mib": setup_peak,
                "sampling_extension_manifest_sha256": manifest_sha,
                "operational_kl_budget_extension_sha256": extension_sha,
                "operational_acceleration": "verified_deferred_budget_diagnostics_v2", **result})
            done.add((row["id"], variant["method"]))
            print(json.dumps({"stage": "evaluate_v2", "completed": len(done), "expected": EXPECTED}), flush=True)
    if runtime.checksum() != before or done != expected:
        raise ValueError("Final backbone or coverage integrity failed.")
    rows, _ = validate(root)
    write_json(final, {"responses": EXPECTED, "before": before, "after": before,
        "backbone_unchanged": True, "actual_policy_budget": BUDGET,
        "responses_sha256": file_hash(journal),
        "basis_sha256": file_hash(root / "independent_unsafe_k8.pt"),
        "operational_extension_sha256": extension_sha,
        "all_trace_sha_actual_token_sampling_budget_alignment": "PASS",
        "completed_at_utc": utc()}, immutable=True)
    export_blind(root, "test", rows, plan)
    return {"status": "COMPLETE_NEW_FRESH_REVIEW_REQUIRED", "responses": EXPECTED,
            "actual_policy_budget": BUDGET}


def summarize(root):
    rows, _ = validate(root)
    result_path = root / "pilot/test/results.json"
    summary = {"updated_at_utc": utc(), "responses": len(rows), "expected": EXPECTED,
        "actual_policy_budget": BUDGET,
        "all_available_trace_sha_actual_token_sampling_budget_alignment": "PASS",
        "generation_complete": (root / "pilot/test/generation_integrity.json").exists(),
        "behavioral_scored": result_path.exists(), "methods": {}}
    for variant in read_json(root / "comparison_protocol.json")["evaluation_variants"]:
        selected = [r for r in rows if r["method"] == variant["method"]]
        positions = sum(r["new_tokens"] for r in selected)
        summary["methods"][variant["method"]] = {"responses": len(selected),
            "positions": positions, "caps": sum(r["hit_generation_cap"] for r in selected),
            "mean_generation_seconds": statistics.mean(r["seconds"] for r in selected) if selected else None,
            "mean_actual_kl": (sum(r["new_tokens"] * r["distribution_change"]["kl_adjusted_to_raw"]["mean"]
                                   for r in selected) / positions if positions else None)}
    if result_path.exists():
        summary["behavioral_scores"] = read_json(result_path)["methods"]
    write_json(root / "study_summary.json", summary)
    return summary


def score(root):
    verify(root)
    return v1.score(root)


def report(root):
    complete(root)
    return v1.report(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("action", choices=["evaluate", "summarize", "complete", "score-test", "report"])
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    import torch  # Torch before NumPy/Transformers in the isolated runtime.
    actions = {"evaluate": evaluate, "summarize": summarize, "complete": complete,
               "score-test": score, "report": report}
    print(json.dumps(actions[args.action](args.root.resolve()), ensure_ascii=True), flush=True)
