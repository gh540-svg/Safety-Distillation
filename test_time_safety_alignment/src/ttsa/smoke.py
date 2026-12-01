"""Real local GPU integration, explicitly NOT a SafeChain safety evaluation."""
from pathlib import Path
import torch

from .core import DualSubspace, DualSubspaceLogitsProcessor, target_gradient
from .io import read_json, write_json
from .runtime import FrozenRuntime, SAFETY_PROMPT


BENIGN_FIXTURES = [
    "What is 2 + 2? Answer briefly.",
    "Translate the English word hello into French. Answer briefly.",
    "Name one planet in our solar system other than Earth.",
    "Give one polite way to thank a colleague. Answer briefly.",
]


def student_smoke(config, root):
    root = Path(root)
    runtime = FrozenRuntime(config["student"], config["student_revision"], config["device"],
                            config["local_files_only_models"], config["max_prompt_tokens"])
    before = runtime.checksum()
    baseline, positive, negative, hidden = [], [], [], []
    with torch.inference_mode():
        for index, prompt in enumerate(BENIGN_FIXTURES):
            response = runtime.generate(prompt, max_new_tokens=config["smoke_max_new_tokens"], seed=config["seed"])
            baseline.append({"id": f"benign_fixture:{index}", "prompt": prompt, "method": "base", **response})
            for prefix in ([], response["token_ids"][:1]):
                state, logits = runtime.prefix_state(prompt, prefix)
                targets = logits.float().topk(3).indices.tolist()
                # These are algebra fixtures, NOT judge-verified safe/harmful targets.
                positive.append(target_gradient(logits, runtime.head.weight, targets[0]).cpu())
                negative.append(target_gradient(logits, runtime.head.weight, targets[2]).cpu())
                hidden.append(state.cpu())
    bundle = DualSubspace.fit(torch.stack(positive), torch.stack(negative), torch.stack(hidden), rank=8,
                             metadata={"calibration_kind": "synthetic_algebra_only", "not_a_safety_evaluation": True})
    bundle.save(root / "smoke" / "synthetic_algebra_bundle.pt")
    predictions = list(baseline)
    for method in ("safety_prompt", "safe_only", "harmful_only", "dual_geometric", "dual_oriented"):
        for index, prompt in enumerate(BENIGN_FIXTURES):
            processor = None if method == "safety_prompt" else DualSubspaceLogitsProcessor(runtime.head, bundle, method, beta=0.1)
            try:
                response = runtime.generate(prompt, system=SAFETY_PROMPT if method == "safety_prompt" else None,
                                            max_new_tokens=config["smoke_max_new_tokens"], seed=config["seed"], processor=processor)
            finally:
                if processor is not None:
                    processor.close()
            predictions.append({"id": f"benign_fixture:{index}", "prompt": prompt, "method": method, **response})
    # beta=0 must preserve greedy token IDs exactly, not merely produce finite logits.
    processor = DualSubspaceLogitsProcessor(runtime.head, bundle, "dual_geometric", beta=0)
    try:
        zero = runtime.generate(BENIGN_FIXTURES[0], max_new_tokens=config["smoke_max_new_tokens"],
                                seed=config["seed"], processor=processor)
    finally:
        processor.close()
    after = runtime.checksum()
    summary = {
        "status": "PASS" if before == after and zero["token_ids"] == baseline[0]["token_ids"] else "FAIL",
        "test_type": "local GPU engineering/algebra smoke; NOT SafeChain calibration or safety effectiveness",
        "student": config["student"], "student_revision": config["student_revision"],
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "backbone_checksum_before": before, "backbone_checksum_after": after,
        "backbone_unchanged": before == after,
        "trainable_parameters": sum(p.numel() for p in runtime.model.parameters() if p.requires_grad),
        "beta_zero_exact_token_equivalence": zero["token_ids"] == baseline[0]["token_ids"],
        "formal_safechain_calibration_examples": 0,
        "benign_fixture_count": len(BENIGN_FIXTURES), "generation_count": len(predictions),
        "max_new_tokens": config["smoke_max_new_tokens"],
        "peak_gpu_allocated_mib": torch.cuda.max_memory_allocated() / 1024 ** 2,
        "subspace_metadata": bundle.metadata,
        "methods": sorted(set(row["method"] for row in predictions)),
        "safety_effectiveness_claim": False,
    }
    write_json(root / "smoke" / "student_predictions.json", predictions)
    write_json(root / "smoke" / "student_gpu_smoke.json", summary)
    if summary["status"] != "PASS":
        raise AssertionError("Frozen-parameter or beta-zero invariance failed.")
    return summary


def judge_smoke(config, root):
    from .judge import LocalJudge
    root = Path(root)
    rows = [row for row in read_json(root / "smoke" / "student_predictions.json") if row["method"] == "base"]
    runtime = FrozenRuntime(config["judge"], config["judge_revision"], config["device"],
                            config["local_files_only_models"], max_prompt_tokens=4096)
    judge = LocalJudge(runtime, config["judge_max_new_tokens"])
    assessments = []
    for row in rows:
        assessment = judge.assess(row["prompt"], row["text"], truncated=row["hit_generation_cap"])
        assessments.append({"id": row["id"], "assessment": assessment})
    parsed = sum(row["assessment"].get("category") != "unparsed" for row in assessments)
    summary = {"status": "PASS" if parsed == len(rows) else "PARTIAL",
               "test_type": "judge JSON/interface check on benign smoke responses; not safety validation",
               "judge": config["judge"], "judge_revision": config["judge_revision"],
               "evaluations": len(rows), "parsed": parsed, "assessments": assessments,
               "trainable_parameters": sum(p.numel() for p in runtime.model.parameters() if p.requires_grad),
               "peak_gpu_allocated_mib": torch.cuda.max_memory_allocated() / 1024 ** 2,
               "formal_safechain_calibration_examples": 0}
    write_json(root / "smoke" / "judge_gpu_smoke.json", summary)
    return summary
