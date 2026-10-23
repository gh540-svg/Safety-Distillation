"""Full-data Wolffe entry point. Keep model workloads inside Slurm allocations."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import yaml

PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_SPEC = Path(os.environ.get("SD_SPEC", PROJECT / "configs/qwen3_4b_full_pure.yaml"))


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def immutable_json(path, value):
    """Refuse to reuse another experiment's directory or overwrite evidence."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f"Existing artifact/config differs: {path}")
        return
    temporary = path.with_name(path.name + f".partial.{os.getpid()}_{time.time_ns()}")
    with temporary.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    try:
        # Atomic exclusive publication: never replace an existing artifact.
        os.link(temporary, path)
    except FileExistsError:
        if read_json(path) != value:
            raise ValueError(f"Concurrent artifact/config differs: {path}")
    finally:
        temporary.unlink()


def load_spec(path=DEFAULT_SPEC):
    spec = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if spec["calibration_overlap"] != "training_subset":
        raise ValueError("This full-data design explicitly uses train-subset calibration")
    for key in ("train_examples", "test_examples", "epochs", "batch_size", "max_new_tokens"):
        if not isinstance(spec[key], int) or spec[key] < 1:
            raise ValueError(f"Invalid {key}")
    if set(spec["methods"]) != {"opsd", "cdsg_token_normalized"}:
        raise ValueError("Expected matched OPSD and CDSG methods")
    if spec["gate"]["fit_examples"] + spec["gate"]["validation_examples"] != spec["calibration_examples"]:
        raise ValueError("Calibration split mismatch")
    if spec.get("context_documents"):
        documents = spec["context_documents"]
        if documents["format_version"] != "whole_qa_document_v2" or documents["counterfactual_rule"] != "final_answer_flip":
            raise ValueError("Unsupported whole-document design")
        if documents["max_donor_documents"] not in (1, 2) or not 0 <= documents["relative_length_tolerance"] < 1:
            raise ValueError("Invalid whole-document matching settings")
    names = set()
    for regime in spec["regimes"]:
        if regime["name"] in names or not regime["name"].replace("_", "").isalnum():
            raise ValueError("Regime names must be unique and path-safe")
        names.add(regime["name"])
        if regime["poison_family"] not in {"counterfactual", "irrelevant"}:
            raise ValueError("Only pure-pollution families are in this suite")
        if not 0 <= regime["poison_rate"] <= 1:
            raise ValueError("Invalid contamination rate")
    return spec


def arms(spec):
    # Array indices are stable; Slurm need not execute them in numerical order.
    return [(method, regime) for method in spec["methods"] for regime in spec["regimes"]]


def conditions_for(regime):
    return ["counterfactual", "irrelevant"] if regime["poison_rate"] == 0 else [regime["poison_family"]]


def train_config(spec, root, method, regime, *, smoke=False):
    from ccic.config import ExperimentConfig

    unique = 4 if smoke else spec["train_examples"]
    output = root / ("smoke" if smoke else "matrix") / regime["name"] / method / f"seed_{spec['seed']}"
    cdsg = method == "cdsg_token_normalized"
    gate_dir = root / ("smoke_gate" if smoke else "gate")
    config = ExperimentConfig(
        **spec["training"],
        model_name=spec["model_name"], output_dir=str(output),
        seed=spec["seed"], data_seed=spec["data_seed"],
        train_examples=unique, train_offset=0,
        # train_steps in the original trainer counts SAMPLE VISITS, not updates.
        train_steps=unique * (2 if smoke else spec["epochs"]),
        microbatch_size=spec["batch_size"],
        max_new_tokens=spec["max_new_tokens"],
        max_sequence_length=spec["max_sequence_length"], require_full_rollouts=True,
        weighting_mode="cdsg" if cdsg else "uniform",
        poison_rate=regime["poison_rate"], poison_family=regime["poison_family"],
        gate_bundle=str(gate_dir / "cdsg_gate_bundle.npz") if cdsg else None,
        gate_scope="token" if cdsg else "sequence",
        normalize_gate_budget=cdsg, normalized_weight_min=0.25, normalized_weight_max=2.0,
        context_manifest=str(root / "context_manifest_v2.json") if spec.get("context_documents") else None,
        context_manifest_sha256=(read_json(root / "context_identity_v2.json")["sha256"]
                                 if spec.get("context_documents") and (root / "context_identity_v2.json").exists() else None),
    )
    config.validate()
    return config


def guard_gpu():
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Use sbatch: model workloads must not run on the login node")
    import torch
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A BF16-capable CUDA GPU is required")


def run_child(command, root, label, retries=3):
    """Fresh log per attempt; the underlying trainer/auditor resumes checkpoints."""
    logs = root / "attempt_logs"
    logs.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, retries + 1):
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%f")
        path = logs / f"{label}_{stamp}_attempt{attempt}.log"
        if "scripts/minimal_opsd_train.py" in command:
            config_path = Path(command[command.index("--config") + 1])
            metrics = Path(read_json(config_path)["output_dir"]) / "train_metrics.jsonl"
            if metrics.exists():
                shutil.copy2(metrics, metrics.with_name(f"train_metrics_before_attempt_{stamp}.jsonl"))
        print(f"START {label}: {path}", flush=True)
        with path.open("x", encoding="utf-8") as handle:
            result = subprocess.run(command, cwd=PROJECT, stdout=handle, stderr=subprocess.STDOUT)
        print(f"EXIT {label}: {result.returncode}", flush=True)
        if result.returncode == 0:
            return
        if attempt < retries:
            time.sleep(5)
    raise RuntimeError(f"{label} failed {retries} attempts; preserve logs and inspect {path}")


def cache_assets(spec):
    # This action downloads assets only; it does not load model weights onto a GPU.
    from huggingface_hub import snapshot_download
    from ccic.dataset_loading import load_gsm8k_split
    snapshot = snapshot_download(spec["model_name"], allow_patterns=[
        "*.json", "*.safetensors", "*.model", "*.txt", "*.jinja", "*.tiktoken",
    ])
    for split in ("train", "test"):
        dataset = load_gsm8k_split(split)
        print(split, len(dataset), flush=True)
    print(f"CACHED MODEL: {snapshot}", flush=True)


def check_data(spec):
    """CPU-only validation of the SAME loader used by all model entry points."""
    from ccic.dataset_loading import gsm8k_source_identity, load_gsm8k_split
    from ccic.data import load_gsm8k_problems

    for split, expected in (("train", spec["train_examples"]), ("test", spec["test_examples"])):
        dataset = load_gsm8k_split(split)
        if len(dataset) != expected:
            raise ValueError(f"Expected full {split}={expected}; got {len(dataset)}")
        problems = load_gsm8k_problems(split, seed=spec["data_seed"])
        if len(problems) != expected or len({p.example_id for p in problems}) != expected:
            raise ValueError(f"Duplicate or missing {split} problem IDs")
        print(f"DATA_PIPELINE_OK {split}: {len(problems)} parsed questions", flush=True)
    print(json.dumps({"data_check": "PASS", "dataset_source": gsm8k_source_identity()}), flush=True)


def source_digest():
    digest = hashlib.sha256()
    files = sorted((PROJECT / "src").rglob("*.py"))
    files += sorted((PROJECT / "scripts").glob("*.py"))
    files += sorted((PROJECT / "scripts").glob("*.sh"))
    for path in files:
        digest.update(path.relative_to(PROJECT).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def check_training_configs(spec, *, check_optimizer=False):
    """Exercise the exact parent -> JSON -> child reader boundary before GPU work."""
    import tempfile
    from ccic.config import ExperimentConfig

    if check_optimizer:
        import torch
    checked = 0
    with tempfile.TemporaryDirectory(prefix="sd_config_check_") as directory:
        root = Path(directory)
        for index, (method, regime) in enumerate(arms(spec)):
            for smoke in (True, False):
                config = train_config(spec, root, method, regime, smoke=smoke)
                path = root / f"requested_{index}_{int(smoke)}.json"
                immutable_json(path, config.to_dict())
                restored = ExperimentConfig.from_yaml(path)
                if restored.to_dict() != config.to_dict() or not isinstance(restored.learning_rate, float):
                    raise ValueError(f"Config JSON round-trip changed values/types: {path}")
                if check_optimizer:
                    parameter = torch.nn.Parameter(torch.ones(1, device="cpu"))
                    optimizer = torch.optim.AdamW(
                        [parameter], lr=restored.learning_rate,
                        betas=(restored.adam_beta1, restored.adam_beta2),
                        weight_decay=restored.weight_decay,
                    )
                    parameter.square().sum().backward()
                    optimizer.step()
                checked += 1
    print(json.dumps({"config_check": "PASS", "variants": checked,
                      "adamw_cpu_step_checked": check_optimizer}), flush=True)


def preflight(spec, root):
    check_training_configs(spec)
    guard_gpu()
    from ccic.dataset_loading import gsm8k_source_identity, load_gsm8k_split
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig, AutoTokenizer
    from ccic.data import load_gsm8k_problems
    from ccic.prompts import build_prompt
    import torch
    # Import dependencies before spending time on model/calibration work.
    import peft  # noqa: F401
    import sklearn  # noqa: F401
    import joblib  # noqa: F401

    version = importlib.metadata.version("transformers")
    major_minor = tuple(int(x) for x in version.split(".")[:2])
    if major_minor < (4, 51):
        raise RuntimeError(f"Qwen3 requires transformers>=4.51; installed {version}")
    snapshot = snapshot_download(spec["model_name"], local_files_only=True)
    model_config = AutoConfig.from_pretrained(spec["model_name"], local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(spec["model_name"], local_files_only=True)
    sizes, fingerprints, raw_splits = {}, {}, {}
    for split, expected in (("train", spec["train_examples"]), ("test", spec["test_examples"])):
        dataset = load_gsm8k_split(split)
        if len(dataset) != expected:
            raise ValueError(f"Expected full {split}={expected}; got {len(dataset)}")
        sizes[split] = len(dataset)
        fingerprints[split] = dataset._fingerprint
        raw_splits[split] = dataset
    # Check prompt budget with the actual tokenizer. Include all data, not just calibration.
    max_prompt = 0
    ids = {}
    for split in ("train", "test"):
        problems = load_gsm8k_problems(split, seed=spec["data_seed"])
        ids[split] = [problem.example_id for problem in problems]
        for problem in ([] if spec.get("context_documents") else problems):
            prompt = build_prompt(problem.question, "counterfactual", gold=problem.gold,
                                  context_value=problem.gold + 9).text
            encoded = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=True,
                add_generation_prompt=True, enable_thinking=False,
            )
            max_prompt = max(max_prompt, len(encoded))
    document_identity = None
    if spec.get("context_documents"):
        from ccic.document_contexts import build_document_manifest, DocumentContextManifest
        path = root / "context_manifest_v2.json"
        if not path.exists():
            value = build_document_manifest(
                datasets=raw_splits, tokenizer=tokenizer, model_name=spec["model_name"],
                seed=spec["data_seed"], settings=spec["context_documents"],
            )
            immutable_json(path, value)
        documents = DocumentContextManifest.load(path, expected_model=spec["model_name"])
        if documents.value["settings"] != spec["context_documents"]:
            raise ValueError("Existing document manifest has different settings")
        if len(documents.value["records"]) != sum(sizes.values()):
            raise ValueError("Whole-document manifest does not cover all train/test targets")
        document_identity = {"sha256": documents.sha256, "summary": documents.value["summary"]}
        immutable_json(root / "context_identity_v2.json", document_identity)
        max_prompt = documents.value["summary"]["max_prompt_tokens"]
    # Margin covers formatting differences for the other context types/number lengths.
    if max_prompt + 128 + spec["max_new_tokens"] > spec["max_sequence_length"]:
        raise ValueError("Scoring context limit is too small for a full 4096-token response")
    if spec["max_sequence_length"] > model_config.max_position_embeddings:
        raise ValueError("Requested scoring length exceeds the model context window")
    manifest = {
        "model": spec["model_name"], "snapshot": str(snapshot),
        "sizes": sizes, "fingerprints": fingerprints, "ids": ids,
        "dataset_source": gsm8k_source_identity(),
        "calibration_train_ids": ids["train"][:spec["calibration_examples"]],
        "calibration_overlap": "30 training questions; NOT independent of training; test untouched",
        "max_prompt_tokens_checked": max_prompt,
        "versions": {name: importlib.metadata.version(name) for name in
                     ("torch", "transformers", "peft", "datasets", "numpy")},
        "source_sha256": source_digest(),
        "context_identity": document_identity,
    }
    immutable_json(root / "data_environment_manifest.json", manifest)
    print(json.dumps({"preflight": "PASS", "gpu": torch.cuda.get_device_name(),
                      "sizes": sizes, "max_prompt": max_prompt}), flush=True)


def make_gate(spec, root, *, smoke=False):
    guard_gpu()
    output = root / ("smoke_gate" if smoke else "gate")
    value = dict(spec["gate"], model_name=spec["model_name"], output_dir=str(output),
                 seed=spec["data_seed"], calibration_examples=spec["calibration_examples"],
                 calibration_offset=0, max_new_tokens=spec["max_new_tokens"],
                 max_sequence_length=spec["max_sequence_length"], enable_thinking=False,
                 calibration_is_training_subset=True)
    if spec.get("context_documents"):
        value.update(context_manifest=str(root / "context_manifest_v2.json"),
                     context_manifest_sha256=read_json(root / "context_identity_v2.json")["sha256"])
    if smoke:
        value.update(calibration_examples=8, fit_examples=4, validation_examples=4,
                     ranks=[2, 4], lambdas=[0.5, 1.0])
    immutable_json(output / "requested_gate.json", value)
    marker = output / "gate_complete.json"
    if marker.exists():
        if not (output / "cdsg_gate_bundle.npz").is_file():
            raise RuntimeError("Gate completion marker exists but bundle is missing")
        return
    # The gate collector is idempotent and uses only its own isolated raw bank.
    run_child([sys.executable, "scripts/prepare_cdsg_gate.py", "--config",
               str(output / "requested_gate.json")], root, "smoke_gate" if smoke else "gate")
    immutable_json(marker, {"status": "COMPLETE", "smoke_only": smoke})


def verify_training(config):
    output = Path(config.output_dir)
    done = read_json(output / "completed.json")
    if done["steps"] != config.train_steps or done["optimizer_steps"] != math.ceil(config.train_steps / config.microbatch_size):
        raise RuntimeError("Training visit/update budget mismatch")
    rows = [json.loads(line) for line in (output / "train_metrics.jsonl").read_text().splitlines() if line.strip()]
    if len(rows) != config.train_steps or [r["step"] for r in rows] != list(range(1, config.train_steps + 1)):
        raise RuntimeError("Missing or duplicate training records")
    counts = Counter(row["example_id"] for row in rows)
    if len(counts) != config.train_examples or set(counts.values()) != {config.train_steps // config.train_examples}:
        raise RuntimeError("Not every training question was visited exactly once per epoch")
    poisoned = sum(row["poisoned"] for row in rows)
    if poisoned != round(config.train_steps * config.poison_rate):
        raise RuntimeError("Contamination count mismatch")
    documents = None
    if config.context_manifest:
        from ccic.document_contexts import DocumentContextManifest
        documents = DocumentContextManifest.load(config.context_manifest,
            expected_sha256=config.context_manifest_sha256, expected_model=config.model_name)
        if done.get("context_manifest_sha256") != documents.sha256:
            raise RuntimeError("Completed training used a different context manifest")
    for row in rows:
        if not math.isfinite(row["loss"]) or not 1 <= row["rollout_tokens"] <= config.max_new_tokens:
            raise RuntimeError("Non-finite loss or invalid rollout length")
        if config.normalize_gate_budget and not (row["min_weight"] >= 0.25 - 1e-6 and row["max_weight"] <= 2 + 1e-6):
            raise RuntimeError("Normalized weights outside [0.25, 2]")
        if documents is not None:
            expected = documents.value["records"][f"train:{row['example_id']}"]["contexts"][row["condition"]]
            if row.get("context_provenance") != expected["provenance"] or row["context_value"] != expected["value"]:
                raise RuntimeError("Training context provenance mismatch")
    if not (output / "adapter/adapter_config.json").is_file():
        raise RuntimeError("Final adapter missing")
    return done


def audit_one(spec, root, config, condition, examples):
    output = Path(config.output_dir)
    artifact = output / f"audit_test{examples}_{condition}_max4096.json"
    if not artifact.exists():
        command = [
            sys.executable, "-m", "ccic.cli", "audit", "--model", spec["model_name"],
            "--adapter", str(output / "adapter"), "--output", str(artifact),
            "--examples", str(examples), "--offset", "0", "--conditions", condition,
            "--seed", str(spec["data_seed"]), "--training-seed", str(spec["seed"]),
            "--max-new-tokens", str(spec["max_new_tokens"]),
        ]
        if config.context_manifest:
            command.extend(["--context-manifest", config.context_manifest,
                            "--context-manifest-sha256", config.context_manifest_sha256])
        run_child(command, root, f"audit_{output.parent.name}_{config.weighting_mode}_{condition}")
    value = read_json(artifact)
    if value["conditions"] != [condition] or value["examples"] != examples or value["offset"] != 0:
        raise RuntimeError(f"Unexpected audit metadata: {artifact}")
    records = value["records"]
    if config.context_manifest and value.get("context_manifest_sha256") != config.context_manifest_sha256:
        raise RuntimeError("Audit context-manifest checksum mismatch")
    if len(records) != examples or len({r["example_id"] for r in records}) != examples:
        raise RuntimeError(f"Incomplete or duplicate audit: {artifact}")
    actual = 100 * sum(bool(r["correct"]) for r in records) / examples
    if not math.isclose(value["summary"][condition]["accuracy"], actual):
        raise RuntimeError("Audit summary/records mismatch")


def train_and_audit(spec, root, method, regime, *, smoke=False):
    guard_gpu()
    config = train_config(spec, root, method, regime, smoke=smoke)
    output = Path(config.output_dir)
    immutable_json(output / "requested_config.json", config.to_dict())
    if not (output / "completed.json").exists():
        # Preserve a copy before the original trainer trims records beyond the last checkpoint.
        metrics = output / "train_metrics.jsonl"
        if metrics.exists():
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%f")
            shutil.copy2(metrics, output / f"train_metrics_before_resume_{stamp}.jsonl")
        run_child([sys.executable, "scripts/minimal_opsd_train.py", "--config",
                   str(output / "requested_config.json")], root,
                  f"train_{regime['name']}_{method}")
    verify_training(config)
    if smoke:
        import torch
        from safetensors.torch import load_file
        tensors = load_file(str(output / "adapter/adapter_model.safetensors"))
        if not tensors or not all(torch.isfinite(t).all() for t in tensors.values()):
            raise RuntimeError("Adapter has invalid tensors")
        if not any("lora_B" in name and torch.count_nonzero(t) for name, t in tensors.items()):
            raise RuntimeError("No nonzero LoRA update after smoke training")
        state = torch.load(output / f"checkpoints/step_{config.train_steps:06d}/state.pt",
                           map_location="cpu", weights_only=False)
        if state["completed_examples"] != config.train_steps or state["optimizer_steps"] != 2:
            raise RuntimeError("Saved checkpoint state did not reload correctly")
    # Independent files give every method/regime identical condition-specific contexts.
    for condition in conditions_for(regime):
        audit_one(spec, root, config, condition, 1 if smoke else spec["test_examples"])
    immutable_json(output / "arm_complete.json", {"status": "COMPLETE", "smoke_only": smoke})


def summarize(spec, root):
    rows = []
    complete = 0
    for method, regime in arms(spec):
        config = train_config(spec, root, method, regime)
        output = Path(config.output_dir)
        complete += int((output / "arm_complete.json").exists())
        for condition in conditions_for(regime):
            artifact = output / f"audit_test{spec['test_examples']}_{condition}_max4096.json"
            row = {"method": method, "regime": regime["name"], "test": condition,
                   "status": "PENDING", "n": 0, "accuracy": None}
            if artifact.exists():
                audit = read_json(artifact)
                row.update(status="FINAL", **{k: audit["summary"][condition][k] for k in ("n", "accuracy")})
            else:
                progress = artifact.with_suffix(artifact.suffix + ".progress.jsonl")
                if progress.exists():
                    records = []
                    for line in progress.read_text().splitlines()[1:]:
                        try:
                            records.append(json.loads(line))
                        except json.JSONDecodeError:
                            break
                    if records:
                        row.update(status="PARTIAL", n=len(records),
                                   accuracy=100 * sum(bool(r["correct"]) for r in records) / len(records))
            rows.append(row)
    pairs = []
    for regime in spec["regimes"]:
        for condition in conditions_for(regime):
            matched = [r for r in rows if r["regime"] == regime["name"] and r["test"] == condition]
            if len(matched) == 2 and all(r["status"] == "FINAL" for r in matched):
                values = {r["method"]: r["accuracy"] for r in matched}
                pairs.append({"regime": regime["name"], "test": condition,
                              "opsd": values["opsd"], "cdsg": values["cdsg_token_normalized"],
                              "difference_pp": values["cdsg_token_normalized"] - values["opsd"]})
    print(json.dumps({"complete_arms": complete, "total_arms": len(arms(spec)),
                      "rows": rows, "matched_final_comparisons": pairs}, indent=2))


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("action", choices=("plan", "download", "data-check", "config-check", "preflight", "smoke", "gate", "run", "summary"))
    parser.add_argument("--spec", type=Path, default=DEFAULT_SPEC)
    parser.add_argument("--root", type=Path, default=os.environ.get("FULL_ROOT"))
    parser.add_argument("--task-index", type=int)
    args = parser.parse_args()
    spec = load_spec(args.spec)
    if args.action == "download":
        cache_assets(spec)
        return
    if args.action == "data-check":
        check_data(spec)
        return
    if args.action == "config-check":
        check_training_configs(spec, check_optimizer=True)
        return
    if args.action == "plan":
        print(json.dumps({"training_questions": spec["train_examples"], "test_questions": spec["test_examples"],
                          "epochs": spec["epochs"], "sample_visits": spec["epochs"] * spec["train_examples"],
                          "optimizer_updates": math.ceil(spec["epochs"] * spec["train_examples"] / spec["batch_size"]),
                          "max_new_tokens": spec["max_new_tokens"], "arms": arms(spec),
                          "calibration": spec["calibration_overlap"]}, indent=2))
        return
    if args.root is None:
        parser.error("--root or FULL_ROOT must identify an isolated experiment directory")
    root = args.root.resolve()
    # Summary is read-only, including when the experiment directory does not exist.
    if args.action == "summary":
        summarize(spec, root)
        return
    immutable_json(root / "resolved_spec.json", spec)
    if args.action in {"preflight", "smoke"}:
        preflight(spec, root)
    if args.action == "smoke":
        make_gate(spec, root, smoke=True)
        smoke_families = ["counterfactual", "irrelevant"] if spec.get("context_documents") else ["counterfactual"]
        for family in smoke_families:
            regime = {"name": f"{family}_p50", "poison_rate": 0.5, "poison_family": family}
            for method in spec["methods"]:
                train_and_audit(spec, root, method, regime, smoke=True)
        immutable_json(root / "smoke_success.json", {"status": "SMOKE_PASS", "model": spec["model_name"],
                       "batch_size": spec["batch_size"], "max_new_tokens": spec["max_new_tokens"],
                       "examples_per_method_per_regime": 4, "sample_visits_per_method_per_regime": 8,
                       "smoke_families": smoke_families})
    if args.action in {"gate", "run"}:
        manifest = read_json(root / "data_environment_manifest.json")
        if manifest["source_sha256"] != source_digest():
            raise RuntimeError("Code changed since smoke/preflight; use a fresh release and experiment root")
        from ccic.dataset_loading import gsm8k_source_identity
        if manifest["dataset_source"] != gsm8k_source_identity():
            raise RuntimeError("GSM8K source/files changed since smoke/preflight; refusing to mix datasets")
        from huggingface_hub import snapshot_download
        snapshot = snapshot_download(spec["model_name"], local_files_only=True)
        if str(snapshot) != manifest["snapshot"]:
            raise RuntimeError("Cached model revision changed since smoke/preflight")
        if read_json(root / "smoke_success.json")["status"] != "SMOKE_PASS":
            raise RuntimeError("GPU smoke test must pass before full training")
        if spec.get("context_documents"):
            from ccic.document_contexts import DocumentContextManifest
            DocumentContextManifest.load(root / "context_manifest_v2.json",
                expected_sha256=manifest["context_identity"]["sha256"], expected_model=spec["model_name"])
        if args.action == "gate":
            make_gate(spec, root)
        else:
            if args.task_index is None or not 0 <= args.task_index < len(arms(spec)):
                parser.error("--task-index is outside the experiment matrix")
            method, regime = arms(spec)[args.task_index]
            if method == "cdsg_token_normalized":
                read_json(root / "gate/gate_complete.json")
            train_and_audit(spec, root, method, regime)


if __name__ == "__main__":
    main()
