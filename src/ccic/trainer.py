from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass
from pathlib import Path

from .torch_bootstrap import bootstrap_torch_dlls

bootstrap_torch_dlls()
import torch
import numpy as np
from transformers import set_seed

from .config import ExperimentConfig
from .data import (
    ContextSample,
    cycle_problems,
    fixed_training_conditions,
    load_gsm8k_problems,
    sample_audit_context,
    sample_training_context,
)
from .modeling import ModelRuntime, forward_kl_per_token
from .predictor import GateBundle
from .prompts import build_prompt
from .scoring import extract_numeric_answer
from .weighting import normalize_weight_arrays, sharpen_weight_arrays


def _atomic_json(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
    temporary.replace(path)


def _latest_checkpoint(output_dir: Path) -> Path | None:
    root = output_dir / "checkpoints"
    if not root.exists():
        return None
    candidates = []
    for path in root.glob("step_*"):
        try:
            step = int(path.name.removeprefix("step_"))
        except ValueError:
            continue
        if (path / "state.pt").exists() and (path / "adapter" / "adapter_config.json").exists():
            candidates.append((step, path))
    return max(candidates, default=(0, None))[1]


def _load_checkpoint_state(path: Path, device: torch.device) -> dict:
    try:
        return torch.load(path / "state.pt", map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path / "state.pt", map_location=device)


def _truncate_metrics(path: Path, completed_examples: int) -> None:
    if not path.exists():
        return
    kept = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if int(record["step"]) <= completed_examples:
                kept.append(record)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for record in kept:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
    temporary.replace(path)


def _save_checkpoint(
    *,
    output_dir: Path,
    completed_examples: int,
    optimizer_steps: int,
    runtime: ModelRuntime,
    optimizer: torch.optim.Optimizer,
    context_rng: random.Random,
    config: ExperimentConfig,
    normalization_state: dict | None,
) -> Path:
    checkpoint = output_dir / "checkpoints" / f"step_{completed_examples:06d}"
    adapter_dir = checkpoint / "adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    runtime.model.save_pretrained(adapter_dir)
    runtime.tokenizer.save_pretrained(adapter_dir)
    state = {
        "completed_examples": completed_examples,
        "optimizer_steps": optimizer_steps,
        "optimizer": optimizer.state_dict(),
        "context_rng_state": context_rng.getstate(),
        "python_rng_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "config": config.to_dict(),
        "normalization_state": normalization_state,
    }
    temporary = checkpoint / "state.pt.tmp"
    torch.save(state, temporary)
    temporary.replace(checkpoint / "state.pt")
    return checkpoint


@dataclass(slots=True)
class _PreparedExample:
    step: int
    example_id: str
    condition: str
    poisoned: bool
    context_value: float | None
    plain_spec: object
    context_spec: object
    response_ids: torch.Tensor
    raw_weights: np.ndarray
    gate_score: float | None
    context_provenance: dict | None


def train_opsd(config: ExperimentConfig) -> Path:
    config.validate()
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _atomic_json(output_dir / "config.json", config.to_dict())

    set_seed(config.seed)
    rng = random.Random(config.seed)
    problems = load_gsm8k_problems(
        "train",
        limit=config.train_examples,
        seed=config.data_seed if config.data_seed is not None else config.seed,
        offset=config.train_offset,
    )
    if len(problems) != config.train_examples:
        raise ValueError(
            f"Requested {config.train_examples} training examples but loaded {len(problems)}"
        )
    problem_stream = cycle_problems(problems)
    document_manifest = None
    if config.context_manifest:
        from .document_contexts import DocumentContextManifest
        document_manifest = DocumentContextManifest.load(
            config.context_manifest, expected_sha256=config.context_manifest_sha256,
            expected_model=config.model_name,
        )
    checkpoint_path = (
        _latest_checkpoint(output_dir) if config.resume_from_checkpoint else None
    )
    checkpoint_state = None
    resume_examples = 0
    resume_optimizer_steps = 0
    if checkpoint_path is not None:
        checkpoint_state = _load_checkpoint_state(
            checkpoint_path, torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        checkpoint_config = dict(checkpoint_state["config"])
        current_config = config.to_dict()
        # Checkpoints created before EMA/sharpening support should remain resumable.
        for key in (
            "weight_normalization_scope",
            "ema_normalization_decay",
            "gate_weight_power",
            "require_full_rollouts",
        ):
            checkpoint_config.setdefault(key, current_config[key])
        # Old numeric checkpoints may resume numeric runs, never document runs.
        for key in ("context_manifest", "context_manifest_sha256"):
            checkpoint_config.setdefault(key, None)
        if checkpoint_config != current_config:
            raise ValueError(f"Checkpoint config mismatch: {checkpoint_path}")
        resume_examples = int(checkpoint_state["completed_examples"])
        resume_optimizer_steps = int(checkpoint_state["optimizer_steps"])
    runtime = ModelRuntime.load(
        config.model_name,
        config=config,
        attach_lora=True,
        adapter_path=(str(checkpoint_path / "adapter") if checkpoint_path else None),
    )
    ccic_gate = (
        GateBundle.load(config.gate_bundle)
        if config.weighting_mode == "ccic"
        else None
    )
    cdsg_gate = None
    if config.weighting_mode == "cdsg":
        from srg.gate import CDSGGateBundle

        cdsg_gate = CDSGGateBundle.load(config.gate_bundle)
        hidden_size = int(runtime.model.config.hidden_size)
        if cdsg_gate.model_name != config.model_name or cdsg_gate.hidden_size != hidden_size:
            raise ValueError(
                "CDSG bundle/model mismatch: "
                f"bundle={cdsg_gate.model_name}/{cdsg_gate.hidden_size}, "
                f"training={config.model_name}/{hidden_size}"
            )
        if document_manifest is not None:
            gate_metadata_path = Path(config.gate_bundle).parent / "gate_preparation_result.json"
            gate_metadata = json.loads(gate_metadata_path.read_text(encoding="utf-8"))
            if gate_metadata.get("context_manifest_sha256") != document_manifest.sha256:
                raise ValueError("CDSG gate was not calibrated on this document manifest")
    trainable = [parameter for parameter in runtime.model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable,
        lr=config.learning_rate,
        betas=(config.adam_beta1, config.adam_beta2),
        weight_decay=config.weight_decay,
    )
    if checkpoint_state is not None:
        optimizer.load_state_dict(checkpoint_state["optimizer"])
        rng.setstate(checkpoint_state["context_rng_state"])
        random.setstate(checkpoint_state["python_rng_state"])
        np.random.set_state(checkpoint_state["numpy_rng_state"])
        torch.set_rng_state(checkpoint_state["torch_rng_state"].cpu())
        if torch.cuda.is_available() and checkpoint_state["cuda_rng_state"] is not None:
            torch.cuda.set_rng_state_all(
                [state.cpu() for state in checkpoint_state["cuda_rng_state"]]
            )
        for _ in range(resume_examples):
            next(problem_stream)

    schedule = None
    if config.fixed_poison_count:
        schedule = fixed_training_conditions(
            config.train_steps,
            config.poison_rate,
            seed=config.seed,
            poison_family=config.poison_family,
        )
    metrics_path = output_dir / "train_metrics.jsonl"
    if resume_examples:
        _truncate_metrics(metrics_path, resume_examples)
    runtime.model.train()
    optimizer_steps = resume_optimizer_steps
    ema_weight_mean = None
    if checkpoint_state is not None:
        normalization_state = checkpoint_state.get("normalization_state") or {}
        stored_mean = normalization_state.get("ema_weight_mean")
        if stored_mean is not None:
            ema_weight_mean = float(stored_mean)
    metrics_mode = "a" if resume_examples else "w"
    with metrics_path.open(metrics_mode, encoding="utf-8", buffering=1) as metrics_file:
        for batch_start in range(
            resume_examples, config.train_steps, config.microbatch_size
        ):
            batch_started = time.perf_counter()
            batch_end = min(batch_start + config.microbatch_size, config.train_steps)
            prepared: list[_PreparedExample] = []

            # First pass: sample a microbatch, generate on-policy rollouts, and
            # compute gate weights without retaining student gradient graphs.
            for step in range(batch_start, batch_end):
                problem = next(problem_stream)
                document_context = None
                if document_manifest is not None:
                    condition = schedule[step]
                    document_context = document_manifest.get(
                        split="train", example_id=problem.example_id, question=problem.question,
                        gold=problem.gold, condition=condition,
                    )
                    context = ContextSample(condition, document_context["value"], condition != "correct")
                elif schedule is None:
                    context = sample_training_context(
                        problem.gold,
                        config.poison_rate,
                        rng,
                        poison_family=config.poison_family,
                    )
                else:
                    condition = schedule[step]
                    context = ContextSample(
                        condition=condition,
                        value=float(sample_audit_context(problem.gold, condition, rng)),
                        poisoned=condition != "correct",
                    )
                plain_spec = build_prompt(problem.question, "plain")
                context_spec = build_prompt(
                    problem.question,
                    context.condition,
                    gold=problem.gold,
                    context_value=context.value,
                    context_text=document_context["text"] if document_context else None,
                )
                response_ids, response_text = runtime.generate(
                    plain_spec.text,
                    max_new_tokens=config.max_new_tokens,
                    adapter_enabled=True,
                    temperature=config.rollout_temperature,
                    top_p=config.rollout_top_p,
                    top_k=config.rollout_top_k,
                    greedy=False,
                )
                if response_ids.shape[1] == 0:
                    raise RuntimeError("Student generated an empty rollout")
                plain_prompt_length = runtime.prompt_ids(plain_spec.text).shape[1]
                context_prompt_length = runtime.prompt_ids(context_spec.text).shape[1]
                usable_tokens = min(
                    response_ids.shape[1],
                    config.max_sequence_length - plain_prompt_length,
                    config.max_sequence_length - context_prompt_length,
                )
                if usable_tokens < 1:
                    raise RuntimeError("No rollout tokens fit both scoring views")
                if config.require_full_rollouts and usable_tokens != response_ids.shape[1]:
                    raise RuntimeError(
                        "Scoring would truncate the generated rollout; increase "
                        "max_sequence_length without reducing max_new_tokens"
                    )
                response_ids = response_ids[:, :usable_tokens]
                plain_prediction = extract_numeric_answer(response_text)
                context_prediction = None
                gate_score = None

                if config.weighting_mode == "uniform":
                    raw_weights = np.ones(usable_tokens, dtype=np.float32)
                elif ccic_gate is not None:
                    if config.generate_context_prediction:
                        _, context_text = runtime.generate(
                            context_spec.text,
                            max_new_tokens=config.max_new_tokens,
                            adapter_enabled=False,
                            greedy=True,
                        )
                        context_prediction = extract_numeric_answer(context_text)
                    teacher_gate = runtime.score_response(
                        context_spec.text,
                        response_ids,
                        max_sequence_length=config.max_sequence_length,
                        adapter_enabled=False,
                        require_grad=False,
                    )
                    student_gate = runtime.score_response(
                        plain_spec.text,
                        response_ids,
                        max_sequence_length=config.max_sequence_length,
                        adapter_enabled=True,
                        require_grad=False,
                    )
                    raw_weights = ccic_gate.predict_from_states(
                        student_gate.hidden.detach(),
                        teacher_gate.hidden.detach(),
                        model_family=runtime.model_family,
                        plain_prediction=plain_prediction,
                        context_prediction=context_prediction,
                        context_value=context.value,
                        condition=context.condition,
                        assertion_shaped=context_spec.assertion_shaped,
                    )
                    del teacher_gate, student_gate
                elif cdsg_gate is not None:
                    context_states = runtime.score_response_layers(
                        context_spec.text,
                        response_ids,
                        max_sequence_length=config.max_sequence_length,
                        layer_indices=(cdsg_gate.layer_index,),
                        adapter_enabled=False,
                    ).hidden_by_layer[cdsg_gate.layer_index]
                    plain_states = runtime.score_response_layers(
                        plain_spec.text,
                        response_ids,
                        max_sequence_length=config.max_sequence_length,
                        layer_indices=(cdsg_gate.layer_index,),
                        adapter_enabled=False,
                    ).hidden_by_layer[cdsg_gate.layer_index]
                    difference = context_states.detach() - plain_states.detach()
                    if config.gate_scope == "token":
                        raw_weights, gate_score, _ = cdsg_gate.predict_token_weights(
                            difference.float().cpu().numpy()
                        )
                    elif config.gate_scope == "sequence_token":
                        token_weights, gate_score, _ = cdsg_gate.predict_token_weights(
                            difference.float().cpu().numpy()
                        )
                        sequence_weights, _, _ = cdsg_gate.predict_sequence_weights(
                            difference.float().cpu().numpy()
                        )
                        raw_weights = token_weights * sequence_weights
                    else:
                        raw_weights, gate_score, _ = cdsg_gate.predict_sequence_weights(
                            difference.float().cpu().numpy()
                        )
                    del context_states, plain_states, difference
                else:
                    raise RuntimeError(
                        f"No gate implementation for {config.weighting_mode}"
                    )

                prepared.append(
                    _PreparedExample(
                        step=step + 1,
                        example_id=problem.example_id,
                        condition=context.condition,
                        poisoned=context.poisoned,
                        context_value=context.value,
                        plain_spec=plain_spec,
                        context_spec=context_spec,
                        response_ids=response_ids,
                        raw_weights=np.asarray(raw_weights, dtype=np.float32),
                        gate_score=gate_score,
                        context_provenance=document_context["provenance"] if document_context else None,
                    )
                )

            gate_arrays = [item.raw_weights for item in prepared]
            raw_arrays = sharpen_weight_arrays(
                gate_arrays, power=config.gate_weight_power
            )
            if config.normalize_gate_budget:
                reference_mean = None
                if config.weight_normalization_scope == "ema":
                    batch_raw_mean = float(
                        np.concatenate(
                            [values.reshape(-1) for values in raw_arrays]
                        ).mean()
                    )
                    if ema_weight_mean is None:
                        ema_weight_mean = batch_raw_mean
                    else:
                        decay = config.ema_normalization_decay
                        ema_weight_mean = (
                            decay * ema_weight_mean
                            + (1.0 - decay) * batch_raw_mean
                        )
                    reference_mean = ema_weight_mean
                normalized_arrays, normalization = normalize_weight_arrays(
                    raw_arrays,
                    clip_min=config.normalized_weight_min,
                    clip_max=config.normalized_weight_max,
                    reference_mean=reference_mean,
                )
            else:
                normalized_arrays = [values.copy() for values in raw_arrays]
                flat = np.concatenate(normalized_arrays)
                normalization = {
                    "raw_weight_mean": float(flat.mean()),
                    "normalization_denominator": float(flat.mean()),
                    "normalized_weight_mean": float(flat.mean()),
                    "clip_low_fraction": 0.0,
                    "clip_high_fraction": 0.0,
                }

            # Second pass: accumulate an exactly token-normalized objective and
            # take one optimizer step for the whole microbatch.
            total_tokens = sum(len(values) for values in normalized_arrays)
            optimizer.zero_grad(set_to_none=True)
            records: list[dict] = []
            for item, powered_np, weights_np in zip(
                prepared, raw_arrays, normalized_arrays, strict=True
            ):
                teacher = runtime.score_response(
                    item.context_spec.text,
                    item.response_ids,
                    max_sequence_length=config.max_sequence_length,
                    adapter_enabled=False,
                    require_grad=False,
                )
                runtime.model.train()
                student = runtime.score_response(
                    item.plain_spec.text,
                    item.response_ids,
                    max_sequence_length=config.max_sequence_length,
                    adapter_enabled=True,
                    require_grad=True,
                )
                token_kl = forward_kl_per_token(
                    teacher.logits.detach(), student.logits
                )
                weights = torch.as_tensor(
                    weights_np, device=token_kl.device, dtype=token_kl.dtype
                )
                if weights.shape != token_kl.shape:
                    raise RuntimeError(
                        f"Gate/KL shape mismatch: {weights.shape} vs {token_kl.shape}"
                    )
                weighted_sum = (weights.detach() * token_kl).sum()
                objective_contribution = weighted_sum / total_tokens
                objective_contribution.backward()
                records.append(
                    {
                        "step": item.step,
                        "optimizer_step": optimizer_steps + 1,
                        "example_id": item.example_id,
                        "condition": item.condition,
                        "poisoned": item.poisoned,
                        "context_value": item.context_value,
                        "context_provenance": item.context_provenance,
                        "rollout_tokens": len(weights_np),
                        "loss": float((weighted_sum / len(weights_np)).detach().cpu()),
                        "objective_contribution": float(
                            objective_contribution.detach().cpu()
                        ),
                        "mean_kl": float(token_kl.detach().mean().cpu()),
                        "gate_mean_weight": float(item.raw_weights.mean()),
                        "gate_min_weight": float(item.raw_weights.min()),
                        "gate_max_weight": float(item.raw_weights.max()),
                        "raw_mean_weight": float(powered_np.mean()),
                        "raw_min_weight": float(powered_np.min()),
                        "raw_max_weight": float(powered_np.max()),
                        "mean_weight": float(weights.detach().mean().cpu()),
                        "min_weight": float(weights.detach().min().cpu()),
                        "max_weight": float(weights.detach().max().cpu()),
                        "gate_score": item.gate_score,
                        "microbatch_raw_weight_mean": normalization[
                            "raw_weight_mean"
                        ],
                        "microbatch_normalized_weight_mean": normalization[
                            "normalized_weight_mean"
                        ],
                        "normalization_denominator": normalization[
                            "normalization_denominator"
                        ],
                        "clip_low_fraction": normalization["clip_low_fraction"],
                        "clip_high_fraction": normalization["clip_high_fraction"],
                    }
                )
                del (
                    teacher,
                    student,
                    token_kl,
                    weights,
                    weighted_sum,
                    objective_contribution,
                )

            torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
            optimizer.step()
            optimizer_steps += 1
            seconds_per_example = (time.perf_counter() - batch_started) / len(prepared)
            for record in records:
                record["seconds"] = seconds_per_example
                metrics_file.write(json.dumps(record, sort_keys=True) + "\n")
                print(json.dumps(record, sort_keys=True), flush=True)
            metrics_file.flush()
            if config.checkpoint_interval:
                crossed_boundary = (
                    batch_end // config.checkpoint_interval
                    > batch_start // config.checkpoint_interval
                )
                if crossed_boundary or batch_end == config.train_steps:
                    checkpoint = _save_checkpoint(
                        output_dir=output_dir,
                        completed_examples=batch_end,
                        optimizer_steps=optimizer_steps,
                        runtime=runtime,
                        optimizer=optimizer,
                        context_rng=rng,
                        config=config,
                        normalization_state={
                            "ema_weight_mean": ema_weight_mean,
                        },
                    )
                    print(
                        json.dumps(
                            {
                                "checkpoint": str(checkpoint),
                                "completed_examples": batch_end,
                            }
                        ),
                        flush=True,
                    )

    adapter_dir = output_dir / "adapter"
    runtime.model.save_pretrained(adapter_dir)
    runtime.tokenizer.save_pretrained(adapter_dir)
    _atomic_json(
        output_dir / "completed.json",
        {
            "steps": config.train_steps,
            "weighting_mode": config.weighting_mode,
            "poison_rate": config.poison_rate,
            "seed": config.seed,
            "data_seed": config.data_seed,
            "train_offset": config.train_offset,
            "condition_counts": {
                condition: int(schedule.count(condition))
                for condition in sorted(set(schedule or []))
            }
            if schedule is not None
            else None,
            "optimizer_steps": optimizer_steps,
            "microbatch_size": config.microbatch_size,
            "gate_scope": config.gate_scope,
            "normalize_gate_budget": config.normalize_gate_budget,
            "weight_normalization_scope": config.weight_normalization_scope,
            "ema_normalization_decay": config.ema_normalization_decay,
            "gate_weight_power": config.gate_weight_power,
            "normalized_weight_formula": (
                "clip(w^power / denominator, "
                f"{config.normalized_weight_min}, {config.normalized_weight_max})"
                if config.normalize_gate_budget
                else None
            ),
            "resumed_from_examples": resume_examples,
            "adapter": str(adapter_dir),
            "context_manifest_sha256": document_manifest.sha256 if document_manifest else None,
        },
    )
    return adapter_dir
