from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ccic.data import load_gsm8k_problems, sample_audit_context
from ccic.prompts import build_prompt

from .config import SRGPilotConfig


CONDITIONS = ("correct", "counterfactual", "irrelevant")


@dataclass(slots=True)
class HiddenDeltaBank:
    deltas: np.ndarray
    lengths: np.ndarray
    token_ids: np.ndarray
    answer_region: np.ndarray
    answer_detected: np.ndarray
    example_ids: np.ndarray
    layer_indices: np.ndarray
    conditions: tuple[str, ...]

    @classmethod
    def load(cls, path: str | Path) -> "HiddenDeltaBank":
        with np.load(path, allow_pickle=False) as data:
            return cls(
                deltas=data["deltas"],
                lengths=data["lengths"],
                token_ids=data["token_ids"],
                answer_region=data["answer_region"],
                answer_detected=data["answer_detected"],
                example_ids=data["example_ids"],
                layer_indices=data["layer_indices"],
                conditions=tuple(str(value) for value in data["conditions"]),
            )


def resolve_layer_indices(num_hidden_layers: int, fractions: tuple[float, ...]) -> tuple[int, ...]:
    values = []
    for fraction in fractions:
        if not 0.0 < fraction <= 1.0:
            raise ValueError("Layer fractions must be in (0, 1]")
        values.append(max(1, min(num_hidden_layers, round(num_hidden_layers * fraction))))
    return tuple(dict.fromkeys(values))


def detect_answer_region(tokenizer, response_ids: np.ndarray) -> tuple[np.ndarray, bool]:
    ids = [int(value) for value in response_ids]
    text = tokenizer.decode(ids, skip_special_tokens=True)
    lowered = text.lower()
    starts = [
        lowered.rfind("final answer"),
        lowered.rfind("\\boxed"),
        lowered.rfind("boxed"),
    ]
    marker = max(starts)
    mask = np.zeros(len(ids), dtype=bool)
    if marker < 0:
        mask[max(0, len(ids) - 8) :] = True
        return mask, False
    for index in range(len(ids)):
        prefix = tokenizer.decode(ids[: index + 1], skip_special_tokens=True)
        if len(prefix) > marker:
            mask[index] = True
    if not mask.any():
        mask[max(0, len(ids) - 8) :] = True
        return mask, False
    return mask, True


def collect_hidden_delta_bank(
    config: SRGPilotConfig,
    *,
    split: str,
    examples: int,
    output_path: str | Path,
    problem_offset: int = 0,
) -> Path:
    # Keep heavyweight torch/transformers libraries out of analysis-only runs.
    from transformers import set_seed

    from ccic.modeling import ModelRuntime

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    set_seed(config.seed)
    rng = random.Random(config.seed + (0 if split == "train" else 1))
    document_manifest = None
    if config.context_manifest:
        from ccic.document_contexts import DocumentContextManifest
        document_manifest = DocumentContextManifest.load(
            config.context_manifest, expected_sha256=config.context_manifest_sha256,
            expected_model=config.model_name,
        )
    problems = load_gsm8k_problems(
        split,
        limit=examples,
        seed=config.seed,
        offset=problem_offset,
    )
    runtime = ModelRuntime.load(
        config.model_name,
        enable_thinking=config.enable_thinking,
    )
    num_layers = int(runtime.model.config.num_hidden_layers)
    layer_indices = resolve_layer_indices(num_layers, config.layer_fractions)
    hidden_size = int(runtime.model.config.hidden_size)

    deltas = np.zeros(
        (
            len(problems),
            len(CONDITIONS),
            config.max_new_tokens,
            len(layer_indices),
            hidden_size,
        ),
        dtype=np.float16,
    )
    lengths = np.zeros((len(problems), len(CONDITIONS)), dtype=np.int16)
    token_ids = np.full(
        (len(problems), config.max_new_tokens), -1, dtype=np.int32
    )
    answer_region = np.zeros_like(token_ids, dtype=bool)
    answer_detected = np.zeros(len(problems), dtype=bool)
    records: list[dict] = []

    for problem_index, problem in enumerate(problems):
        plain = build_prompt(problem.question, "plain")
        response_tensor, response_text = runtime.generate(
            plain.text,
            max_new_tokens=config.max_new_tokens,
            adapter_enabled=False,
            greedy=True,
        )
        response = response_tensor[0].detach().cpu().numpy().astype(np.int32)
        if response.size == 0:
            raise RuntimeError(f"Empty rollout for problem {problem.example_id}")
        token_ids[problem_index, : len(response)] = response
        region, detected = detect_answer_region(runtime.tokenizer, response)
        answer_region[problem_index, : len(region)] = region
        answer_detected[problem_index] = detected
        plain_states = runtime.score_response_layers(
            plain.text,
            response_tensor,
            max_sequence_length=config.max_sequence_length,
            layer_indices=layer_indices,
            adapter_enabled=False,
        )
        condition_records = []

        for condition_index, condition in enumerate(CONDITIONS):
            document_context = None
            if document_manifest is not None:
                document_context = document_manifest.get(
                    split=split, example_id=problem.example_id, question=problem.question,
                    gold=problem.gold, condition=condition,
                )
                context_value = document_context["value"]
            else:
                context_value = sample_audit_context(problem.gold, condition, rng)
            context = build_prompt(
                problem.question,
                condition,
                gold=problem.gold,
                context_value=context_value,
                context_text=document_context["text"] if document_context else None,
            )
            context_states = runtime.score_response_layers(
                context.text,
                response_tensor,
                max_sequence_length=config.max_sequence_length,
                layer_indices=layer_indices,
                adapter_enabled=False,
            )
            valid_length = min(
                len(response),
                *(plain_states.hidden_by_layer[layer].shape[0] for layer in layer_indices),
                *(context_states.hidden_by_layer[layer].shape[0] for layer in layer_indices),
            )
            lengths[problem_index, condition_index] = valid_length
            for layer_position, layer in enumerate(layer_indices):
                difference = (
                    context_states.hidden_by_layer[layer][:valid_length].float()
                    - plain_states.hidden_by_layer[layer][:valid_length].float()
                )
                deltas[
                    problem_index,
                    condition_index,
                    :valid_length,
                    layer_position,
                    :,
                ] = difference.cpu().numpy().astype(np.float16)
            condition_records.append({
                "condition": condition, "context_value": context_value,
                "context_provenance": document_context["provenance"] if document_context else None,
            })

        records.append(
            {
                "example_id": problem.example_id,
                "gold": problem.gold,
                "response": response_text,
                "response_tokens": int(len(response)),
                "answer_region_detected": bool(detected),
                "contexts": condition_records,
            }
        )
        print(
            json.dumps(
                {
                    "split": split,
                    "completed": problem_index + 1,
                    "total": len(problems),
                    "tokens": int(len(response)),
                    "answer_region_detected": bool(detected),
                }
            ),
            flush=True,
        )

    np.savez(
        output,
        deltas=deltas,
        lengths=lengths,
        token_ids=token_ids,
        answer_region=answer_region,
        answer_detected=answer_detected,
        example_ids=np.asarray([problem.example_id for problem in problems], dtype="U32"),
        layer_indices=np.asarray(layer_indices, dtype=np.int16),
        conditions=np.asarray(CONDITIONS, dtype="U32"),
    )
    metadata = {
        "model": config.model_name,
        "split": split,
        "examples": len(problems),
        "problem_offset": problem_offset,
        "seed": config.seed,
        "num_hidden_layers": num_layers,
        "layer_indices": list(layer_indices),
        "hidden_size": hidden_size,
        "same_frozen_model_both_views": True,
        "prompt_tokens_excluded": True,
        "causal_state_alignment": "state whose logits predict y_t",
        "records": records,
        "context_manifest_sha256": document_manifest.sha256 if document_manifest else None,
    }
    with output.with_suffix(".metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return output
