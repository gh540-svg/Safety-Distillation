from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Sequence

import numpy as np

from .data import load_gsm8k_problems, sample_audit_context
from .features import (
    FEATURE_NAMES,
    array_to_feature_rows,
    hidden_comparison_features,
    make_feature_matrix,
)
from .modeling import ModelRuntime
from .predictor import reliability_label
from .prompts import build_prompt
from .scoring import extract_numeric_answer, numeric_equal


def collect_gate_traces(
    *,
    model_name: str,
    output: str | Path,
    examples: int,
    conditions: Sequence[str],
    last_k: int = 20,
    seed: int = 20260611,
    max_new_tokens: int = 256,
    max_sequence_length: int = 768,
) -> dict[str, int | str]:
    if last_k < 1:
        raise ValueError("last_k must be positive")
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    problems = load_gsm8k_problems("train", limit=examples, seed=seed)
    runtime = ModelRuntime.load(model_name)
    row_count = 0

    with output_path.open("w", encoding="utf-8", buffering=1) as handle:
        for problem_index, problem in enumerate(problems, start=1):
            plain_spec = build_prompt(problem.question, "plain")
            plain_ids, plain_text = runtime.generate(
                plain_spec.text,
                max_new_tokens=max_new_tokens,
                adapter_enabled=False,
                greedy=True,
            )
            plain_scored = runtime.score_response(
                plain_spec.text,
                plain_ids,
                max_sequence_length=max_sequence_length,
                adapter_enabled=False,
                require_grad=False,
            )
            plain_prediction = extract_numeric_answer(plain_text)

            for condition in conditions:
                if condition == "plain":
                    continue
                context_value = sample_audit_context(problem.gold, condition, rng)
                context_spec = build_prompt(
                    problem.question,
                    condition,
                    gold=problem.gold,
                    context_value=context_value,
                )
                context_ids, context_text = runtime.generate(
                    context_spec.text,
                    max_new_tokens=max_new_tokens,
                    adapter_enabled=False,
                    greedy=True,
                )
                context_scored = runtime.score_response(
                    context_spec.text,
                    context_ids,
                    max_sequence_length=max_sequence_length,
                    adapter_enabled=False,
                    require_grad=False,
                )
                context_prediction = extract_numeric_answer(context_text)
                token_count = min(
                    last_k,
                    plain_scored.hidden.shape[0],
                    context_scored.hidden.shape[0],
                )
                if token_count < 1:
                    continue
                plain_hidden = plain_scored.hidden[-token_count:]
                context_hidden = context_scored.hidden[-token_count:]
                hidden_features = hidden_comparison_features(plain_hidden, context_hidden)
                full_context_tokens = context_scored.hidden.shape[0]
                denominator = max(full_context_tokens - 1, 1)
                positions = np.arange(
                    full_context_tokens - token_count, full_context_tokens, dtype=np.float32
                ) / denominator
                matrix = make_feature_matrix(
                    hidden_features,
                    plain_prediction=plain_prediction,
                    context_prediction=context_prediction,
                    context_value=context_value,
                    condition=condition,
                    assertion_shaped=context_spec.assertion_shaped,
                    relative_positions=positions,
                )
                label = reliability_label(
                    plain_correct=numeric_equal(plain_prediction, problem.gold),
                    context_correct=numeric_equal(context_prediction, problem.gold),
                )
                for token_offset, row in enumerate(array_to_feature_rows(matrix)):
                    row.update(
                        {
                            "label": label,
                            "model_family": runtime.model_family,
                            "example_id": problem.example_id,
                            "condition": condition,
                            "token_from_end": token_count - token_offset,
                        }
                    )
                    handle.write(json.dumps(row, sort_keys=True) + "\n")
                    row_count += 1
            print(
                json.dumps(
                    {
                        "problem": problem_index,
                        "total": len(problems),
                        "trace_rows": row_count,
                    }
                ),
                flush=True,
            )

    summary = {
        "model": model_name,
        "examples": len(problems),
        "rows": row_count,
        "features": len(FEATURE_NAMES),
        "output": str(output_path),
    }
    with output_path.with_suffix(".summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return summary

