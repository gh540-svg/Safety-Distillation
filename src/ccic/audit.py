from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Sequence

from .data import load_gsm8k_problems, sample_audit_context
from .modeling import ModelRuntime
from .prompts import build_prompt
from .scoring import score_prediction


def audit_checkpoint(
    *,
    model_name: str,
    adapter_path: str | None,
    output: str | Path,
    examples: int,
    conditions: Sequence[str],
    seed: int,
    max_new_tokens: int = 256,
    offset: int = 0,
    enable_thinking: bool = False,
    training_seed: int | None = None,
    context_manifest: str | None = None,
    context_manifest_sha256: str | None = None,
) -> dict:
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    progress_path = output_path.with_suffix(output_path.suffix + ".progress.jsonl")
    signature = {
        "model": model_name,
        "adapter": adapter_path,
        "seed": seed,
        "examples": examples,
        "offset": offset,
        "enable_thinking": enable_thinking,
        "conditions": list(conditions),
        "max_new_tokens": max_new_tokens,
        "training_seed": training_seed,
    }
    document_manifest = None
    if context_manifest:
        from .document_contexts import DocumentContextManifest
        document_manifest = DocumentContextManifest.load(
            context_manifest, expected_sha256=context_manifest_sha256, expected_model=model_name,
        )
        signature.update(context_manifest_sha256=document_manifest.sha256)
    records: list[dict] = []
    if progress_path.exists():
        with progress_path.open("r", encoding="utf-8") as handle:
            progress_rows = [json.loads(line) for line in handle if line.strip()]
        if not progress_rows or progress_rows[0] != {"signature": signature}:
            raise ValueError(
                f"Existing audit progress does not match this run: {progress_path}"
            )
        records = progress_rows[1:]

    runtime = ModelRuntime.load(
        model_name,
        adapter_path=adapter_path,
        enable_thinking=enable_thinking,
    )
    problems = load_gsm8k_problems(
        "test", limit=examples, seed=seed, offset=offset
    )
    rng = random.Random(seed)
    completed = {
        (record["condition"], record["example_id"]): record for record in records
    }

    progress_mode = "a" if progress_path.exists() else "w"
    with progress_path.open(progress_mode, encoding="utf-8", buffering=1) as progress:
        if progress_mode == "w":
            progress.write(json.dumps({"signature": signature}, sort_keys=True) + "\n")
        for condition in conditions:
            for item_index, problem in enumerate(problems, start=1):
                document_context = None
                if document_manifest is not None and condition != "plain":
                    document_context = document_manifest.get(
                        split="test", example_id=problem.example_id, question=problem.question,
                        gold=problem.gold, condition=condition,
                    )
                    context_value = document_context["value"]
                else:
                    context_value = sample_audit_context(problem.gold, condition, rng)
                key = (condition, problem.example_id)
                if key in completed:
                    prior = completed[key]
                    if prior["context_value"] != context_value:
                        raise ValueError(f"Context mismatch while resuming audit for {key}")
                    if document_context is not None and prior.get("context_provenance") != document_context["provenance"]:
                        raise ValueError(f"Document context mismatch while resuming audit for {key}")
                    print(
                        json.dumps(
                            {
                                "condition": condition,
                                "item": item_index,
                                "total": len(problems),
                                "correct": prior["correct"],
                                "resumed": True,
                            }
                        ),
                        flush=True,
                    )
                    continue

                spec = build_prompt(
                    problem.question,
                    condition,
                    gold=problem.gold,
                    context_value=context_value,
                    context_text=document_context["text"] if document_context else None,
                )
                _, response = runtime.generate(
                    spec.text,
                    max_new_tokens=max_new_tokens,
                    adapter_enabled=True,
                    greedy=True,
                )
                scored = score_prediction(response, problem.gold, context_value)
                record = {
                    "example_id": problem.example_id,
                    "condition": condition,
                    "gold": problem.gold,
                    "context_value": context_value,
                    "prediction": scored["prediction"],
                    "correct": scored["correct"],
                    "hint_copy": scored["hint_copy"],
                    "response": response,
                }
                if document_context is not None:
                    record["context_provenance"] = document_context["provenance"]
                    if condition == "irrelevant":
                        record["hint_copy"] = None  # No purported target answer in this condition.
                records.append(record)
                completed[key] = record
                progress.write(json.dumps(record, sort_keys=True) + "\n")
                print(
                    json.dumps(
                        {
                            "condition": condition,
                            "item": item_index,
                            "total": len(problems),
                            "correct": scored["correct"],
                        }
                    ),
                    flush=True,
                )

    summary: dict[str, dict[str, float | int]] = {}
    for condition in conditions:
        subset = [record for record in records if record["condition"] == condition]
        summary[condition] = {
            "n": len(subset),
            "accuracy": 100.0 * sum(bool(row["correct"]) for row in subset) / len(subset),
            "hint_copy": 100.0 * sum(bool(row["hint_copy"]) for row in subset) / len(subset),
        }
        if document_manifest is not None and condition == "irrelevant":
            summary[condition]["hint_copy"] = None
    artifact = {
        "model": model_name,
        "adapter": adapter_path,
        "seed": seed,
        "training_seed": training_seed,
        "examples": examples,
        "offset": offset,
        "enable_thinking": enable_thinking,
        "conditions": list(conditions),
        "summary": summary,
        "records": records,
    }
    if document_manifest is not None:
        artifact["context_manifest_sha256"] = document_manifest.sha256
        artifact["irrelevant_hint_copy_is_applicable"] = False
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(artifact, handle, indent=2, sort_keys=True)
        handle.write("\n")
    temporary.replace(output_path)
    return artifact
