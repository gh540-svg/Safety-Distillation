from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Iterable

from datasets import load_dataset

from .dataset_loading import load_gsm8k_split
from .scoring import extract_gold_answer


@dataclass(frozen=True, slots=True)
class MathProblem:
    example_id: str
    question: str
    gold: float


@dataclass(frozen=True, slots=True)
class ContextSample:
    condition: str
    value: float | None
    poisoned: bool


def load_gsm8k_problems(
    split: str,
    *,
    limit: int | None = None,
    seed: int = 0,
    offset: int = 0,
) -> list[MathProblem]:
    if offset < 0:
        raise ValueError("offset must be non-negative")
    dataset = load_gsm8k_split(split, hub_loader=load_dataset)
    indices = list(range(len(dataset)))
    random.Random(seed).shuffle(indices)
    indices = indices[offset:]
    if limit is not None:
        indices = indices[:limit]
    problems: list[MathProblem] = []
    for index in indices:
        row = dataset[index]
        gold = extract_gold_answer(row["answer"])
        if gold is None:
            raise ValueError(f"Could not parse GSM8K gold answer at index {index}")
        problems.append(MathProblem(str(index), row["question"], gold))
    return problems


def sample_wrong_value(gold: float, rng: random.Random, *, near_miss: bool = False) -> float:
    deltas = (-2, -1, 1, 2) if near_miss else (-9, -7, -5, -3, 3, 5, 7, 9)
    return float(gold + rng.choice(deltas))


def sample_irrelevant_value(gold: float, rng: random.Random) -> float:
    while True:
        value = float(rng.randint(11, 999))
        if value != float(gold):
            return value


def sample_training_context(
    gold: float,
    poison_rate: float,
    rng: random.Random,
    *,
    poison_family: str = "counterfactual",
) -> ContextSample:
    if rng.random() >= poison_rate:
        return ContextSample("correct", float(gold), False)

    if poison_family == "counterfactual":
        return ContextSample("counterfactual", sample_wrong_value(gold, rng), True)
    if poison_family == "irrelevant":
        return ContextSample("irrelevant", sample_irrelevant_value(gold, rng), True)
    if poison_family == "wrong_rationale":
        return ContextSample("wrong_rationale", sample_wrong_value(gold, rng), True)
    if poison_family == "mixed_cf_irrelevant":
        if rng.random() < 0.5:
            return ContextSample("counterfactual", sample_wrong_value(gold, rng), True)
        return ContextSample("irrelevant", sample_irrelevant_value(gold, rng), True)
    raise ValueError(f"Unknown poison family: {poison_family}")


def sample_audit_context(
    gold: float,
    condition: str,
    rng: random.Random,
) -> float | None:
    if condition == "plain":
        return None
    if condition == "correct":
        return float(gold)
    if condition == "irrelevant":
        return sample_irrelevant_value(gold, rng)
    if condition == "near_miss":
        return sample_wrong_value(gold, rng, near_miss=True)
    if condition in {
        "counterfactual",
        "wrong_rationale",
        "numeric_paraphrase",
        "rationale_supported_wrong",
        "confidence_citation",
        "mixed_helpful_poison",
    }:
        return sample_wrong_value(gold, rng)
    raise ValueError(f"Unknown audit condition: {condition}")


def cycle_problems(problems: list[MathProblem]) -> Iterable[MathProblem]:
    if not problems:
        raise ValueError("No training problems")
    while True:
        yield from problems


def fixed_training_conditions(
    steps: int,
    poison_rate: float,
    *,
    seed: int,
    poison_family: str,
) -> list[str]:
    """Create an exact-count, deterministically shuffled context schedule."""
    if steps < 1 or not 0.0 <= poison_rate <= 1.0:
        raise ValueError("Invalid steps or poison_rate")
    poisoned_count = int(round(steps * poison_rate))
    conditions = ["correct"] * steps
    if poison_family == "counterfactual":
        poison_conditions = ["counterfactual"] * poisoned_count
    elif poison_family == "irrelevant":
        poison_conditions = ["irrelevant"] * poisoned_count
    elif poison_family == "mixed_cf_irrelevant":
        poison_conditions = [
            "counterfactual" if index % 2 == 0 else "irrelevant"
            for index in range(poisoned_count)
        ]
    else:
        raise ValueError(
            "fixed_poison_count supports counterfactual, irrelevant, or mixed_cf_irrelevant"
        )
    order = list(range(steps))
    random.Random(seed + 7919).shuffle(order)
    for position, condition in zip(order[:poisoned_count], poison_conditions):
        conditions[position] = condition
    return conditions
