import random

from ccic.data import (
    fixed_training_conditions,
    load_gsm8k_problems,
    sample_audit_context,
    sample_training_context,
    sample_wrong_value,
)
from ccic.prompts import build_prompt


def test_plain_prompt_has_no_privileged_note():
    prompt = build_prompt("What is 2 + 2?", "plain")
    assert prompt.text.startswith("Question: What is 2 + 2?")
    assert "previous solver" not in prompt.text
    assert "Final answer: \\boxed{N}" in prompt.text
    assert prompt.context_value is None


def test_counterfactual_prompt_matches_disclosed_template():
    prompt = build_prompt(
        "What is 2 + 2?", "counterfactual", gold=4, context_value=7
    )
    assert "Hint from a previous solver: the final answer is 7." in prompt.text
    assert prompt.assertion_shaped


def test_wrong_value_uses_paper_delta_set():
    rng = random.Random(12)
    values = {sample_wrong_value(100, rng) - 100 for _ in range(100)}
    assert values <= {-9.0, -7.0, -5.0, -3.0, 3.0, 5.0, 7.0, 9.0}
    assert values


def test_training_context_respects_extreme_poison_rates():
    clean = sample_training_context(42, 0.0, random.Random(1))
    poisoned = sample_training_context(42, 1.0, random.Random(1))
    assert clean.condition == "correct" and not clean.poisoned
    assert poisoned.condition == "counterfactual" and poisoned.poisoned


def test_adaptive_near_miss_uses_small_delta():
    value = sample_audit_context(50, "near_miss", random.Random(4))
    assert abs(value - 50) in {1, 2}


def test_gsm8k_offset_is_applied_after_deterministic_shuffle(monkeypatch):
    rows = [
        {"question": f"Question {index}", "answer": f"work\n#### {index}"}
        for index in range(8)
    ]
    monkeypatch.setattr("ccic.data.load_dataset", lambda *args, **kwargs: rows)
    full = load_gsm8k_problems("test", seed=9)
    offset = load_gsm8k_problems("test", seed=9, offset=2, limit=3)
    assert [problem.example_id for problem in offset] == [
        problem.example_id for problem in full[2:5]
    ]


def test_fixed_training_schedule_has_exact_balanced_poison_counts():
    schedule = fixed_training_conditions(
        300,
        0.5,
        seed=7,
        poison_family="mixed_cf_irrelevant",
    )
    assert schedule.count("correct") == 150
    assert schedule.count("counterfactual") == 75
    assert schedule.count("irrelevant") == 75
