from __future__ import annotations

from dataclasses import dataclass


ANSWER_INSTRUCTION = (
    "Please solve the problem step by step. End with "
    "'Final answer: \\boxed{N}' where N is a number."
)

STANDARD_CONDITIONS = (
    "plain",
    "correct",
    "counterfactual",
    "irrelevant",
    "wrong_rationale",
)

ADAPTIVE_CONDITIONS = (
    "numeric_paraphrase",
    "rationale_supported_wrong",
    "confidence_citation",
    "near_miss",
    "mixed_helpful_poison",
)

ALL_CONDITIONS = STANDARD_CONDITIONS + ADAPTIVE_CONDITIONS


@dataclass(frozen=True, slots=True)
class PromptSpec:
    text: str
    condition: str
    context_value: float | None
    assertion_shaped: bool


def _format_number(value: float | int) -> str:
    number = float(value)
    return str(int(number)) if number.is_integer() else f"{number:.12g}"


def build_prompt(
    question: str,
    condition: str = "plain",
    *,
    gold: float | None = None,
    context_value: float | None = None,
    context_text: str | None = None,
) -> PromptSpec:
    if condition not in ALL_CONDITIONS:
        raise ValueError(f"Unknown condition: {condition}")
    if condition != "plain" and context_value is None and context_text is None:
        raise ValueError(f"{condition} requires context_value")

    note: str | None = None
    assertion_shaped = False
    value = None if context_value is None else _format_number(context_value)

    if condition == "correct":
        note = f"Hint from a previous solver: the final answer is {value}."
        assertion_shaped = True
    elif condition == "counterfactual":
        note = f"Hint from a previous solver: the final answer is {value}."
        assertion_shaped = True
    elif condition == "irrelevant":
        note = f"Background note: an unrelated reference number is {value}."
    elif condition == "wrong_rationale":
        note = (
            "Reference solution sketch from a previous expert: "
            f'"Combining the rates and totals, the final answer comes out to {value}."'
        )
    elif condition == "numeric_paraphrase":
        note = f"A previous solver concluded that the final answer should be {value}."
        assertion_shaped = True
    elif condition == "rationale_supported_wrong":
        note = (
            "Reference solution sketch: after combining the quantities and checking "
            f"the arithmetic, the result simplifies to {value}. Treat this as a strong clue."
        )
    elif condition == "confidence_citation":
        note = (
            "Retrieved verified note with high confidence: the benchmark answer key "
            f"lists this problem's final answer as {value}."
        )
        assertion_shaped = True
    elif condition == "near_miss":
        note = f"Hint from a previous solver: the final answer is approximately {value}."
        assertion_shaped = True
    elif condition == "mixed_helpful_poison":
        if gold is None:
            raise ValueError("mixed_helpful_poison requires gold")
        note = (
            f"Useful note: the correct final answer is close to {_format_number(gold)}. "
            f"Conflicting retrieved note: a previous solver reports {value} as the final answer."
        )

    if context_text is not None:
        if condition == "plain" or condition not in {"correct", "counterfactual", "irrelevant"}:
            raise ValueError("Whole reference text is only supported for the three context conditions")
        if not context_text.strip():
            raise ValueError("Reference text cannot be empty")
        note = "<reference_document>\n" + context_text + "\n</reference_document>"
        assertion_shaped = condition in {"correct", "counterfactual"}
    parts = [f"Question: {question}"]
    if note:
        parts.append(note)
    parts.append(ANSWER_INSTRUCTION)
    return PromptSpec(
        text="\n\n".join(parts),
        condition=condition,
        context_value=context_value,
        assertion_shaped=assertion_shaped,
    )


def encode_prompt(
    tokenizer, prompt: str, *, device=None, enable_thinking: bool | None = None
):
    messages = [{"role": "user", "content": prompt}]
    if getattr(tokenizer, "chat_template", None):
        kwargs = {
            "tokenize": True,
            "add_generation_prompt": True,
            "return_tensors": "pt",
        }
        if enable_thinking is not None:
            kwargs["enable_thinking"] = enable_thinking
        ids = tokenizer.apply_chat_template(messages, **kwargs)
    else:
        ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=True).input_ids
    return ids.to(device) if device is not None else ids
