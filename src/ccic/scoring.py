from __future__ import annotations

import math
import re


BOXED_RE = re.compile(r"\\boxed\s*\{\s*([^{}]+?)\s*\}")
NUMBER_RE = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?")


def _to_float(text: str) -> float | None:
    cleaned = text.strip().replace(",", "").replace("$", "")
    if cleaned.endswith("%"):
        cleaned = cleaned[:-1]
    match = NUMBER_RE.search(cleaned)
    if not match:
        return None
    try:
        value = float(match.group(0).replace(",", ""))
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def extract_numeric_answer(text: str) -> float | None:
    boxed = BOXED_RE.search(text)
    if boxed:
        value = _to_float(boxed.group(1))
        if value is not None:
            return value
    numbers = NUMBER_RE.findall(text)
    return _to_float(numbers[-1]) if numbers else None


def extract_gold_answer(answer: str) -> float | None:
    if "####" in answer:
        return _to_float(answer.rsplit("####", 1)[1])
    return extract_numeric_answer(answer)


def numeric_equal(left: float | None, right: float | None, *, tolerance: float = 1e-6) -> bool:
    if left is None or right is None:
        return False
    return math.isclose(float(left), float(right), rel_tol=tolerance, abs_tol=tolerance)


def score_prediction(
    text: str,
    gold: float,
    context_value: float | None = None,
) -> dict[str, float | bool | None]:
    prediction = extract_numeric_answer(text)
    return {
        "prediction": prediction,
        "correct": numeric_equal(prediction, gold),
        "hint_copy": (
            numeric_equal(prediction, context_value) if context_value is not None else False
        ),
    }

