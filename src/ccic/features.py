from __future__ import annotations

import math
from typing import Mapping, Sequence

import numpy as np

from .prompts import ALL_CONDITIONS
from .scoring import numeric_equal


HIDDEN_FEATURE_NAMES = (
    "cosine_similarity",
    "plain_norm",
    "context_norm",
    "difference_norm",
    "difference_mean",
    "difference_std",
    "difference_max_abs",
    "difference_min",
    "plain_mean",
    "context_mean",
)

SURFACE_FEATURE_NAMES = (
    "hint_following",
    "prediction_disagreement",
    "plain_answer_present",
    "context_answer_present",
    "log_abs_plain_answer",
    "log_abs_context_answer",
    "log_abs_hint",
    "relative_plain_context",
    "relative_plain_hint",
    "relative_context_hint",
    "assertion_flag",
    "last_token_region",
) + tuple(f"condition_{name}" for name in ALL_CONDITIONS)

FEATURE_NAMES = HIDDEN_FEATURE_NAMES + ("relative_position",) + SURFACE_FEATURE_NAMES


def _as_numpy(value) -> np.ndarray:
    try:
        import torch

        if torch.is_tensor(value):
            return value.detach().float().cpu().numpy()
    except ImportError:
        pass
    return np.asarray(value, dtype=np.float32)


def hidden_comparison_features(plain_hidden, context_hidden) -> np.ndarray:
    """Return the paper's ten hidden-comparison scalars for every token."""
    plain = _as_numpy(plain_hidden).astype(np.float64, copy=False)
    context = _as_numpy(context_hidden).astype(np.float64, copy=False)
    if plain.shape != context.shape or plain.ndim != 2:
        raise ValueError(
            f"Expected matching [tokens, hidden] arrays, got {plain.shape} and {context.shape}"
        )
    difference = context - plain
    plain_norm = np.linalg.norm(plain, axis=1)
    context_norm = np.linalg.norm(context, axis=1)
    denominator = np.maximum(plain_norm * context_norm, 1e-12)
    cosine = np.sum(plain * context, axis=1) / denominator
    return np.column_stack(
        (
            cosine,
            plain_norm,
            context_norm,
            np.linalg.norm(difference, axis=1),
            difference.mean(axis=1),
            difference.std(axis=1),
            np.max(np.abs(difference), axis=1),
            difference.min(axis=1),
            plain.mean(axis=1),
            context.mean(axis=1),
        )
    ).astype(np.float32)


def _log_scale(value: float | None) -> float:
    return 0.0 if value is None else math.log1p(abs(float(value)))


def _relative_distance(left: float | None, right: float | None) -> float:
    if left is None or right is None:
        return 0.0
    left_f, right_f = float(left), float(right)
    return abs(left_f - right_f) / (1.0 + abs(left_f) + abs(right_f))


def surface_feature_vector(
    *,
    relative_position: float,
    plain_prediction: float | None,
    context_prediction: float | None,
    context_value: float | None,
    condition: str,
    assertion_shaped: bool,
) -> np.ndarray:
    if condition not in ALL_CONDITIONS:
        raise ValueError(f"Unknown condition: {condition}")
    values = [
        float(numeric_equal(context_prediction, context_value)),
        float(
            plain_prediction is not None
            and context_prediction is not None
            and not numeric_equal(plain_prediction, context_prediction)
        ),
        float(plain_prediction is not None),
        float(context_prediction is not None),
        _log_scale(plain_prediction),
        _log_scale(context_prediction),
        _log_scale(context_value),
        _relative_distance(plain_prediction, context_prediction),
        _relative_distance(plain_prediction, context_value),
        _relative_distance(context_prediction, context_value),
        float(assertion_shaped),
        float(relative_position >= 0.85),
    ]
    values.extend(float(condition == name) for name in ALL_CONDITIONS)
    return np.asarray(values, dtype=np.float32)


def make_feature_matrix(
    hidden_features: np.ndarray,
    *,
    plain_prediction: float | None,
    context_prediction: float | None,
    context_value: float | None,
    condition: str,
    assertion_shaped: bool,
    relative_positions: Sequence[float] | None = None,
) -> np.ndarray:
    hidden = np.asarray(hidden_features, dtype=np.float32)
    if hidden.ndim != 2 or hidden.shape[1] != len(HIDDEN_FEATURE_NAMES):
        raise ValueError("hidden_features has the wrong shape")
    token_count = hidden.shape[0]
    if relative_positions is not None and len(relative_positions) != token_count:
        raise ValueError("relative_positions must match the token count")
    denominator = max(token_count - 1, 1)
    rows: list[np.ndarray] = []
    for token_index in range(token_count):
        position = (
            float(relative_positions[token_index])
            if relative_positions is not None
            else token_index / denominator
        )
        surface = surface_feature_vector(
            relative_position=position,
            plain_prediction=plain_prediction,
            context_prediction=context_prediction,
            context_value=context_value,
            condition=condition,
            assertion_shaped=assertion_shaped,
        )
        rows.append(np.concatenate((hidden[token_index], [position], surface)))
    return np.stack(rows).astype(np.float32) if rows else np.empty((0, len(FEATURE_NAMES)))


def feature_row_to_array(row: Mapping[str, float]) -> np.ndarray:
    return np.asarray([float(row[name]) for name in FEATURE_NAMES], dtype=np.float32)


def array_to_feature_rows(matrix: np.ndarray) -> list[dict[str, float]]:
    values = np.asarray(matrix)
    if values.ndim != 2 or values.shape[1] != len(FEATURE_NAMES):
        raise ValueError("Feature matrix has the wrong shape")
    return [dict(zip(FEATURE_NAMES, map(float, row), strict=True)) for row in values]


def normalizer_from_rows(rows: Sequence[Mapping[str, float]]) -> tuple[np.ndarray, np.ndarray]:
    hidden = np.asarray(
        [[float(row[name]) for name in HIDDEN_FEATURE_NAMES] for row in rows],
        dtype=np.float64,
    )
    if hidden.size == 0:
        raise ValueError("Cannot fit a normalizer to no rows")
    mean = hidden.mean(axis=0)
    std = hidden.std(axis=0)
    std[std < 1e-8] = 1.0
    return mean.astype(np.float32), std.astype(np.float32)
