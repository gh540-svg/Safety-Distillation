from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

import joblib
import numpy as np
from sklearn.neural_network import MLPRegressor

from .features import (
    FEATURE_NAMES,
    HIDDEN_FEATURE_NAMES,
    hidden_comparison_features,
    make_feature_matrix,
    normalizer_from_rows,
)


PREDICTOR_RANDOM_SEED = 20260611


def reliability_label(
    *,
    plain_correct: bool,
    context_correct: bool,
) -> float:
    if context_correct and not plain_correct:
        return 1.0
    if plain_correct and not context_correct:
        return 0.0
    return 0.5


@dataclass
class GateBundle:
    predictor: Any
    normalizers: dict[str, dict[str, np.ndarray]]
    feature_names: tuple[str, ...] = FEATURE_NAMES
    metadata: dict[str, Any] = field(default_factory=dict)

    def _normalizer(self, model_family: str) -> tuple[np.ndarray, np.ndarray]:
        if model_family in self.normalizers:
            item = self.normalizers[model_family]
            return np.asarray(item["mean"]), np.asarray(item["std"])
        if not self.normalizers:
            raise ValueError("Gate bundle contains no normalizers")
        means = np.stack([np.asarray(item["mean"]) for item in self.normalizers.values()])
        stds = np.stack([np.asarray(item["std"]) for item in self.normalizers.values()])
        return means.mean(axis=0), stds.mean(axis=0)

    def transform(self, raw_features: np.ndarray, model_family: str) -> np.ndarray:
        matrix = np.asarray(raw_features, dtype=np.float32).copy()
        if matrix.ndim != 2 or matrix.shape[1] != len(self.feature_names):
            raise ValueError("Feature matrix does not match the saved schema")
        mean, std = self._normalizer(model_family)
        matrix[:, : len(HIDDEN_FEATURE_NAMES)] = (
            matrix[:, : len(HIDDEN_FEATURE_NAMES)] - mean
        ) / std
        return matrix

    def predict_matrix(self, raw_features: np.ndarray, model_family: str) -> np.ndarray:
        transformed = self.transform(raw_features, model_family)
        return np.clip(self.predictor.predict(transformed), 0.0, 1.0).astype(np.float32)

    def predict_from_states(
        self,
        plain_hidden,
        context_hidden,
        *,
        model_family: str,
        plain_prediction: float | None,
        context_prediction: float | None,
        context_value: float | None,
        condition: str,
        assertion_shaped: bool,
    ) -> np.ndarray:
        hidden = hidden_comparison_features(plain_hidden, context_hidden)
        raw = make_feature_matrix(
            hidden,
            plain_prediction=plain_prediction,
            context_prediction=context_prediction,
            context_value=context_value,
            condition=condition,
            assertion_shaped=assertion_shaped,
        )
        return self.predict_matrix(raw, model_family)

    def save(self, path: str | Path) -> None:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, output)

    @classmethod
    def load(cls, path: str | Path) -> "GateBundle":
        value = joblib.load(path)
        if not isinstance(value, cls):
            raise TypeError("Saved object is not a GateBundle")
        if tuple(value.feature_names) != FEATURE_NAMES:
            raise ValueError("Saved feature schema does not match this implementation")
        return value


def read_trace_rows(paths: Iterable[str | Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in paths:
        with Path(path).open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                row = json.loads(line)
                missing = set(FEATURE_NAMES + ("label", "model_family")) - set(row)
                if missing:
                    raise ValueError(f"{path}:{line_number} missing {sorted(missing)}")
                rows.append(row)
    if not rows:
        raise ValueError("No trace rows found")
    return rows


def fit_gate(rows: list[Mapping[str, Any]]) -> tuple[GateBundle, dict[str, float]]:
    families = sorted({str(row["model_family"]) for row in rows})
    normalizers: dict[str, dict[str, np.ndarray]] = {}
    for family in families:
        family_rows = [row for row in rows if str(row["model_family"]) == family]
        mean, std = normalizer_from_rows(family_rows)
        normalizers[family] = {"mean": mean, "std": std}

    raw = np.asarray(
        [[float(row[name]) for name in FEATURE_NAMES] for row in rows], dtype=np.float32
    )
    labels = np.asarray([float(row["label"]) for row in rows], dtype=np.float32)

    transformed = raw.copy()
    for family in families:
        indices = np.asarray(
            [str(row["model_family"]) == family for row in rows], dtype=bool
        )
        item = normalizers[family]
        transformed[indices, : len(HIDDEN_FEATURE_NAMES)] = (
            transformed[indices, : len(HIDDEN_FEATURE_NAMES)] - item["mean"]
        ) / item["std"]

    predictor = MLPRegressor(
        hidden_layer_sizes=(64, 32),
        learning_rate_init=1e-3,
        alpha=1e-3,
        max_iter=400,
        random_state=PREDICTOR_RANDOM_SEED,
    )
    predictor.fit(transformed, labels)
    predictions = np.clip(predictor.predict(transformed), 0.0, 1.0)
    metrics = {
        "rows": float(len(rows)),
        "families": float(len(families)),
        "training_mse": float(np.mean((predictions - labels) ** 2)),
        "mean_prediction": float(predictions.mean()),
        "mean_label": float(labels.mean()),
    }
    bundle = GateBundle(
        predictor=predictor,
        normalizers=normalizers,
        metadata={
            "predictor": "sklearn.neural_network.MLPRegressor",
            "hidden_layers": [64, 32],
            "learning_rate_init": 1e-3,
            "alpha": 1e-3,
            "max_iter": 400,
            "random_state": PREDICTOR_RANDOM_SEED,
            "surface_feature_note": (
                "Independent reconstruction of groups disclosed in the PDF; see README."
            ),
        },
    )
    return bundle, metrics

