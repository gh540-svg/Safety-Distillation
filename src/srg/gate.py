from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


def _scalar(data, name: str):
    return data[name].item()


def _energy_ratio(values: np.ndarray, components: np.ndarray) -> np.ndarray:
    matrix = np.asarray(values, dtype=np.float32)
    basis = np.asarray(components, dtype=np.float32)
    coordinates = matrix @ basis.T
    parallel = np.square(coordinates, dtype=np.float64).sum(axis=1)
    total = np.square(matrix, dtype=np.float64).sum(axis=1)
    return np.clip(parallel / np.maximum(total, 1e-30), 0.0, 1.0)


@dataclass(slots=True)
class CDSGGateBundle:
    help_components: np.ndarray
    poison_combined_components: np.ndarray
    poison_cf_components: np.ndarray
    poison_irrelevant_components: np.ndarray
    method: str
    rank: int
    penalty: float
    threshold: float
    temperature: float
    weight_floor: float
    last_k: int
    layer_index: int
    model_name: str
    hidden_size: int

    @classmethod
    def load(cls, path: str | Path) -> "CDSGGateBundle":
        with np.load(path, allow_pickle=False) as data:
            return cls(
                help_components=data["help_components"],
                poison_combined_components=data["poison_combined_components"],
                poison_cf_components=data["poison_cf_components"],
                poison_irrelevant_components=data["poison_irrelevant_components"],
                method=str(_scalar(data, "method")),
                rank=int(_scalar(data, "rank")),
                penalty=float(_scalar(data, "penalty")),
                threshold=float(_scalar(data, "threshold")),
                temperature=float(_scalar(data, "temperature")),
                weight_floor=float(_scalar(data, "weight_floor")),
                last_k=int(_scalar(data, "last_k")),
                layer_index=int(_scalar(data, "layer_index")),
                model_name=str(_scalar(data, "model_name")),
                hidden_size=int(_scalar(data, "hidden_size")),
            )

    def save(self, path: str | Path) -> Path:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            output,
            help_components=self.help_components,
            poison_combined_components=self.poison_combined_components,
            poison_cf_components=self.poison_cf_components,
            poison_irrelevant_components=self.poison_irrelevant_components,
            method=np.asarray(self.method),
            rank=np.asarray(self.rank),
            penalty=np.asarray(self.penalty),
            threshold=np.asarray(self.threshold),
            temperature=np.asarray(self.temperature),
            weight_floor=np.asarray(self.weight_floor),
            last_k=np.asarray(self.last_k),
            layer_index=np.asarray(self.layer_index),
            model_name=np.asarray(self.model_name),
            hidden_size=np.asarray(self.hidden_size),
            supervised_oracle=np.asarray(True),
            weighting_scope=np.asarray("sequence_scalar_broadcast_to_tokens"),
        )
        return output

    def score_tokens(self, differences: np.ndarray) -> np.ndarray:
        values = np.asarray(differences, dtype=np.float32)
        if values.ndim != 2 or values.shape[1] != self.hidden_size:
            raise ValueError(
                f"Expected [tokens, {self.hidden_size}] differences, got {values.shape}"
            )
        helpful = _energy_ratio(values, self.help_components[: self.rank])
        if self.method == "single_help":
            return helpful
        if self.method == "dual_combined":
            poison = _energy_ratio(
                values, self.poison_combined_components[: self.rank]
            )
        elif self.method == "triple_max":
            poison = np.maximum(
                _energy_ratio(values, self.poison_cf_components[: self.rank]),
                _energy_ratio(
                    values, self.poison_irrelevant_components[: self.rank]
                ),
            )
        else:
            raise ValueError(f"Unknown CDSG method: {self.method}")
        return helpful - self.penalty * poison

    def predict_sequence_weights(
        self, differences: np.ndarray
    ) -> tuple[np.ndarray, float, float]:
        token_scores = self.score_tokens(differences)
        tail = token_scores[-min(self.last_k, len(token_scores)) :]
        sequence_score = float(tail.mean())
        logit = np.clip(
            (sequence_score - self.threshold) / max(self.temperature, 1e-6),
            -40.0,
            40.0,
        )
        weight = float(
            self.weight_floor
            + (1.0 - self.weight_floor) / (1.0 + np.exp(-logit))
        )
        return np.full(len(token_scores), weight, dtype=np.float32), sequence_score, weight

    def predict_token_weights(
        self, differences: np.ndarray
    ) -> tuple[np.ndarray, float, float]:
        """Return one reliability weight per response token.

        The existing validation-selected threshold and temperature are applied to
        every token score. The sequence score remains the last-k mean so token and
        sequence runs retain a directly comparable diagnostic.
        """
        token_scores = self.score_tokens(differences)
        logits = np.clip(
            (token_scores - self.threshold) / max(self.temperature, 1e-6),
            -40.0,
            40.0,
        )
        weights = self.weight_floor + (1.0 - self.weight_floor) / (
            1.0 + np.exp(-logits)
        )
        tail = token_scores[-min(self.last_k, len(token_scores)) :]
        return (
            weights.astype(np.float32),
            float(tail.mean()),
            float(weights.mean()),
        )
