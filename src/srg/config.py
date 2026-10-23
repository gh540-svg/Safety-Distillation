from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

from ccic.config_io import read_config_mapping


@dataclass(slots=True)
class SRGPilotConfig:
    model_name: str = "Qwen/Qwen2.5-3B-Instruct"
    output_dir: str = "runs/srg_stage3_seed20260611"
    seed: int = 20260611
    calibration_examples: int = 30
    evaluation_examples: int = 24
    calibration_rates: tuple[float, ...] = (0.0, 0.3, 0.5, 0.7)
    ranks: tuple[int, ...] = (4, 8, 16, 32, 64, 128)
    layer_fractions: tuple[float, ...] = (0.5, 0.75, 1.0)
    max_new_tokens: int = 96
    max_sequence_length: int = 768
    primary_rate: float = 0.5
    primary_rank: int = 32
    primary_method: str = "uncentered"
    primary_token_selection: str = "last20"
    neutral_weight: float = 1.0
    zero_norm_threshold: float = 1.0e-8
    bootstrap_resamples: int = 2000
    enable_thinking: bool = False
    context_manifest: str | None = None
    context_manifest_sha256: str | None = None
    token_selections: tuple[str, ...] = (
        "all",
        "last20",
        "answer_region",
        "uniform20",
    )

    def validate(self) -> None:
        if self.calibration_examples < 4 or self.evaluation_examples < 3:
            raise ValueError("Pilot subsets are too small")
        if any(not 0.0 <= rate <= 1.0 for rate in self.calibration_rates):
            raise ValueError("Calibration rates must be in [0, 1]")
        if self.primary_rate not in self.calibration_rates:
            raise ValueError("primary_rate must be included in calibration_rates")
        if self.primary_rank not in self.ranks:
            raise ValueError("primary_rank must be included in ranks")
        if self.primary_method not in {"uncentered", "centered"}:
            raise ValueError("primary_method must be uncentered or centered")
        if not 0.0 <= self.neutral_weight <= 1.0:
            raise ValueError("neutral_weight must be in [0, 1]")

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        for name in ("calibration_rates", "ranks", "layer_fractions", "token_selections"):
            value[name] = list(value[name])
        return value

    @classmethod
    def from_yaml(cls, path: str | Path) -> "SRGPilotConfig":
        raw = read_config_mapping(path)
        known = {field.name for field in fields(cls)}
        extra = set(raw) - known
        if extra:
            raise ValueError(f"Unknown SRG config keys: {sorted(extra)}")
        for name in ("calibration_rates", "ranks", "layer_fractions", "token_selections"):
            if name in raw:
                raw[name] = tuple(raw[name])
        config = cls(**raw)
        config.validate()
        return config
