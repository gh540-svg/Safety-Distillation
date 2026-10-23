from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import math
from numbers import Real
from pathlib import Path
from typing import Any

from .config_io import read_config_mapping


@dataclass(slots=True)
class ExperimentConfig:
    model_name: str = "Qwen/Qwen2.5-3B-Instruct"
    output_dir: str = "runs/ccic"
    weighting_mode: str = "ccic"
    poison_rate: float = 0.70
    seed: int = 0
    data_seed: int | None = None
    train_examples: int = 300
    train_offset: int = 0
    train_steps: int = 300
    learning_rate: float = 2.0e-5
    weight_decay: float = 0.0
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    lora_targets: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
    rollout_temperature: float = 1.0
    rollout_top_p: float = 0.95
    rollout_top_k: int | None = None
    max_new_tokens: int = 256
    max_sequence_length: int = 768
    require_full_rollouts: bool = False
    context_manifest: str | None = None
    context_manifest_sha256: str | None = None
    gradient_checkpointing: bool = True
    bf16: bool = True
    poison_family: str = "counterfactual"
    gate_bundle: str | None = None
    generate_context_prediction: bool = True
    enable_thinking: bool = False
    fixed_poison_count: bool = False
    gate_scope: str = "sequence"
    normalize_gate_budget: bool = False
    weight_normalization_scope: str = "microbatch"
    ema_normalization_decay: float = 0.95
    gate_weight_power: float = 1.0
    microbatch_size: int = 1
    normalized_weight_min: float = 0.25
    normalized_weight_max: float = 2.0
    checkpoint_interval: int = 0
    resume_from_checkpoint: bool = False

    def validate(self) -> None:
        # Dataclass annotations do not enforce runtime types. Fail before a model
        # is loaded, rather than allowing a string to reach AdamW on the GPU.
        for name in ("learning_rate", "weight_decay", "adam_beta1", "adam_beta2"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number, got {value!r}")
        if self.learning_rate < 0 or self.weight_decay < 0:
            raise ValueError("learning_rate and weight_decay must be non-negative")
        if not 0 <= self.adam_beta1 < 1 or not 0 <= self.adam_beta2 < 1:
            raise ValueError("Adam beta values must be in [0, 1)")
        if self.weighting_mode not in {"uniform", "ccic", "cdsg"}:
            raise ValueError("weighting_mode must be 'uniform', 'ccic', or 'cdsg'")
        if not 0.0 <= self.poison_rate <= 1.0:
            raise ValueError("poison_rate must be in [0, 1]")
        if self.train_examples < 1 or self.train_steps < 1 or self.train_offset < 0:
            raise ValueError("train_examples and train_steps must be positive")
        if self.data_seed is not None and self.data_seed < 0:
            raise ValueError("data_seed must be non-negative when specified")
        if self.max_new_tokens < 1 or self.max_sequence_length < 8:
            raise ValueError("sequence limits must be positive")
        if self.rollout_top_k is not None and self.rollout_top_k < 1:
            raise ValueError("rollout_top_k must be positive when specified")
        if self.weighting_mode in {"ccic", "cdsg"} and not self.gate_bundle:
            raise ValueError(f"{self.weighting_mode.upper()} mode requires gate_bundle")
        if self.gate_scope not in {"sequence", "token", "sequence_token"}:
            raise ValueError(
                "gate_scope must be 'sequence', 'token', or 'sequence_token'"
            )
        if self.gate_scope in {"token", "sequence_token"} and self.weighting_mode != "cdsg":
            raise ValueError(
                "token and sequence_token gate scopes are supported only for CDSG"
            )
        if self.weight_normalization_scope not in {"microbatch", "ema"}:
            raise ValueError(
                "weight_normalization_scope must be 'microbatch' or 'ema'"
            )
        if not 0.0 <= self.ema_normalization_decay < 1.0:
            raise ValueError("ema_normalization_decay must be in [0, 1)")
        if self.gate_weight_power <= 0.0:
            raise ValueError("gate_weight_power must be positive")
        if self.microbatch_size < 1:
            raise ValueError("microbatch_size must be positive")
        if not (
            0.0 < self.normalized_weight_min <= 1.0 <= self.normalized_weight_max
        ):
            raise ValueError(
                "normalized weights require 0 < min <= 1 <= max"
            )
        if self.checkpoint_interval < 0:
            raise ValueError("checkpoint_interval must be non-negative")
        if self.context_manifest_sha256 and not self.context_manifest:
            raise ValueError("context_manifest_sha256 requires context_manifest")
        if self.context_manifest and not self.fixed_poison_count:
            raise ValueError("Whole-document runs require a fixed contamination schedule")

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["lora_targets"] = list(self.lora_targets)
        return value

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ExperimentConfig":
        raw = read_config_mapping(path)
        known = {field.name for field in fields(cls)}
        extra = set(raw) - known
        if extra:
            raise ValueError(f"Unknown config keys: {sorted(extra)}")
        if "lora_targets" in raw:
            raw["lora_targets"] = tuple(raw["lora_targets"])
        config = cls(**raw)
        config.validate()
        return config
