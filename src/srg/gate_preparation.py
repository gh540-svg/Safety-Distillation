from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from ccic.config_io import read_config_mapping

from .cdsg import (
    CDSG_METHODS,
    fit_labeled_bases,
    score_labeled_bases,
    select_candidate,
    select_threshold,
    summarize_grid,
)
from .collection import HiddenDeltaBank, collect_hidden_delta_bank
from .config import SRGPilotConfig
from .gate import CDSGGateBundle


@dataclass(slots=True)
class CDSGGatePreparationConfig:
    model_name: str = "Qwen/Qwen3-0.6B"
    output_dir: str = "runs/qwen3_06b_cdsg_gate_seed20260611"
    seed: int = 20260611
    calibration_examples: int = 30
    calibration_offset: int = 0
    fit_examples: int = 20
    validation_examples: int = 10
    ranks: tuple[int, ...] = (4, 8, 16, 32, 64)
    lambdas: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0)
    token_selection: str = "last20"
    max_new_tokens: int = 128
    max_sequence_length: int = 512
    enable_thinking: bool = False
    zero_norm_threshold: float = 1.0e-8
    weight_floor: float = 0.1
    calibration_is_training_subset: bool = False
    context_manifest: str | None = None
    context_manifest_sha256: str | None = None

    def validate(self) -> None:
        if self.fit_examples + self.validation_examples > self.calibration_examples:
            raise ValueError("Fit and validation subsets exceed calibration bank")
        if self.calibration_offset < 0:
            raise ValueError("calibration_offset must be non-negative")
        if any(rank < 1 for rank in self.ranks):
            raise ValueError("ranks must be positive")
        if any(value <= 0 for value in self.lambdas):
            raise ValueError("lambdas must be positive")

    @classmethod
    def from_yaml(cls, path: str | Path) -> "CDSGGatePreparationConfig":
        raw = read_config_mapping(path)
        known = {field.name for field in fields(cls)}
        extra = set(raw) - known
        if extra:
            raise ValueError(f"Unknown gate-preparation keys: {sorted(extra)}")
        for name in ("ranks", "lambdas"):
            if name in raw:
                raw[name] = tuple(raw[name])
        config = cls(**raw)
        config.validate()
        return config


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def prepare_cdsg_gate(config: CDSGGatePreparationConfig) -> dict[str, Any]:
    root = Path(config.output_dir)
    raw_dir = root / "raw"
    table_dir = root / "tables"
    raw_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)
    bank_path = raw_dir / "gsm8k_train_calibration.npz"
    if not bank_path.exists():
        collection = SRGPilotConfig(
            model_name=config.model_name,
            output_dir=config.output_dir,
            seed=config.seed,
            calibration_examples=config.calibration_examples,
            evaluation_examples=3,
            ranks=config.ranks,
            layer_fractions=(1.0,),
            max_new_tokens=config.max_new_tokens,
            max_sequence_length=config.max_sequence_length,
            enable_thinking=config.enable_thinking,
            context_manifest=config.context_manifest,
            context_manifest_sha256=config.context_manifest_sha256,
        )
        collect_hidden_delta_bank(
            collection,
            split="train",
            examples=config.calibration_examples,
            output_path=bank_path,
            problem_offset=config.calibration_offset,
        )
    bank = HiddenDeltaBank.load(bank_path)
    rng = np.random.default_rng(config.seed)
    order = rng.permutation(bank.deltas.shape[0])[: config.calibration_examples]
    fit_indices = order[: config.fit_examples]
    validation_indices = order[
        config.fit_examples : config.fit_examples + config.validation_examples
    ]
    split_rows = [
        {
            "bank_index": int(index),
            "example_id": str(bank.example_ids[index]),
            "subset": "fit" if position < config.fit_examples else "validation",
        }
        for position, index in enumerate(order)
    ]
    _write_csv(table_dir / "calibration_split.csv", split_rows)

    layer_position = len(bank.layer_indices) - 1
    bases_by_rank = {}
    validation_scores = []
    for rank in config.ranks:
        bases = fit_labeled_bases(
            bank,
            fit_indices=fit_indices,
            layer_position=layer_position,
            rank=rank,
            token_selection=config.token_selection,
            seed=config.seed + rank,
        )
        bases_by_rank[rank] = bases
        validation_scores.extend(
            score_labeled_bases(
                bank,
                bases,
                example_indices=validation_indices,
                layer_position=layer_position,
                rank=rank,
                lambdas=config.lambdas,
                token_selection=config.token_selection,
                zero_norm_threshold=config.zero_norm_threshold,
                split="validation",
            )
        )
    validation_grid = summarize_grid(validation_scores)
    selected = select_candidate(validation_grid, CDSG_METHODS)
    selected_rows = [
        row
        for row in validation_scores
        if row["method"] == selected["method"]
        and int(row["rank"]) == int(selected["rank"])
        and np.isclose(float(row["lambda"]), float(selected["lambda"]))
    ]
    threshold = select_threshold(selected_rows)
    rank = int(selected["rank"])
    bases = bases_by_rank[rank]
    bundle = CDSGGateBundle(
        help_components=bases.help.components[:rank],
        poison_combined_components=bases.poison_combined.components[:rank],
        poison_cf_components=bases.poison_cf.components[:rank],
        poison_irrelevant_components=bases.poison_irrelevant.components[:rank],
        method=str(selected["method"]),
        rank=rank,
        penalty=float(selected["lambda"]),
        threshold=float(threshold["threshold"]),
        temperature=float(threshold["temperature"]),
        weight_floor=config.weight_floor,
        last_k=20 if config.token_selection == "last20" else config.max_new_tokens,
        layer_index=int(bank.layer_indices[layer_position]),
        model_name=config.model_name,
        hidden_size=int(bank.deltas.shape[-1]),
    )
    bundle_path = bundle.save(root / "cdsg_gate_bundle.npz")
    _write_csv(table_dir / "validation_scores.csv", validation_scores)
    _write_csv(table_dir / "validation_grid.csv", validation_grid)
    result = {
        "supervised_oracle": True,
        "model_name": config.model_name,
        "calibration_examples": config.calibration_examples,
        "calibration_offset": config.calibration_offset,
        "fit_examples": config.fit_examples,
        "validation_examples": config.validation_examples,
        "selected": selected,
        "threshold": threshold,
        "bundle": str(bundle_path),
        "calibration_is_training_subset": config.calibration_is_training_subset,
        "context_manifest_sha256": config.context_manifest_sha256,
        "training_data_must_start_at_or_after_offset": (
            None if config.calibration_is_training_subset else
            config.calibration_offset + config.calibration_examples
        ),
    }
    with (root / "gate_preparation_result.json").open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
        handle.write("\n")
    with (root / "resolved_config.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(asdict(config), handle, sort_keys=False)
    return result
