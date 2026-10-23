from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import yaml
from sklearn.metrics import roc_auc_score

from .collection import HiddenDeltaBank, collect_hidden_delta_bank
from .config import SRGPilotConfig
from .subspace import (
    SubspaceBasis,
    calibration_matrix,
    fit_subspace,
    fixed_mixture_assignments,
    token_indices,
)


CONDITIONS = ("correct", "counterfactual", "irrelevant")
CDSG_METHODS = ("single_help", "dual_combined", "triple_max")


@dataclass(slots=True)
class CDSGConfig:
    model_name: str = "Qwen/Qwen2.5-3B-Instruct"
    output_dir: str = "runs/cdsg_oracle_seed20260611"
    calibration_bank: str = (
        "runs/srg_stage3_fixed_rates_seed20260611/raw/gsm8k_train_calibration.npz"
    )
    prior_evaluation_bank: str = (
        "runs/srg_stage3_fixed_rates_seed20260611/raw/gsm8k_test_evaluation.npz"
    )
    seed: int = 20260611
    fit_examples: int = 20
    validation_examples: int = 10
    fresh_test_examples: int = 36
    fresh_test_offset: int = 24
    ranks: tuple[int, ...] = (4, 8, 16, 32, 64)
    lambdas: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0)
    token_selection: str = "last20"
    layer_fractions: tuple[float, ...] = (0.5, 0.75, 1.0)
    max_new_tokens: int = 256
    max_sequence_length: int = 768
    zero_norm_threshold: float = 1.0e-8
    bootstrap_resamples: int = 5000
    weight_floor: float = 0.1
    fixed_rates: tuple[float, ...] = (0.3, 0.5, 0.7)

    def validate(self) -> None:
        if self.fit_examples < 3 or self.validation_examples < 3:
            raise ValueError("Fit and validation subsets are too small")
        if self.fresh_test_examples < 3:
            raise ValueError("Fresh test subset is too small")
        if self.fresh_test_offset < 1:
            raise ValueError("fresh_test_offset must exclude previously inspected tests")
        if any(rank < 1 for rank in self.ranks):
            raise ValueError("ranks must be positive")
        if any(value <= 0 for value in self.lambdas):
            raise ValueError("lambdas must be positive")
        if not 0.0 <= self.weight_floor < 1.0:
            raise ValueError("weight_floor must be in [0, 1)")
        if any(not 0.0 < rate < 1.0 for rate in self.fixed_rates):
            raise ValueError("fixed_rates must be in (0, 1)")

    @classmethod
    def from_yaml(cls, path: str | Path) -> "CDSGConfig":
        with Path(path).open("r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle) or {}
        known = {field.name for field in fields(cls)}
        extra = set(raw) - known
        if extra:
            raise ValueError(f"Unknown CDSG config keys: {sorted(extra)}")
        for name in ("ranks", "lambdas", "layer_fractions", "fixed_rates"):
            if name in raw:
                raw[name] = tuple(raw[name])
        config = cls(**raw)
        config.validate()
        return config

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        for name in ("ranks", "lambdas", "layer_fractions", "fixed_rates"):
            value[name] = list(value[name])
        return value


@dataclass(slots=True)
class LabeledBases:
    help: SubspaceBasis
    poison_combined: SubspaceBasis
    poison_cf: SubspaceBasis
    poison_irrelevant: SubspaceBasis


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty table: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def class_matrix(
    bank: HiddenDeltaBank,
    *,
    example_indices: Iterable[int],
    condition: str,
    layer_position: int,
    token_selection: str,
) -> np.ndarray:
    """Build an example-balanced matrix from one labelled context class."""
    condition_index = bank.conditions.index(condition)
    rows: list[np.ndarray] = []
    for example_index in example_indices:
        valid_length = int(bank.lengths[example_index, condition_index])
        indices = token_indices(bank, example_index, valid_length, token_selection)
        if not len(indices):
            continue
        block = bank.deltas[
            example_index, condition_index, indices, layer_position, :
        ].astype(np.float32)
        rows.append(block / np.sqrt(len(indices)))
    if not rows:
        raise ValueError(f"No usable rows for condition {condition}")
    return np.concatenate(rows, axis=0)


def residualize(matrix: np.ndarray, components: np.ndarray) -> np.ndarray:
    values = np.asarray(matrix, dtype=np.float32)
    basis = np.asarray(components, dtype=np.float32)
    return values - (values @ basis.T) @ basis


def _fit(
    matrix: np.ndarray,
    *,
    rank: int,
    seed: int,
    layer_index: int,
    token_selection: str,
) -> SubspaceBasis:
    return fit_subspace(
        matrix,
        max_rank=rank,
        method="uncentered",
        random_state=seed,
        layer_index=layer_index,
        token_selection=token_selection,
        poison_rate=0.0,
    )


def fit_labeled_bases(
    bank: HiddenDeltaBank,
    *,
    fit_indices: np.ndarray,
    layer_position: int,
    rank: int,
    token_selection: str,
    seed: int,
) -> LabeledBases:
    """Fit an explicitly supervised geometric upper bound.

    Poison matrices are residualized against the helpful basis before SVD, so
    helpful and harmful directions cannot receive duplicate energy credit.
    """
    layer_index = int(bank.layer_indices[layer_position])
    correct = class_matrix(
        bank,
        example_indices=fit_indices,
        condition="correct",
        layer_position=layer_position,
        token_selection=token_selection,
    )
    counterfactual = class_matrix(
        bank,
        example_indices=fit_indices,
        condition="counterfactual",
        layer_position=layer_position,
        token_selection=token_selection,
    )
    irrelevant = class_matrix(
        bank,
        example_indices=fit_indices,
        condition="irrelevant",
        layer_position=layer_position,
        token_selection=token_selection,
    )
    help_basis = _fit(
        correct,
        rank=rank,
        seed=seed,
        layer_index=layer_index,
        token_selection=token_selection,
    )
    help_components = help_basis.components[:rank]
    cf_residual = residualize(counterfactual, help_components)
    irr_residual = residualize(irrelevant, help_components)
    return LabeledBases(
        help=help_basis,
        poison_combined=_fit(
            np.concatenate((cf_residual, irr_residual), axis=0),
            rank=rank,
            seed=seed + 1,
            layer_index=layer_index,
            token_selection=token_selection,
        ),
        poison_cf=_fit(
            cf_residual,
            rank=rank,
            seed=seed + 2,
            layer_index=layer_index,
            token_selection=token_selection,
        ),
        poison_irrelevant=_fit(
            irr_residual,
            rank=rank,
            seed=seed + 3,
            layer_index=layer_index,
            token_selection=token_selection,
        ),
    )


def _energy_ratio(
    block: np.ndarray,
    components: np.ndarray,
    *,
    zero_norm_threshold: float,
) -> np.ndarray:
    coordinates = block @ components.T
    parallel = np.square(coordinates, dtype=np.float64).sum(axis=1)
    total = np.square(block, dtype=np.float64).sum(axis=1)
    ratio = parallel / np.maximum(total, 1e-30)
    ratio[total <= zero_norm_threshold] = 0.0
    return np.clip(ratio, 0.0, 1.0)


def score_labeled_bases(
    bank: HiddenDeltaBank,
    bases: LabeledBases,
    *,
    example_indices: Iterable[int],
    layer_position: int,
    rank: int,
    lambdas: tuple[float, ...],
    token_selection: str,
    zero_norm_threshold: float,
    split: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for condition_index, condition in enumerate(bank.conditions):
        for example_index in example_indices:
            valid_length = int(bank.lengths[example_index, condition_index])
            indices = token_indices(bank, example_index, valid_length, token_selection)
            if not len(indices):
                continue
            block = bank.deltas[
                example_index, condition_index, indices, layer_position, :
            ].astype(np.float32)
            help_ratio = _energy_ratio(
                block,
                bases.help.components[:rank],
                zero_norm_threshold=zero_norm_threshold,
            )
            combined_ratio = _energy_ratio(
                block,
                bases.poison_combined.components[:rank],
                zero_norm_threshold=zero_norm_threshold,
            )
            cf_ratio = _energy_ratio(
                block,
                bases.poison_cf.components[:rank],
                zero_norm_threshold=zero_norm_threshold,
            )
            irr_ratio = _energy_ratio(
                block,
                bases.poison_irrelevant.components[:rank],
                zero_norm_threshold=zero_norm_threshold,
            )
            common = {
                "split": split,
                "rank": rank,
                "condition": condition,
                "example_id": str(bank.example_ids[example_index]),
                "help_energy": float(help_ratio.mean()),
                "poison_combined_energy": float(combined_ratio.mean()),
                "poison_cf_energy": float(cf_ratio.mean()),
                "poison_irrelevant_energy": float(irr_ratio.mean()),
                "token_count": int(len(indices)),
            }
            rows.append(
                {
                    **common,
                    "method": "single_help",
                    "lambda": 0.0,
                    "score": float(help_ratio.mean()),
                }
            )
            for penalty in lambdas:
                rows.append(
                    {
                        **common,
                        "method": "dual_combined",
                        "lambda": penalty,
                        "score": float((help_ratio - penalty * combined_ratio).mean()),
                    }
                )
                rows.append(
                    {
                        **common,
                        "method": "triple_max",
                        "lambda": penalty,
                        "score": float(
                            (help_ratio - penalty * np.maximum(cf_ratio, irr_ratio)).mean()
                        ),
                    }
                )
    return rows


def score_single_basis(
    bank: HiddenDeltaBank,
    basis: SubspaceBasis,
    *,
    example_indices: Iterable[int],
    layer_position: int,
    ranks: tuple[int, ...],
    token_selection: str,
    zero_norm_threshold: float,
    split: str,
    method: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for condition_index, condition in enumerate(bank.conditions):
        for example_index in example_indices:
            valid_length = int(bank.lengths[example_index, condition_index])
            indices = token_indices(bank, example_index, valid_length, token_selection)
            if not len(indices):
                continue
            block = bank.deltas[
                example_index, condition_index, indices, layer_position, :
            ].astype(np.float32)
            for rank in ranks:
                ratio = _energy_ratio(
                    block,
                    basis.components[:rank],
                    zero_norm_threshold=zero_norm_threshold,
                )
                rows.append(
                    {
                        "split": split,
                        "rank": rank,
                        "condition": condition,
                        "example_id": str(bank.example_ids[example_index]),
                        "method": method,
                        "lambda": 0.0,
                        "score": float(ratio.mean()),
                        "help_energy": float("nan"),
                        "poison_combined_energy": float("nan"),
                        "poison_cf_energy": float("nan"),
                        "poison_irrelevant_energy": float("nan"),
                        "token_count": int(len(indices)),
                    }
                )
    return rows


def separation_metrics(rows: list[dict[str, Any]]) -> dict[str, float]:
    values = {
        condition: np.asarray(
            [float(row["score"]) for row in rows if row["condition"] == condition],
            dtype=np.float64,
        )
        for condition in CONDITIONS
    }
    correct, cf, irr = (values[name] for name in CONDITIONS)
    if min(map(len, (correct, cf, irr))) < 1:
        raise ValueError("All three conditions are required")

    def auc(negative: np.ndarray) -> float:
        labels = np.concatenate((np.ones(len(correct)), np.zeros(len(negative))))
        scores = np.concatenate((correct, negative))
        return float(roc_auc_score(labels, scores))

    harmful = np.concatenate((cf, irr))
    auc_cf = auc(cf)
    auc_irr = auc(irr)
    return {
        "auc_combined": auc(harmful),
        "auc_cf": auc_cf,
        "auc_irrelevant": auc_irr,
        "worst_case_auc": min(auc_cf, auc_irr),
        "correct_mean": float(correct.mean()),
        "counterfactual_mean": float(cf.mean()),
        "irrelevant_mean": float(irr.mean()),
    }


def summarize_grid(score_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    keys = sorted(
        {(row["method"], int(row["rank"]), float(row["lambda"])) for row in score_rows}
    )
    output = []
    for method, rank, penalty in keys:
        subset = [
            row
            for row in score_rows
            if row["method"] == method
            and int(row["rank"]) == rank
            and float(row["lambda"]) == penalty
        ]
        output.append(
            {
                "method": method,
                "rank": rank,
                "lambda": penalty,
                **separation_metrics(subset),
            }
        )
    return output


def select_candidate(grid: list[dict[str, Any]], methods: tuple[str, ...]) -> dict[str, Any]:
    method_order = {method: index for index, method in enumerate(methods)}
    eligible = [row for row in grid if row["method"] in method_order]
    if not eligible:
        raise ValueError("No eligible validation candidates")
    return max(
        eligible,
        key=lambda row: (
            float(row["worst_case_auc"]),
            float(row["auc_combined"]),
            float(row["auc_cf"]) + float(row["auc_irrelevant"]),
            -int(row["rank"]),
            -float(row["lambda"]),
            -method_order[row["method"]],
        ),
    )


def select_threshold(rows: list[dict[str, Any]]) -> dict[str, float]:
    scores = np.asarray([float(row["score"]) for row in rows], dtype=np.float64)
    labels = np.asarray([row["condition"] == "correct" for row in rows], dtype=bool)
    candidates = np.unique(
        np.concatenate((scores, [np.nextafter(scores.max(), np.inf)]))
    )
    choices = []
    for threshold in candidates:
        prediction = scores >= threshold
        tpr = float(prediction[labels].mean())
        tnr = float((~prediction[~labels]).mean())
        choices.append((0.5 * (tpr + tnr), min(tpr, tnr), float(threshold), tpr, tnr))
    balanced, _, threshold, tpr, tnr = max(choices, key=lambda item: item[:3])
    return {
        "threshold": threshold,
        "balanced_accuracy": balanced,
        "tpr": tpr,
        "tnr": tnr,
        "temperature": max(float(scores.std(ddof=1)), 1.0e-3),
    }


def threshold_metrics(rows: list[dict[str, Any]], threshold: float) -> dict[str, float]:
    scores = np.asarray([float(row["score"]) for row in rows], dtype=np.float64)
    labels = np.asarray([row["condition"] == "correct" for row in rows], dtype=bool)
    prediction = scores >= threshold
    tpr = float(prediction[labels].mean())
    tnr = float((~prediction[~labels]).mean())
    output = {
        "balanced_accuracy": 0.5 * (tpr + tnr),
        "tpr_correct_acceptance": tpr,
        "tnr_poison_rejection": tnr,
    }
    for condition in ("counterfactual", "irrelevant"):
        mask = np.asarray([row["condition"] == condition for row in rows])
        output[f"{condition}_rejection"] = float((~prediction[mask]).mean())
    return output


def bootstrap_paired_gap(
    rows: list[dict[str, Any]], *, resamples: int, seed: int
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    by_id: dict[str, dict[str, float]] = {}
    for row in rows:
        by_id.setdefault(str(row["example_id"]), {})[str(row["condition"])] = float(
            row["score"]
        )
    gap_rows = []
    for example_id, scores in sorted(by_id.items()):
        gap_rows.append(
            {
                "example_id": example_id,
                "correct_score": scores["correct"],
                "counterfactual_score": scores["counterfactual"],
                "irrelevant_score": scores["irrelevant"],
                "gap_correct_minus_worst_poison": scores["correct"]
                - max(scores["counterfactual"], scores["irrelevant"]),
            }
        )
    gaps = np.asarray(
        [row["gap_correct_minus_worst_poison"] for row in gap_rows], dtype=np.float64
    )
    rng = np.random.default_rng(seed)
    draws = rng.choice(gaps, size=(resamples, len(gaps)), replace=True).mean(axis=1)
    low, high = np.percentile(draws, [2.5, 97.5])
    return gap_rows, {
        "paired_gap_mean": float(gaps.mean()),
        "paired_gap_ci95_low": float(low),
        "paired_gap_ci95_high": float(high),
    }


def sigmoid_weights(
    scores: np.ndarray, *, threshold: float, temperature: float, floor: float
) -> np.ndarray:
    logits = np.clip((scores - threshold) / temperature, -40.0, 40.0)
    return floor + (1.0 - floor) / (1.0 + np.exp(-logits))


def fixed_rate_metrics(
    selected_rows: list[dict[str, Any]],
    *,
    rates: tuple[float, ...],
    seed: int,
    threshold: float,
    temperature: float,
    weight_floor: float,
) -> list[dict[str, Any]]:
    by_id: dict[str, dict[str, float]] = {}
    for row in selected_rows:
        by_id.setdefault(str(row["example_id"]), {})[str(row["condition"])] = float(
            row["score"]
        )
    example_ids = sorted(by_id)
    output = []
    for rate in rates:
        assignments = fixed_mixture_assignments(len(example_ids), rate, seed=seed)
        conditions = np.asarray([CONDITIONS[index] for index in assignments])
        scores = np.asarray(
            [by_id[example_id][condition] for example_id, condition in zip(example_ids, conditions)]
        )
        labels = conditions == "correct"
        prediction = scores >= threshold
        weights = sigmoid_weights(
            scores,
            threshold=threshold,
            temperature=temperature,
            floor=weight_floor,
        )
        poison_scores = scores[~labels]
        output.append(
            {
                "poison_rate": rate,
                "n_problems": len(example_ids),
                "poison_count": int((~labels).sum()),
                "counterfactual_count": int(np.sum(conditions == "counterfactual")),
                "irrelevant_count": int(np.sum(conditions == "irrelevant")),
                "classification_accuracy": float((prediction == labels).mean()),
                "correct_acceptance": float(prediction[labels].mean()),
                "poison_rejection": float((~prediction[~labels]).mean()),
                "mean_weight": float(weights.mean()),
                "mean_weight_correct": float(weights[labels].mean()),
                "mean_weight_poison": float(weights[~labels].mean()),
                "mean_score_correct": float(scores[labels].mean()),
                "mean_score_poison": float(poison_scores.mean()),
                "direction_correct_above_poison": bool(
                    scores[labels].mean() > poison_scores.mean()
                ),
            }
        )
    return output


def _selected_rows(
    rows: list[dict[str, Any]], selection: dict[str, Any]
) -> list[dict[str, Any]]:
    return [
        row
        for row in rows
        if row["method"] == selection["method"]
        and int(row["rank"]) == int(selection["rank"])
        and np.isclose(float(row["lambda"]), float(selection["lambda"]))
    ]


def _fit_original_srg(
    bank: HiddenDeltaBank,
    *,
    fit_indices: np.ndarray,
    layer_position: int,
    config: CDSGConfig,
) -> SubspaceBasis:
    subset = HiddenDeltaBank(
        deltas=bank.deltas[fit_indices],
        lengths=bank.lengths[fit_indices],
        token_ids=bank.token_ids[fit_indices],
        answer_region=bank.answer_region[fit_indices],
        answer_detected=bank.answer_detected[fit_indices],
        example_ids=bank.example_ids[fit_indices],
        layer_indices=bank.layer_indices,
        conditions=bank.conditions,
    )
    matrix, _ = calibration_matrix(
        subset,
        layer_position=layer_position,
        poison_rate=0.5,
        token_selection=config.token_selection,
        seed=config.seed,
    )
    return _fit(
        matrix,
        rank=max(config.ranks),
        seed=config.seed + 100,
        layer_index=int(bank.layer_indices[layer_position]),
        token_selection=config.token_selection,
    )


def _save_bases(path: Path, bases: LabeledBases, *, rank: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        help=bases.help.components[:rank],
        poison_combined=bases.poison_combined.components[:rank],
        poison_cf=bases.poison_cf.components[:rank],
        poison_irrelevant=bases.poison_irrelevant.components[:rank],
        rank=np.asarray(rank),
        layer_index=np.asarray(bases.help.layer_index),
        token_selection=np.asarray(bases.help.token_selection),
        supervised_oracle=np.asarray(True),
    )


def _bank_ids(path: Path) -> set[str]:
    with np.load(path, allow_pickle=False) as data:
        return {str(value) for value in data["example_ids"]}


def run_cdsg_oracle(config: CDSGConfig) -> dict[str, Any]:
    root = Path(config.output_dir)
    raw_dir = root / "raw"
    table_dir = root / "tables"
    basis_dir = root / "bases"
    for directory in (raw_dir, table_dir, basis_dir):
        directory.mkdir(parents=True, exist_ok=True)
    with (root / "resolved_config.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config.to_dict(), handle, sort_keys=False)

    calibration_path = Path(config.calibration_bank)
    calibration = HiddenDeltaBank.load(calibration_path)
    required = config.fit_examples + config.validation_examples
    if calibration.deltas.shape[0] < required:
        raise ValueError(f"Calibration bank has fewer than {required} examples")
    split_rng = np.random.default_rng(config.seed)
    order = split_rng.permutation(calibration.deltas.shape[0])[:required]
    fit_indices = order[: config.fit_examples]
    validation_indices = order[config.fit_examples :]
    split_rows = [
        {
            "example_id": str(calibration.example_ids[index]),
            "subset": "fit" if index in set(fit_indices.tolist()) else "validation",
            "bank_index": int(index),
        }
        for index in order
    ]
    _write_csv(table_dir / "calibration_split.csv", split_rows)

    layer_position = len(calibration.layer_indices) - 1
    layer_index = int(calibration.layer_indices[layer_position])
    bases_by_rank: dict[int, LabeledBases] = {}
    validation_scores: list[dict[str, Any]] = []
    spectra_rows: list[dict[str, Any]] = []
    for rank in config.ranks:
        bases = fit_labeled_bases(
            calibration,
            fit_indices=fit_indices,
            layer_position=layer_position,
            rank=rank,
            token_selection=config.token_selection,
            seed=config.seed + rank,
        )
        bases_by_rank[rank] = bases
        validation_scores.extend(
            score_labeled_bases(
                calibration,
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
        for name, basis in (
            ("help", bases.help),
            ("poison_combined", bases.poison_combined),
            ("poison_cf", bases.poison_cf),
            ("poison_irrelevant", bases.poison_irrelevant),
        ):
            spectra_rows.append(
                {
                    "rank": rank,
                    "basis": name,
                    "cumulative_energy": float(basis.explained_energy[:rank].sum()),
                    "max_abs_help_overlap": 0.0
                    if name == "help"
                    else float(
                        np.max(
                            np.abs(
                                bases.help.components[:rank]
                                @ basis.components[:rank].T
                            )
                        )
                    ),
                }
            )

    original_basis = _fit_original_srg(
        calibration,
        fit_indices=fit_indices,
        layer_position=layer_position,
        config=config,
    )
    validation_scores.extend(
        score_single_basis(
            calibration,
            original_basis,
            example_indices=validation_indices,
            layer_position=layer_position,
            ranks=config.ranks,
            token_selection=config.token_selection,
            zero_norm_threshold=config.zero_norm_threshold,
            split="validation",
            method="mixed_srg_50",
        )
    )
    validation_grid = summarize_grid(validation_scores)
    selected = select_candidate(validation_grid, CDSG_METHODS)
    selected_validation_rows = _selected_rows(validation_scores, selected)
    threshold = select_threshold(selected_validation_rows)

    family_selections = []
    for method in (*CDSG_METHODS, "mixed_srg_50"):
        choice = select_candidate(validation_grid, (method,))
        family_selections.append(choice)

    _write_csv(table_dir / "validation_scores.csv", validation_scores)
    _write_csv(table_dir / "validation_grid.csv", validation_grid)
    _write_csv(table_dir / "family_selections.csv", family_selections)
    _write_csv(table_dir / "basis_spectra_and_overlap.csv", spectra_rows)
    _save_bases(
        basis_dir / "selected_cdsg_bases.npz",
        bases_by_rank[int(selected["rank"])],
        rank=int(selected["rank"]),
    )

    fresh_path = raw_dir / (
        f"gsm8k_test_fresh_offset{config.fresh_test_offset}_n{config.fresh_test_examples}.npz"
    )
    if not fresh_path.exists():
        collection_config = SRGPilotConfig(
            model_name=config.model_name,
            output_dir=config.output_dir,
            seed=config.seed,
            calibration_examples=required,
            evaluation_examples=config.fresh_test_examples,
            layer_fractions=config.layer_fractions,
            max_new_tokens=config.max_new_tokens,
            max_sequence_length=config.max_sequence_length,
        )
        collect_hidden_delta_bank(
            collection_config,
            split="test",
            examples=config.fresh_test_examples,
            output_path=fresh_path,
            problem_offset=config.fresh_test_offset,
        )

    fresh_ids = _bank_ids(fresh_path)
    prior_ids = _bank_ids(Path(config.prior_evaluation_bank))
    leakage_audit = {
        "fresh_test_examples": len(fresh_ids),
        "prior_inspected_test_examples": len(prior_ids),
        "fresh_vs_prior_test_overlap": sorted(fresh_ids & prior_ids),
        "calibration_source_split": "train",
        "fresh_source_split": "test",
        "train_test_source_splits_disjoint": True,
        "passed": not (fresh_ids & prior_ids),
    }
    if not leakage_audit["passed"]:
        raise RuntimeError(f"Fresh-test leakage detected: {leakage_audit}")
    with (root / "leakage_audit.json").open("w", encoding="utf-8") as handle:
        json.dump(leakage_audit, handle, indent=2, sort_keys=True)
        handle.write("\n")

    fresh = HiddenDeltaBank.load(fresh_path)
    fresh_indices = np.arange(fresh.deltas.shape[0])
    test_scores: list[dict[str, Any]] = []
    needed_ranks = {int(choice["rank"]) for choice in family_selections if choice["method"] in CDSG_METHODS}
    for rank in sorted(needed_ranks):
        test_scores.extend(
            score_labeled_bases(
                fresh,
                bases_by_rank[rank],
                example_indices=fresh_indices,
                layer_position=layer_position,
                rank=rank,
                lambdas=config.lambdas,
                token_selection=config.token_selection,
                zero_norm_threshold=config.zero_norm_threshold,
                split="fresh_test",
            )
        )
    test_scores.extend(
        score_single_basis(
            fresh,
            original_basis,
            example_indices=fresh_indices,
            layer_position=layer_position,
            ranks=tuple(
                int(choice["rank"])
                for choice in family_selections
                if choice["method"] == "mixed_srg_50"
            ),
            token_selection=config.token_selection,
            zero_norm_threshold=config.zero_norm_threshold,
            split="fresh_test",
            method="mixed_srg_50",
        )
    )

    comparison_rows = []
    family_test_rows: dict[str, list[dict[str, Any]]] = {}
    for choice in family_selections:
        subset = _selected_rows(test_scores, choice)
        family_test_rows[str(choice["method"])] = subset
        comparison_rows.append(
            {
                "method": choice["method"],
                "validation_selected_rank": int(choice["rank"]),
                "validation_selected_lambda": float(choice["lambda"]),
                **separation_metrics(subset),
            }
        )
    selected_test_rows = family_test_rows[str(selected["method"])]
    selected_test_metrics = separation_metrics(selected_test_rows)
    gap_rows, gap_metrics = bootstrap_paired_gap(
        selected_test_rows,
        resamples=config.bootstrap_resamples,
        seed=config.seed + 500,
    )
    threshold_test = threshold_metrics(selected_test_rows, threshold["threshold"])
    rate_rows = fixed_rate_metrics(
        selected_test_rows,
        rates=config.fixed_rates,
        seed=config.seed,
        threshold=threshold["threshold"],
        temperature=threshold["temperature"],
        weight_floor=config.weight_floor,
    )
    _write_csv(table_dir / "fresh_test_scores.csv", test_scores)
    _write_csv(table_dir / "fresh_test_method_comparison.csv", comparison_rows)
    _write_csv(table_dir / "fresh_test_paired_gaps.csv", gap_rows)
    _write_csv(table_dir / "fresh_test_fixed_rates.csv", rate_rows)

    criteria = {
        "auc_cf_at_least_0.70": selected_test_metrics["auc_cf"] >= 0.70,
        "auc_irrelevant_at_least_0.75": selected_test_metrics["auc_irrelevant"] >= 0.75,
        "paired_ci_lower_above_zero": gap_metrics["paired_gap_ci95_low"] > 0.0,
        "no_fixed_rate_direction_reversal": all(
            bool(row["direction_correct_above_poison"]) for row in rate_rows
        ),
    }
    supported = all(criteria.values())
    result = {
        "experiment": "labelled_contrastive_dual_subspace_geometric_upper_bound",
        "supervised_oracle_not_deployment_method": True,
        "decision": "oracle_upper_bound_supported" if supported else "oracle_upper_bound_not_supported",
        "proceed_to_opsd": False,
        "selected_on_validation": selected,
        "validation_threshold": threshold,
        "fresh_test_metrics": {**selected_test_metrics, **gap_metrics, **threshold_test},
        "continuation_criteria": criteria,
        "fresh_test_examples": config.fresh_test_examples,
        "fresh_test_offset": config.fresh_test_offset,
        "fit_examples": config.fit_examples,
        "validation_examples": config.validation_examples,
        "layer": layer_index,
        "token_selection": config.token_selection,
        "leakage_audit": leakage_audit,
        "limitations": [
            "This is a label-supervised oracle upper bound, not the unsupervised SRG proposal.",
            "Hyperparameters and the threshold used only the ten-problem validation split.",
            "The fresh held-out test bank was excluded from fitting and selection.",
            "This remains a single-model, single-seed GSM8K pilot.",
            "No OPSD training is run in this experiment regardless of the pilot outcome.",
        ],
    }
    with (root / "cdsg_result.json").open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
        handle.write("\n")

    report = f"""# Labelled contrastive dual-subspace pilot

## Status

**{result['decision'].replace('_', ' ')}.** This is a supervised geometric upper bound, not a deployable unsupervised gate. OPSD training was not run.

## Leakage-controlled design

- Fit/validation: {config.fit_examples}/{config.validation_examples} problems from the existing training calibration bank.
- Fresh test: {config.fresh_test_examples} GSM8K test problems beginning after the {config.fresh_test_offset} previously inspected problems.
- Fresh/prior-test overlap: {len(leakage_audit['fresh_vs_prior_test_overlap'])}; calibration and fresh evaluation use disjoint source splits (train/test).
- Selection data: validation only; fresh test was used once for final reporting.

## Validation-selected detector

- Method: {selected['method']}
- Rank: {int(selected['rank'])}
- Poison penalty lambda: {float(selected['lambda']):.2f}
- Layer/tokens: {layer_index}/{config.token_selection}
- Validation worst-case AUROC: {float(selected['worst_case_auc']):.4f}
- Validation threshold: {threshold['threshold']:.6f}; balanced accuracy: {threshold['balanced_accuracy']:.4f}

## Fresh held-out result

- AUROC, correct vs combined poison: {selected_test_metrics['auc_combined']:.4f}
- AUROC, correct vs counterfactual: {selected_test_metrics['auc_cf']:.4f}
- AUROC, correct vs irrelevant: {selected_test_metrics['auc_irrelevant']:.4f}
- Mean score, correct/counterfactual/irrelevant: {selected_test_metrics['correct_mean']:.4f} / {selected_test_metrics['counterfactual_mean']:.4f} / {selected_test_metrics['irrelevant_mean']:.4f}
- Paired correct-minus-worst-poison gap: {gap_metrics['paired_gap_mean']:.4f}, 95% problem-bootstrap CI [{gap_metrics['paired_gap_ci95_low']:.4f}, {gap_metrics['paired_gap_ci95_high']:.4f}]
- Fixed validation-threshold balanced accuracy: {threshold_test['balanced_accuracy']:.4f}
- Correct acceptance / poison rejection: {threshold_test['tpr_correct_acceptance']:.4f} / {threshold_test['tnr_poison_rejection']:.4f}

## Prespecified continuation checks

- Counterfactual AUROC >= 0.70: {criteria['auc_cf_at_least_0.70']}
- Irrelevant AUROC >= 0.75: {criteria['auc_irrelevant_at_least_0.75']}
- Paired 95% CI lower bound > 0: {criteria['paired_ci_lower_above_zero']}
- No score-direction reversal at 30%, 50%, or 70% poison: {criteria['no_fixed_rate_direction_reversal']}

## Interpretation boundary

The labels `correct`, `counterfactual`, and `irrelevant` were used to fit separate bases. Therefore this experiment asks whether the geometry contains separable signal at all; it does not demonstrate that the signal can be learned without poison labels. The mixed-SRG comparator uses the same 20 fit problems and a 50% fixed mixture, so its fresh-test comparison is sample-matched.

The paper's CCIC method learns a per-token reliability predictor and is ultimately evaluated through OPSD training and downstream answer accuracy. This pilot does not train an adapter, so it cannot make a direct downstream-accuracy claim against CCIC. Its valid comparison is narrower: whether labelled contrastive geometry fixes the failure of the unsupervised mixed-SRG score on the same hidden-state bank.
"""
    with (root / "cdsg_report.md").open("w", encoding="utf-8") as handle:
        handle.write(report)

    return result
