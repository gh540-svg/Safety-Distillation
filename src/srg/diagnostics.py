from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from scipy.linalg import subspace_angles
from sklearn.metrics import roc_auc_score

from .collection import HiddenDeltaBank, collect_hidden_delta_bank
from .config import SRGPilotConfig
from .subspace import (
    SubspaceBasis,
    calibration_matrix,
    fit_subspace,
    projection_energy_ratio,
    save_basis,
    token_indices,
)


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"Refusing to write an empty table: {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _bootstrap_interval(
    values: np.ndarray,
    *,
    resamples: int,
    seed: int,
) -> tuple[float, float, float]:
    array = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.choice(array, size=(resamples, len(array)), replace=True).mean(axis=1)
    low, high = np.percentile(draws, [2.5, 97.5])
    return float(array.mean()), float(low), float(high)


def _score_basis(
    bank: HiddenDeltaBank,
    basis: SubspaceBasis,
    *,
    layer_position: int,
    ranks: tuple[int, ...],
    token_selection: str,
    config: SRGPilotConfig,
    fit_label: str,
) -> list[dict]:
    rows: list[dict] = []
    valid_ranks = [rank for rank in ranks if rank <= basis.max_rank]
    for condition_index, condition in enumerate(bank.conditions):
        for example_index, example_id in enumerate(bank.example_ids):
            valid_length = int(bank.lengths[example_index, condition_index])
            indices = token_indices(bank, example_index, valid_length, token_selection)
            if not len(indices):
                continue
            block = bank.deltas[
                example_index, condition_index, indices, layer_position, :
            ].astype(np.float32)
            centered = block - basis.mean if basis.method == "centered" else block
            coordinates = centered @ basis.components.T
            cumulative_parallel = np.cumsum(
                np.square(coordinates, dtype=np.float64), axis=1
            )
            total_energy = np.square(centered, dtype=np.float64).sum(axis=1)
            for rank in valid_ranks:
                scores = cumulative_parallel[:, rank - 1] / np.maximum(total_energy, 1e-30)
                scores[total_energy <= config.zero_norm_threshold] = config.neutral_weight
                scores = np.clip(scores, 0.0, 1.0)
                rows.append(
                    {
                        "fit_label": fit_label,
                        "poison_rate": basis.poison_rate,
                        "method": basis.method,
                        "layer": basis.layer_index,
                        "token_selection": token_selection,
                        "rank": rank,
                        "condition": condition,
                        "example_id": str(example_id),
                        "score": float(scores.mean()),
                        "token_count": int(len(scores)),
                    }
                )
    return rows


def _separation_rows(
    score_rows: list[dict],
    *,
    bootstrap_resamples: int,
    seed: int,
) -> list[dict]:
    keys = sorted(
        {
            (
                row["fit_label"],
                row["poison_rate"],
                row["method"],
                row["layer"],
                row["token_selection"],
                row["rank"],
            )
            for row in score_rows
        }
    )
    output: list[dict] = []
    for key_index, key in enumerate(keys):
        subset = [
            row
            for row in score_rows
            if (
                row["fit_label"],
                row["poison_rate"],
                row["method"],
                row["layer"],
                row["token_selection"],
                row["rank"],
            )
            == key
        ]
        condition_values = {
            condition: np.asarray(
                [row["score"] for row in subset if row["condition"] == condition],
                dtype=np.float64,
            )
            for condition in ("correct", "counterfactual", "irrelevant")
        }
        correct = condition_values["correct"]
        harmful = np.concatenate(
            (condition_values["counterfactual"], condition_values["irrelevant"])
        )
        labels = np.concatenate((np.ones(len(correct)), np.zeros(len(harmful))))
        scores = np.concatenate((correct, harmful))
        auc_combined = float(roc_auc_score(labels, scores))
        auc_cf = float(
            roc_auc_score(
                np.concatenate((np.ones(len(correct)), np.zeros(len(condition_values["counterfactual"])))),
                np.concatenate((correct, condition_values["counterfactual"])),
            )
        )
        auc_irr = float(
            roc_auc_score(
                np.concatenate((np.ones(len(correct)), np.zeros(len(condition_values["irrelevant"])))),
                np.concatenate((correct, condition_values["irrelevant"])),
            )
        )
        # All three conditions share the same held-out problems, so use a paired contrast.
        paired = correct - 0.5 * (
            condition_values["counterfactual"] + condition_values["irrelevant"]
        )
        paired_mean, paired_low, paired_high = _bootstrap_interval(
            paired,
            resamples=bootstrap_resamples,
            seed=seed + key_index,
        )
        output.append(
            {
                "fit_label": key[0],
                "poison_rate": key[1],
                "method": key[2],
                "layer": key[3],
                "token_selection": key[4],
                "rank": key[5],
                "n_problems": len(correct),
                "correct_mean": float(correct.mean()),
                "counterfactual_mean": float(condition_values["counterfactual"].mean()),
                "irrelevant_mean": float(condition_values["irrelevant"].mean()),
                "auc_correct_vs_harmful": auc_combined,
                "auc_correct_vs_counterfactual": auc_cf,
                "auc_correct_vs_irrelevant": auc_irr,
                "paired_difference": paired_mean,
                "paired_ci95_low": paired_low,
                "paired_ci95_high": paired_high,
            }
        )
    return output


def _random_basis(reference: SubspaceBasis, *, seed: int) -> SubspaceBasis:
    rng = np.random.default_rng(seed)
    raw = rng.standard_normal((reference.components.shape[1], reference.max_rank))
    q, _ = np.linalg.qr(raw)
    return SubspaceBasis(
        components=q.T.astype(np.float32),
        mean=np.zeros_like(reference.mean),
        singular_values=np.zeros(reference.max_rank, dtype=np.float32),
        explained_energy=np.zeros(reference.max_rank, dtype=np.float64),
        method="uncentered",
        layer_index=reference.layer_index,
        token_selection=reference.token_selection,
        poison_rate=reference.poison_rate,
    )


def run_stage3_diagnostics(config: SRGPilotConfig) -> dict:
    config.validate()
    root = Path(config.output_dir)
    raw_dir = root / "raw"
    basis_dir = root / "subspaces"
    table_dir = root / "tables"
    figure_dir = root / "figures"
    for directory in (raw_dir, basis_dir, table_dir, figure_dir):
        directory.mkdir(parents=True, exist_ok=True)
    with (root / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(config.to_dict(), handle, indent=2, sort_keys=True)
        handle.write("\n")

    calibration_path = raw_dir / "gsm8k_train_calibration.npz"
    evaluation_path = raw_dir / "gsm8k_test_evaluation.npz"
    if not calibration_path.exists():
        collect_hidden_delta_bank(
            config,
            split="train",
            examples=config.calibration_examples,
            output_path=calibration_path,
        )
    if not evaluation_path.exists():
        collect_hidden_delta_bank(
            config,
            split="test",
            examples=config.evaluation_examples,
            output_path=evaluation_path,
        )
    calibration = HiddenDeltaBank.load(calibration_path)
    evaluation = HiddenDeltaBank.load(evaluation_path)

    max_rank = max(config.ranks)
    spectrum_rows: list[dict] = []
    score_rows: list[dict] = []
    basis_cache: dict[tuple, SubspaceBasis] = {}
    mixture_rows: list[dict] = []

    # Main grid: fixed rates x centered/uncentered x middle/late/final layers.
    for layer_position, layer_index in enumerate(calibration.layer_indices):
        for poison_rate in config.calibration_rates:
            matrix, counts = calibration_matrix(
                calibration,
                layer_position=layer_position,
                poison_rate=poison_rate,
                token_selection=config.primary_token_selection,
                seed=config.seed,
            )
            mixture_rows.append(
                {
                    "fit_label": "standard",
                    "poison_rate": poison_rate,
                    "layer": int(layer_index),
                    "token_selection": config.primary_token_selection,
                    **counts,
                    "matrix_rows": int(matrix.shape[0]),
                }
            )
            for method in ("uncentered", "centered"):
                basis = fit_subspace(
                    matrix,
                    max_rank=max_rank,
                    method=method,
                    random_state=config.seed,
                    layer_index=int(layer_index),
                    token_selection=config.primary_token_selection,
                    poison_rate=poison_rate,
                )
                key = ("standard", poison_rate, method, int(layer_index), config.primary_token_selection)
                basis_cache[key] = basis
                basis_path = basis_dir / (
                    f"standard_rate{int(poison_rate*100):02d}_{method}_"
                    f"layer{int(layer_index)}_{config.primary_token_selection}.npz"
                )
                save_basis(basis_path, basis, mixture_counts=counts)
                cumulative = np.cumsum(basis.explained_energy)
                for component_index, (singular, explained, cumulative_value) in enumerate(
                    zip(
                        basis.singular_values,
                        basis.explained_energy,
                        cumulative,
                        strict=True,
                    ),
                    start=1,
                ):
                    spectrum_rows.append(
                        {
                            "fit_label": "standard",
                            "poison_rate": poison_rate,
                            "method": method,
                            "layer": int(layer_index),
                            "token_selection": config.primary_token_selection,
                            "component": component_index,
                            "singular_value": float(singular),
                            "explained_energy": float(explained),
                            "cumulative_energy": float(cumulative_value),
                        }
                    )
                score_rows.extend(
                    _score_basis(
                        evaluation,
                        basis,
                        layer_position=layer_position,
                        ranks=config.ranks,
                        token_selection=config.primary_token_selection,
                        config=config,
                        fit_label="standard",
                    )
                )

    final_layer_position = len(calibration.layer_indices) - 1
    final_layer = int(calibration.layer_indices[final_layer_position])

    # Token-position ablation at the preregistered primary rate/method/final layer.
    for selection in config.token_selections:
        if selection == config.primary_token_selection:
            continue
        matrix, counts = calibration_matrix(
            calibration,
            layer_position=final_layer_position,
            poison_rate=config.primary_rate,
            token_selection=selection,
            seed=config.seed,
        )
        basis = fit_subspace(
            matrix,
            max_rank=max_rank,
            method=config.primary_method,
            random_state=config.seed,
            layer_index=final_layer,
            token_selection=selection,
            poison_rate=config.primary_rate,
        )
        save_basis(
            basis_dir / f"token_ablation_{selection}.npz",
            basis,
            mixture_counts=counts,
        )
        score_rows.extend(
            _score_basis(
                evaluation,
                basis,
                layer_position=final_layer_position,
                ranks=config.ranks,
                token_selection=selection,
                config=config,
                fit_label="token_ablation",
            )
        )

    # Poison-only PCA/SVD control.
    poison_matrix, poison_counts = calibration_matrix(
        calibration,
        layer_position=final_layer_position,
        poison_rate=1.0,
        token_selection=config.primary_token_selection,
        seed=config.seed,
        poison_only=True,
    )
    poison_basis = fit_subspace(
        poison_matrix,
        max_rank=max_rank,
        method=config.primary_method,
        random_state=config.seed,
        layer_index=final_layer,
        token_selection=config.primary_token_selection,
        poison_rate=1.0,
    )
    save_basis(
        basis_dir / "control_poison_only.npz",
        poison_basis,
        mixture_counts=poison_counts,
    )
    score_rows.extend(
        _score_basis(
            evaluation,
            poison_basis,
            layer_position=final_layer_position,
            ranks=config.ranks,
            token_selection=config.primary_token_selection,
            config=config,
            fit_label="poison_only",
        )
    )

    # Matched-rank random-direction negative control.
    primary_key = (
        "standard",
        config.primary_rate,
        config.primary_method,
        final_layer,
        config.primary_token_selection,
    )
    random_basis = _random_basis(basis_cache[primary_key], seed=config.seed)
    score_rows.extend(
        _score_basis(
            evaluation,
            random_basis,
            layer_position=final_layer_position,
            ranks=config.ranks,
            token_selection=config.primary_token_selection,
            config=config,
            fit_label="random_subspace",
        )
    )

    separation = _separation_rows(
        score_rows,
        bootstrap_resamples=config.bootstrap_resamples,
        seed=config.seed,
    )

    # Principal-angle stability across rates for the primary final-layer basis.
    angle_rows: list[dict] = []
    rates = list(config.calibration_rates)
    for left_index, left_rate in enumerate(rates):
        for right_rate in rates[left_index + 1 :]:
            left = basis_cache[
                ("standard", left_rate, config.primary_method, final_layer, config.primary_token_selection)
            ].components[: config.primary_rank].T
            right = basis_cache[
                ("standard", right_rate, config.primary_method, final_layer, config.primary_token_selection)
            ].components[: config.primary_rank].T
            angles = np.degrees(subspace_angles(left, right))
            angle_rows.append(
                {
                    "left_rate": left_rate,
                    "right_rate": right_rate,
                    "layer": final_layer,
                    "rank": config.primary_rank,
                    "mean_angle_degrees": float(angles.mean()),
                    "max_angle_degrees": float(angles.max()),
                }
            )

    _write_csv(table_dir / "mixture_manifest.csv", mixture_rows)
    _write_csv(table_dir / "spectra.csv", spectrum_rows)
    _write_csv(table_dir / "projection_scores.csv", score_rows)
    _write_csv(table_dir / "separation_metrics.csv", separation)
    _write_csv(table_dir / "principal_angles.csv", angle_rows)

    primary = next(
        row
        for row in separation
        if row["fit_label"] == "standard"
        and float(row["poison_rate"]) == config.primary_rate
        and row["method"] == config.primary_method
        and int(row["layer"]) == final_layer
        and row["token_selection"] == config.primary_token_selection
        and int(row["rank"]) == config.primary_rank
    )
    primary_basis = basis_cache[primary_key]
    cumulative_at_rank = float(
        np.cumsum(primary_basis.explained_energy)[config.primary_rank - 1]
    )
    criteria = {
        "cumulative_energy_at_rank_at_least_0.25": cumulative_at_rank >= 0.25,
        "directional_auroc_at_least_0.65": primary["auc_correct_vs_harmful"] >= 0.65,
        "paired_ci_lower_above_zero": primary["paired_ci95_low"] > 0.0,
    }
    supported = all(criteria.values())
    if supported:
        decision = "supported_for_stage4"
    elif primary["auc_correct_vs_harmful"] <= 0.55 or primary["paired_ci95_high"] <= 0.0:
        decision = "not_supported_in_pilot"
    else:
        decision = "mixed_or_inconclusive"

    limitations = [
        "Single-model, single-seed pilot.",
        "Cross-dataset generalization and multi-view SVD are not part of this smallest Stage 1-3 run.",
        "AUROC labels are used only after subspace fitting for held-out evaluation.",
        "No OPSD training is run unless all preregistered continuation criteria pass.",
    ]
    calibration_detection = float(calibration.answer_detected.mean())
    evaluation_detection = float(evaluation.answer_detected.mean())
    if calibration_detection < 0.8 or evaluation_detection < 0.8:
        limitations.append(
            "Answer-format detection was incomplete; the answer-region ablation used its preregistered last-eight-token fallback when no marker was found."
        )
    result = {
        "decision": decision,
        "proceed_to_stage4": supported,
        "preregistered_primary": {
            "poison_rate": config.primary_rate,
            "method": config.primary_method,
            "layer": final_layer,
            "rank": config.primary_rank,
            "token_selection": config.primary_token_selection,
        },
        "primary_results": {
            "cumulative_energy": cumulative_at_rank,
            **primary,
        },
        "decision_criteria": criteria,
        "calibration_examples": config.calibration_examples,
        "evaluation_examples": config.evaluation_examples,
        "answer_region_detection_rate_calibration": calibration_detection,
        "answer_region_detection_rate_evaluation": evaluation_detection,
        "limitations": limitations,
    }
    with (root / "stage3_result.json").open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
        handle.write("\n")

    report = f"""# SRG Stage 1-3 pilot report

## Decision

**{decision.replace('_', ' ')}**. Stage 4 OPSD training is {'authorized by the preregistered pilot criteria' if supported else 'not authorized by the preregistered pilot criteria'}.

## Preregistered primary analysis

- Calibration poison rate: {config.primary_rate:.0%}
- Decomposition: {config.primary_method}
- Layer: {final_layer}
- Rank: {config.primary_rank}
- Tokens: {config.primary_token_selection}
- Calibration/evaluation problems: {config.calibration_examples}/{config.evaluation_examples}
- Cumulative energy through rank {config.primary_rank}: {cumulative_at_rank:.4f}
- Directional AUROC, correct vs harmful: {primary['auc_correct_vs_harmful']:.4f}
- Mean projection ratio, correct/counterfactual/irrelevant: {primary['correct_mean']:.4f} / {primary['counterfactual_mean']:.4f} / {primary['irrelevant_mean']:.4f}
- Paired correct-minus-harmful difference: {primary['paired_difference']:.4f}, 95% problem-bootstrap CI [{primary['paired_ci95_low']:.4f}, {primary['paired_ci95_high']:.4f}]

## Continuation criteria

- Cumulative energy at rank {config.primary_rank} >= 0.25: {criteria['cumulative_energy_at_rank_at_least_0.25']}
- Directional AUROC >= 0.65: {criteria['directional_auroc_at_least_0.65']}
- Paired 95% CI lower bound > 0: {criteria['paired_ci_lower_above_zero']}

## Scope and safeguards

Subspaces were fitted without correctness or poison labels. Labels were used only for held-out evaluation. Both hidden-state views came from the same frozen reference model and used the same generated rollout. This is a single-model, single-seed pilot; cross-dataset and multi-view experiments remain untested. Projection energy is a geometric consistency score, not a correctness probability.

Answer-format detection succeeded for {calibration_detection:.1%} of calibration rollouts and {evaluation_detection:.1%} of evaluation rollouts. The answer-region ablation used the preregistered last-eight-token fallback when a marker was absent; the primary last-20 analysis does not depend on this fallback.
"""
    with (root / "stage3_report.md").open("w", encoding="utf-8") as handle:
        handle.write(report)

    from .plots import create_diagnostic_figures

    create_diagnostic_figures(root, config, final_layer=final_layer)
    return result
