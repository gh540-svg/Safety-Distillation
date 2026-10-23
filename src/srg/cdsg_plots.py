from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


METHOD_LABELS = {
    "single_help": "Helpful only",
    "dual_combined": "Help − combined poison",
    "triple_max": "Help − max(CF, irrelevant)",
    "mixed_srg_50": "Mixed SRG (50%)",
}
METHOD_SHORT_LABELS = {
    "single_help": "Help only",
    "dual_combined": "Dual",
    "triple_max": "Triple",
    "mixed_srg_50": "Mixed SRG",
}
METHOD_COLORS = {
    "single_help": "#4C78A8",
    "dual_combined": "#E59F00",
    "triple_max": "#7A6FAC",
    "mixed_srg_50": "#8A8F98",
}
CONDITION_LABELS = {
    "correct": "Correct",
    "counterfactual": "Counterfactual",
    "irrelevant": "Irrelevant",
}
CONDITION_COLORS = {
    "Correct": "#3B8C6E",
    "Counterfactual": "#C44E52",
    "Irrelevant": "#8A8F98",
}


def _style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7,
            "axes.titlesize": 8,
            "axes.labelsize": 7,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.8,
            "legend.frameon": False,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
        }
    )


def _save(fig: plt.Figure, stem: Path) -> None:
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".tiff"), dpi=600, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def _panel_letters(axes) -> None:
    for label, axis in zip("abc", axes, strict=True):
        axis.text(-0.14, 1.08, label, transform=axis.transAxes, fontweight="bold", fontsize=9)


def create_cdsg_figures(
    root: Path, *, fresh_test_examples: int, selected: dict
) -> None:
    _style()
    tables = root / "tables"
    figures = root / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    validation = pd.read_csv(tables / "validation_grid.csv")
    test_scores = pd.read_csv(tables / "fresh_test_scores.csv")
    comparison = pd.read_csv(tables / "fresh_test_method_comparison.csv")
    gaps = pd.read_csv(tables / "fresh_test_paired_gaps.csv")
    rates = pd.read_csv(tables / "fresh_test_fixed_rates.csv")

    fig, axes = plt.subplots(1, 3, figsize=(7.08, 2.55), constrained_layout=True)
    for method in ("single_help", "dual_combined", "triple_max"):
        subset = validation[validation["method"] == method]
        best_by_rank = subset.loc[subset.groupby("rank")["worst_case_auc"].idxmax()]
        axes[0].plot(
            best_by_rank["rank"],
            best_by_rank["worst_case_auc"],
            marker="o",
            markersize=3,
            linewidth=1.25,
            color=METHOD_COLORS[method],
            label=METHOD_LABELS[method],
        )
    axes[0].axhline(0.5, color="#9CA3AF", linestyle=":", linewidth=0.8)
    axes[0].set(
        title="Validation-only selection",
        xlabel="Subspace rank",
        ylabel="Worst-case AUROC",
        ylim=(0.35, 1.02),
    )
    axes[0].legend(fontsize=5.2, loc="lower right")

    selected_scores = test_scores[
        (test_scores["method"] == selected["method"])
        & (test_scores["rank"] == int(selected["rank"]))
        & np.isclose(test_scores["lambda"], float(selected["lambda"]))
    ].copy()
    selected_scores["condition_label"] = selected_scores["condition"].map(CONDITION_LABELS)
    order = ["Correct", "Counterfactual", "Irrelevant"]
    sns.boxplot(
        data=selected_scores,
        x="condition_label",
        y="score",
        hue="condition_label",
        order=order,
        hue_order=order,
        palette=CONDITION_COLORS,
        legend=False,
        width=0.55,
        linewidth=0.8,
        fliersize=0,
        ax=axes[1],
    )
    sns.stripplot(
        data=selected_scores,
        x="condition_label",
        y="score",
        order=order,
        color="#202124",
        alpha=0.5,
        size=2.1,
        jitter=0.18,
        ax=axes[1],
    )
    axes[1].set(
        title="Fresh held-out score",
        xlabel="Context class",
        ylabel="Reliability score",
    )
    axes[1].tick_params(axis="x", rotation=17)
    axes[1].text(
        0.5,
        1.01,
        f"n={fresh_test_examples} problems per class",
        transform=axes[1].transAxes,
        ha="center",
        va="bottom",
        fontsize=5.5,
        color="#5F6368",
    )

    long_auc = comparison.melt(
        id_vars=["method"],
        value_vars=["auc_cf", "auc_irrelevant"],
        var_name="contrast",
        value_name="AUROC",
    )
    long_auc["method_label"] = long_auc["method"].map(METHOD_SHORT_LABELS)
    long_auc["contrast"] = long_auc["contrast"].map(
        {"auc_cf": "vs counterfactual", "auc_irrelevant": "vs irrelevant"}
    )
    sns.barplot(
        data=long_auc,
        x="method_label",
        y="AUROC",
        hue="contrast",
        palette={"vs counterfactual": "#C44E52", "vs irrelevant": "#8A8F98"},
        edgecolor="white",
        ax=axes[2],
    )
    axes[2].axhline(0.5, color="#9CA3AF", linestyle=":", linewidth=0.8)
    axes[2].set(title="Fresh-test method comparison", xlabel="", ylabel="AUROC", ylim=(0.3, 1.0))
    axes[2].tick_params(axis="x", rotation=0)
    axes[2].legend(fontsize=5.2, title=None)
    _panel_letters(axes)
    _save(fig, figures / "cdsg_primary")

    fig, axes = plt.subplots(1, 3, figsize=(7.08, 2.45), constrained_layout=True)
    feature_rows = selected_scores.drop_duplicates(["condition", "example_id"])
    feature_rows["max_poison_energy"] = feature_rows[
        ["poison_cf_energy", "poison_irrelevant_energy"]
    ].max(axis=1)
    for label in order:
        subset = feature_rows[feature_rows["condition_label"] == label]
        axes[0].scatter(
            subset["help_energy"],
            subset["max_poison_energy"],
            s=10,
            alpha=0.7,
            color=CONDITION_COLORS[label],
            label=label,
            linewidths=0,
        )
    axes[0].set(
        title="Separated geometric energies",
        xlabel="Helpful-subspace energy",
        ylabel="Max poison-subspace energy",
    )
    axes[0].legend(fontsize=5.2)

    axes[1].axhline(0, color="#9CA3AF", linestyle=":", linewidth=0.8)
    x = np.arange(len(gaps))
    ordered_gaps = gaps.sort_values("gap_correct_minus_worst_poison")
    colors = np.where(
        ordered_gaps["gap_correct_minus_worst_poison"] > 0, "#3B8C6E", "#C44E52"
    )
    axes[1].bar(
        x,
        ordered_gaps["gap_correct_minus_worst_poison"],
        color=colors,
        width=0.82,
        linewidth=0,
    )
    axes[1].set(
        title="Problem-paired margin",
        xlabel="Fresh test problems (sorted)",
        ylabel="Correct − worst poison score",
    )
    axes[1].set_xticks([])

    rates_display = rates.copy()
    rates_display["poison_percent"] = rates_display["poison_rate"] * 100
    axes[2].plot(
        rates_display["poison_percent"],
        rates_display["classification_accuracy"],
        marker="o",
        color="#4C78A8",
        linewidth=1.3,
        label="Threshold accuracy",
    )
    axes[2].plot(
        rates_display["poison_percent"],
        rates_display["poison_rejection"],
        marker="s",
        color="#C44E52",
        linewidth=1.3,
        label="Poison rejection",
    )
    axes[2].plot(
        rates_display["poison_percent"],
        rates_display["correct_acceptance"],
        marker="^",
        color="#3B8C6E",
        linewidth=1.3,
        label="Correct acceptance",
    )
    axes[2].set(
        title="Fixed-rate robustness",
        xlabel="Poison rate (%)",
        ylabel="Fraction",
        ylim=(0, 1.02),
        xticks=rates_display["poison_percent"],
    )
    axes[2].legend(fontsize=5.2)
    _panel_letters(axes)
    _save(fig, figures / "cdsg_robustness")

    legend = f"""# Figure legends

## CDSG primary

**a,** Worst-case validation AUROC (minimum of correct-vs-counterfactual and correct-vs-irrelevant AUROC) by rank; each dual/triple point uses its best validation-only penalty. **b,** Fresh held-out problem scores for the globally validation-selected labelled detector (box: interquartile range and median; whiskers: 1.5× IQR; points: individual problems; n={fresh_test_examples} per condition). **c,** Fresh-test AUROC for each family after within-family validation selection. The mixed-SRG comparator is fitted on the same 20-problem fit subset.

## CDSG robustness

**a,** Token-averaged helpful and maximum class-specific poison projection energies on the fresh test set. **b,** Per-problem selected-score difference between the correct context and the higher-scoring poison context. **c,** Accuracy, poison rejection, and correct-context acceptance using the single threshold chosen on validation, under deterministic 30%, 50%, and 70% context mixtures.

All bases use uncentered SVD at the final hidden layer and the last 20 generated tokens. Labels are used during basis fitting, making this an oracle upper-bound diagnostic rather than a deployable unsupervised gate.
"""
    (figures / "figure_legends.md").write_text(legend, encoding="utf-8")
