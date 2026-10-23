from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .config import SRGPilotConfig


RATE_COLORS = {
    0.0: "#6B7280",
    0.3: "#4C78A8",
    0.5: "#E59F00",
    0.7: "#C44E52",
}
CONDITION_COLORS = {
    "correct": "#3B8C6E",
    "counterfactual": "#C44E52",
    "irrelevant": "#8A8F98",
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


def _save(fig, stem: Path) -> None:
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".tiff"), dpi=600, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def create_diagnostic_figures(root: Path, config: SRGPilotConfig, *, final_layer: int) -> None:
    _style()
    tables = root / "tables"
    figures = root / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    spectra = pd.read_csv(tables / "spectra.csv")
    scores = pd.read_csv(tables / "projection_scores.csv")
    separation = pd.read_csv(tables / "separation_metrics.csv")

    fig, axes = plt.subplots(1, 3, figsize=(7.08, 2.55), constrained_layout=True)

    panel = spectra[
        (spectra["fit_label"] == "standard")
        & (spectra["layer"] == final_layer)
        & (spectra["component"] <= max(config.ranks))
    ]
    for (rate, method), group in panel.groupby(["poison_rate", "method"]):
        axes[0].plot(
            group["component"],
            group["cumulative_energy"],
            color=RATE_COLORS.get(float(rate), "#333333"),
            linestyle="-" if method == "uncentered" else "--",
            linewidth=1.3,
            label=f"{int(rate*100)}%, {'SVD' if method == 'uncentered' else 'PCA'}",
        )
    axes[0].set(xlabel="Rank", ylabel="Cumulative energy", title="Low-rank spectrum")
    axes[0].set_ylim(0, 1.02)
    axes[0].legend(fontsize=5.2, ncol=2, loc="lower right", handlelength=2.2)

    primary_scores = scores[
        (scores["fit_label"] == "standard")
        & np.isclose(scores["poison_rate"], config.primary_rate)
        & (scores["method"] == config.primary_method)
        & (scores["layer"] == final_layer)
        & (scores["token_selection"] == config.primary_token_selection)
        & (scores["rank"] == config.primary_rank)
    ].copy()
    order = ["correct", "counterfactual", "irrelevant"]
    primary_scores["condition_label"] = primary_scores["condition"].map(
        {"correct": "Correct", "counterfactual": "Counterfactual", "irrelevant": "Irrelevant"}
    )
    display_order = ["Correct", "Counterfactual", "Irrelevant"]
    display_palette = {
        "Correct": CONDITION_COLORS["correct"],
        "Counterfactual": CONDITION_COLORS["counterfactual"],
        "Irrelevant": CONDITION_COLORS["irrelevant"],
    }
    sns.boxplot(
        data=primary_scores,
        x="condition_label",
        y="score",
        hue="condition_label",
        order=display_order,
        hue_order=display_order,
        palette=display_palette,
        legend=False,
        width=0.55,
        linewidth=0.8,
        fliersize=0,
        ax=axes[1],
    )
    sns.stripplot(
        data=primary_scores,
        x="condition_label",
        y="score",
        order=display_order,
        color="#202124",
        size=2.2,
        alpha=0.55,
        jitter=0.18,
        ax=axes[1],
    )
    axes[1].set(
        xlabel="Held-out context",
        ylabel="Projection-energy ratio",
        title="Preregistered separation",
    )
    axes[1].tick_params(axis="x", rotation=18)
    axes[1].text(
        0.5,
        1.01,
        f"n={config.evaluation_examples} problems per condition",
        transform=axes[1].transAxes,
        ha="center",
        va="bottom",
        fontsize=5.5,
        color="#5F6368",
    )

    auc_panel = separation[
        (separation["fit_label"] == "standard")
        & (separation["method"] == "uncentered")
        & (separation["layer"] == final_layer)
        & (separation["token_selection"] == config.primary_token_selection)
    ]
    for rate, group in auc_panel.groupby("poison_rate"):
        axes[2].plot(
            group["rank"],
            group["auc_correct_vs_harmful"],
            marker="o",
            markersize=3,
            linewidth=1.3,
            color=RATE_COLORS.get(float(rate), "#333333"),
            label=f"{int(rate*100)}%",
        )
    axes[2].axhline(0.5, color="#9CA3AF", linewidth=0.8, linestyle=":")
    axes[2].set(
        xlabel="Rank",
        ylabel="AUROC: correct vs harmful",
        title="Rate and rank stability",
        ylim=(0.25, 1.0),
    )
    axes[2].legend(title="Calibration poison", fontsize=5.5, title_fontsize=5.5, ncol=2)
    for label, axis in zip("abc", axes, strict=True):
        axis.text(-0.15, 1.08, label, transform=axis.transAxes, fontweight="bold", fontsize=9)
    _save(fig, figures / "srg_stage3_primary")

    fig, axes = plt.subplots(1, 3, figsize=(7.08, 2.45), constrained_layout=True)
    heat = separation[
        (separation["fit_label"] == "standard")
        & np.isclose(separation["poison_rate"], config.primary_rate)
        & (separation["method"] == config.primary_method)
        & (separation["token_selection"] == config.primary_token_selection)
    ].pivot(index="layer", columns="rank", values="auc_correct_vs_harmful")
    sns.heatmap(
        heat,
        annot=True,
        fmt=".2f",
        cmap="vlag",
        center=0.5,
        vmin=0.25,
        vmax=0.75,
        cbar_kws={"label": "AUROC", "shrink": 0.75},
        annot_kws={"fontsize": 5.5},
        ax=axes[0],
    )
    axes[0].set(title="Layer × rank", xlabel="Rank", ylabel="Layer")

    token_panel = separation[
        (separation["fit_label"].isin(["standard", "token_ablation"]))
        & np.isclose(separation["poison_rate"], config.primary_rate)
        & (separation["method"] == config.primary_method)
        & (separation["layer"] == final_layer)
        & (separation["rank"] == config.primary_rank)
    ].drop_duplicates("token_selection")
    sns.barplot(
        data=token_panel,
        x="token_selection",
        y="auc_correct_vs_harmful",
        color="#6FA8DC",
        edgecolor="white",
        ax=axes[1],
    )
    axes[1].axhline(0.5, color="#9CA3AF", linewidth=0.8, linestyle=":")
    axes[1].set(title="Token selection", xlabel="Tokens", ylabel="AUROC")
    axes[1].tick_params(axis="x", rotation=24)
    axes[1].set_ylim(0.25, 0.8)

    control_panel = separation[
        (separation["fit_label"].isin(["standard", "poison_only", "random_subspace"]))
        & (separation["method"] == config.primary_method)
        & (separation["layer"] == final_layer)
        & (separation["rank"] == config.primary_rank)
        & (separation["token_selection"] == config.primary_token_selection)
    ].copy()
    control_panel = control_panel[
        ((control_panel["fit_label"] == "standard") & np.isclose(control_panel["poison_rate"], config.primary_rate))
        | (control_panel["fit_label"] != "standard")
    ]
    label_map = {
        "standard": "Mixed-fit SRG",
        "poison_only": "Poison-only",
        "random_subspace": "Random",
    }
    control_panel["control"] = control_panel["fit_label"].map(label_map)
    sns.barplot(
        data=control_panel,
        x="control",
        y="auc_correct_vs_harmful",
        hue="control",
        order=["Mixed-fit SRG", "Poison-only", "Random"],
        hue_order=["Mixed-fit SRG", "Poison-only", "Random"],
        palette={"Mixed-fit SRG": "#E59F00", "Poison-only": "#C44E52", "Random": "#9CA3AF"},
        legend=False,
        edgecolor="white",
        ax=axes[2],
    )
    axes[2].axhline(0.5, color="#9CA3AF", linewidth=0.8, linestyle=":")
    axes[2].set(title="Negative controls", xlabel="Fitted directions", ylabel="AUROC")
    axes[2].tick_params(axis="x", rotation=20)
    axes[2].set_ylim(0.25, 0.8)
    for label, axis in zip("abc", axes, strict=True):
        axis.text(-0.15, 1.08, label, transform=axis.transAxes, fontweight="bold", fontsize=9)
    _save(fig, figures / "srg_stage3_robustness")
