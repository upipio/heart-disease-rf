"""Generate comparison plots for model metrics and feature statistics."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


sns.set_theme(style="whitegrid", context="notebook")


def plot_oversampling_effect(results_df: pd.DataFrame, out_path: Path) -> None:
    targets = [
        "RF (Pre-Split Oversampled, Tuned)",
        "Random Forest (Train-Only Oversampled)",
        "Random Forest (Balanced)",
        "Random Forest (Default)",
        "Dummy (Majority Class)",
    ]
    sub = results_df[results_df["model"].isin(targets)].copy()
    sub["model"] = pd.Categorical(sub["model"], categories=targets, ordered=True)
    sub = sub.sort_values("model")

    metrics = [
        ("accuracy", "Accuracy"),
        ("balanced_accuracy", "Balanced Acc"),
        ("f1_yes", "F1 (Yes)"),
        ("roc_auc", "ROC-AUC"),
    ]
    x = np.arange(len(sub))
    width = 0.2

    fig, ax = plt.subplots(figsize=(11, 5.5))
    palette = ["#2b5c8f", "#2e8b57", "#d97706", "#b91c1c"]
    for idx, (col, label) in enumerate(metrics):
        bars = ax.bar(x + (idx - 1.5) * width, sub[col], width, label=label, color=palette[idx])
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.015,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.axhline(0.80, color="gray", linestyle="--", linewidth=1, alpha=0.7, label="80% Majority Rate")
    ax.axhline(0.50, color="black", linestyle=":", linewidth=1, alpha=0.6, label="0.50 Chance Level")
    ax.set_xticks(x)
    ax.set_xticklabels(
        [
            "RF (Pre-Split\nOversampled)",
            "RF (Train-Only\nOversampled)",
            "RF (Class\nBalanced)",
            "RF\n(Default)",
            "Dummy\n(All 'No')",
        ],
        fontsize=9,
    )
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title("Random Forest Metrics: Pre-Split vs. Train-Only Oversampling", fontweight="bold")
    ax.legend(ncol=3, loc="upper right", fontsize=8.5)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_model_comparison(results_df: pd.DataFrame, out_path: Path) -> None:
    clean = results_df[results_df["experiment"] == "clean_split"].copy()
    clean = clean.sort_values("roc_auc", ascending=True)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.6), sharey=True)
    y = np.arange(len(clean))

    axes[0].barh(y - 0.18, clean["accuracy"], height=0.35, label="Accuracy", color="#3b82f6")
    axes[0].barh(y + 0.18, clean["balanced_accuracy"], height=0.35, label="Balanced Accuracy", color="#10b981")
    axes[0].axvline(0.80, color="#3b82f6", linestyle="--", linewidth=1, alpha=0.6)
    axes[0].axvline(0.50, color="#10b981", linestyle=":", linewidth=1, alpha=0.7)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(clean["model"], fontsize=9)
    axes[0].set_xlim(0, 1.0)
    axes[0].set_xlabel("Score")
    axes[0].set_title("Accuracy vs. Balanced Accuracy", fontweight="bold")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False, fontsize=8.5)

    axes[1].barh(y - 0.18, clean["roc_auc"], height=0.35, label="Test ROC-AUC", color="#8b5cf6")
    axes[1].barh(y + 0.18, clean["recall_yes"], height=0.35, label="Recall (Yes)", color="#f59e0b")
    axes[1].axvline(0.50, color="black", linestyle=":", linewidth=1, alpha=0.7)
    axes[1].set_xlim(0, 1.0)
    axes[1].set_xlabel("Score")
    axes[1].set_title("ROC-AUC and Positive Recall", fontweight="bold")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False, fontsize=8.5)

    fig.suptitle("Hold-Out Test Performance Across Nine Classifiers (Clean Split)", fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices(results_df: pd.DataFrame, out_path: Path) -> None:
    chosen = [
        ("RF (Pre-Split Oversampled, Tuned)", "RF (Pre-Split Oversampled)"),
        ("Random Forest (Default)", "RF (Clean, Default)"),
        ("Random Forest (Train-Only Oversampled)", "RF (Train-Only Oversampled)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.0))
    for ax, (model_name, title) in zip(axes, chosen):
        row = results_df[results_df["model"] == model_name].iloc[0]
        cm = np.array([[row["tn"], row["fp"]], [row["fn"], row["tp"]]])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            ax=ax,
            xticklabels=["Pred No", "Pred Yes"],
            yticklabels=["True No", "True Yes"],
        )
        ax.set_title(
            f"{title}\nAcc={row['accuracy']:.4f} | BalAcc={row['balanced_accuracy']:.4f}",
            fontsize=10,
            fontweight="bold",
        )

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_feature_signal(stats_df: pd.DataFrame, out_path: Path) -> None:
    num = stats_df[stats_df["type"] == "numeric"].sort_values("univariate_auc", ascending=True)
    cat = stats_df[stats_df["type"] == "categorical"].sort_values("abs_effect", ascending=True)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    axes[0].barh(num["feature"], num["univariate_auc"], color="#2563eb")
    axes[0].axvline(0.50, color="red", linestyle="--", linewidth=1, label="Chance (0.50)")
    axes[0].set_xlim(0.45, 0.65)
    axes[0].set_xlabel("Symmetric Univariate ROC-AUC")
    axes[0].set_title("Numeric Features", fontweight="bold")
    axes[0].legend(fontsize=8.5)

    axes[1].barh(cat["feature"], cat["abs_effect"], color="#059669")
    axes[1].axvline(0.10, color="red", linestyle="--", linewidth=1, label="Weak Effect (0.10)")
    axes[1].set_xlim(0.0, max(0.15, float(cat["abs_effect"].max()) * 1.3))
    axes[1].set_xlabel("Cramér's V")
    axes[1].set_title("Categorical Features", fontweight="bold")
    axes[1].legend(fontsize=8.5)

    fig.suptitle("Univariate Feature Association with Heart Disease Status", fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
