#!/usr/bin/env python3
"""Run heart disease classification experiments, compute feature stats, and save plots."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from heart_rf.data import load_config, load_raw_data, verify_raw_hash
from heart_rf.modeling import (
    compute_feature_stats,
    run_clean_models,
    run_presplit_oversampling,
)
from heart_rf.plots import (
    plot_confusion_matrices,
    plot_feature_signal,
    plot_model_comparison,
    plot_oversampling_effect,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    raw_sha256 = verify_raw_hash(cfg)
    df = load_raw_data(cfg, verify_hash=False)

    print(f"Loaded {len(df)} rows x {df.shape[1]} cols (SHA-256: {raw_sha256[:12]}...)")

    stats_df = compute_feature_stats(df, cfg)
    presplit_results, presplit_overlap = run_presplit_oversampling(df, cfg)
    clean_results, clean_overlap = run_clean_models(df, cfg)

    results_df = pd.DataFrame(presplit_results + clean_results)

    metrics_dir = ROOT / "results" / "metrics"
    figures_dir = ROOT / "results" / "figures"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    results_df.to_csv(metrics_dir / "model_results.csv", index=False)
    stats_df.to_csv(metrics_dir / "feature_stats.csv", index=False)

    summary = {
        "dataset": {
            "raw_path": cfg["data"]["raw_path"],
            "sha256": raw_sha256,
            "n_rows": int(len(df)),
            "n_cols": int(df.shape[1]),
            "positive_count": int((df[cfg["data"]["target_col"]] == cfg["data"]["positive_label"]).sum()),
            "negative_count": int((df[cfg["data"]["target_col"]] != cfg["data"]["positive_label"]).sum()),
            "alcohol_missing_count": int(df[cfg["features"]["alcohol_col"]].isna().sum()),
        },
        "presplit_overlap": presplit_overlap,
        "clean_overlap": clean_overlap,
        "max_numeric_univariate_auc": float(stats_df[stats_df["type"] == "numeric"]["univariate_auc"].max()),
        "max_categorical_cramers_v": float(stats_df[stats_df["type"] == "categorical"]["abs_effect"].max()),
        "min_categorical_p_value": float(stats_df[stats_df["type"] == "categorical"]["p_value"].min()),
    }
    (metrics_dir / "split_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    plot_oversampling_effect(results_df, figures_dir / "fig1_oversampling_effect.png")
    plot_model_comparison(results_df, figures_dir / "fig2_model_comparison.png")
    plot_confusion_matrices(results_df, figures_dir / "fig3_confusion_matrices.png")
    plot_feature_signal(stats_df, figures_dir / "fig4_feature_signal.png")

    print("\n=== SPLIT OVERLAP ===")
    print(json.dumps({"presplit_overlap": presplit_overlap, "clean_overlap": clean_overlap}, indent=2))

    print("\n=== MODEL RESULTS ===")
    cols = ["experiment", "model", "accuracy", "balanced_accuracy", "precision_yes", "recall_yes", "f1_yes", "roc_auc", "pr_auc", "mcc"]
    print(results_df[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
