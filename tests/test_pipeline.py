"""Unit tests for preprocessing, split isolation, positive-control learning, and determinism."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from heart_rf.data import load_config, load_raw_data
from heart_rf.modeling import (
    build_preprocessor,
    count_split_overlap,
    oversample_minority,
    run_clean_models,
    run_presplit_oversampling,
)


def _sample_df(n: int = 80, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "Age": rng.integers(20, 80, size=n).astype(float),
            "Blood Pressure": rng.integers(120, 180, size=n).astype(float),
            "Cholesterol Level": rng.integers(150, 300, size=n).astype(float),
            "BMI": rng.uniform(18, 40, size=n),
            "Sleep Hours": rng.uniform(4, 10, size=n),
            "Triglyceride Level": rng.integers(100, 400, size=n).astype(float),
            "Fasting Blood Sugar": rng.integers(80, 160, size=n).astype(float),
            "CRP Level": rng.uniform(0, 15, size=n),
            "Homocysteine Level": rng.uniform(5, 20, size=n),
            "Gender": rng.choice(["Male", "Female"], size=n),
            "Smoking": rng.choice(["Yes", "No"], size=n),
            "Family Heart Disease": rng.choice(["Yes", "No"], size=n),
            "Diabetes": rng.choice(["Yes", "No"], size=n),
            "High Blood Pressure": rng.choice(["Yes", "No"], size=n),
            "Low HDL Cholesterol": rng.choice(["Yes", "No"], size=n),
            "High LDL Cholesterol": rng.choice(["Yes", "No"], size=n),
            "Exercise Habits": rng.choice(["Low", "Medium", "High"], size=n),
            "Stress Level": rng.choice(["Low", "Medium", "High"], size=n),
            "Sugar Consumption": rng.choice(["Low", "Medium", "High"], size=n),
            "Alcohol Consumption": rng.choice(["Low", "Medium", "High", None], size=n),
            "Heart Disease Status": np.where(np.arange(n) < int(n * 0.2), "Yes", "No"),
        }
    )


def test_preprocessor_imputes_missing_and_keeps_ordinal_order() -> None:
    cfg = load_config(ROOT / "config/config.yaml")
    df = _sample_df(60)
    df.loc[0, "Age"] = np.nan
    df.loc[1, "Alcohol Consumption"] = np.nan
    df.loc[2, "Exercise Habits"] = "Low"
    df.loc[3, "Exercise Habits"] = "Medium"
    df.loc[4, "Exercise Habits"] = "High"
    df.loc[2, "Alcohol Consumption"] = None
    df.loc[3, "Alcohol Consumption"] = "Low"
    df.loc[4, "Alcohol Consumption"] = "High"

    X = df.drop(columns=[cfg["data"]["target_col"]])
    prep = build_preprocessor(cfg)
    Xt = prep.fit_transform(X)

    assert not np.isnan(Xt).any()
    ex_col = Xt[:, 16]
    assert ex_col[2] < ex_col[3] < ex_col[4]
    alc_col = Xt[:, -1]
    assert alc_col[2] == 0.0 and alc_col[3] == 1.0 and alc_col[4] == 3.0


def test_train_only_oversampling_has_zero_test_overlap() -> None:
    df = _sample_df(100)
    X = df.drop(columns=["Heart Disease Status"])
    y = (df["Heart Disease Status"] == "Yes").astype(int)
    X_tr, X_te = X.iloc[:80].reset_index(drop=True), X.iloc[80:].reset_index(drop=True)
    y_tr, y_te = y.iloc[:80].reset_index(drop=True), y.iloc[80:].reset_index(drop=True)

    X_up, y_up = oversample_minority(X_tr, y_tr, random_state=42)
    assert (y_up == 0).sum() == (y_up == 1).sum()
    overlap = count_split_overlap(X_up, X_te, y_te)
    assert overlap["overlap_test_rows"] == 0


def test_clean_pipeline_learns_synthetic_signal() -> None:
    """Positive control: confirm clean pipeline achieves high ROC-AUC when real signal exists."""
    cfg = load_config(ROOT / "config/config.yaml")
    cfg = {
        **cfg,
        "splits": {**cfg["splits"], "cv_folds": 3},
        "models": {
            **cfg["models"],
            "rf_n_estimators": 50,
            "rf_tuned_n_estimators": 50,
            "xgb_n_estimators": 50,
        },
    }
    df = _sample_df(n=500, seed=7)
    score = (
        0.08 * (df["Age"] - 50.0)
        + 0.06 * (df["Blood Pressure"] - 150.0)
        + np.where(df["Smoking"] == "Yes", 1.8, -1.8)
    )
    threshold = np.quantile(score, 0.80)
    df["Heart Disease Status"] = np.where(score >= threshold, "Yes", "No")

    results, overlap = run_clean_models(df, cfg)
    by_model = {r["model"]: r for r in results}
    assert overlap["overlap_test_rows"] == 0
    assert by_model["Logistic Regression"]["roc_auc"] > 0.90
    assert by_model["Random Forest (Default)"]["roc_auc"] > 0.90


def test_raw_data_loads_and_presplit_run_is_deterministic() -> None:
    cfg = load_config(ROOT / "config/config.yaml")
    raw_path = ROOT / cfg["data"]["raw_path"]
    if not raw_path.exists():
        return
    df = load_raw_data(cfg, verify_hash=True)
    assert df.shape == (10000, 21)

    res1, ov1 = run_presplit_oversampling(df, cfg)
    res2, ov2 = run_presplit_oversampling(df, cfg)
    assert ov1["overlap_positive_test_pct"] > 50.0
    assert ov1["n_positive_test"] > 0
    assert res1[0]["accuracy"] == res2[0]["accuracy"]
    assert res1[0]["roc_auc"] == res2[0]["roc_auc"]
