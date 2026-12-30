"""Training, evaluation, split overlap checks, and univariate feature statistics."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, OrdinalEncoder, StandardScaler
from xgboost import XGBClassifier


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> dict[str, Any]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_yes": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall_yes": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_yes": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def count_split_overlap(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: pd.Series | np.ndarray,
) -> dict[str, Any]:
    """Count exact feature rows from X_train that also appear in X_test."""
    train_hashes = set(pd.util.hash_pandas_object(X_train, index=False))
    test_hashes = pd.util.hash_pandas_object(X_test, index=False)
    shared = test_hashes.isin(train_hashes).to_numpy()
    y_arr = np.asarray(y_test)
    pos_mask = y_arr == 1
    neg_mask = y_arr == 0

    return {
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "n_positive_test": int(pos_mask.sum()),
        "n_negative_test": int(neg_mask.sum()),
        "overlap_test_rows": int(shared.sum()),
        "overlap_test_pct": float(shared.mean() * 100.0),
        "overlap_positive_test_rows": int(shared[pos_mask].sum()),
        "overlap_positive_test_pct": float(shared[pos_mask].mean() * 100.0) if pos_mask.any() else 0.0,
        "overlap_negative_test_rows": int(shared[neg_mask].sum()),
        "overlap_negative_test_pct": float(shared[neg_mask].mean() * 100.0) if neg_mask.any() else 0.0,
    }


def build_preprocessor(cfg: dict[str, Any]) -> ColumnTransformer:
    feat = cfg["features"]
    numeric_cols = feat["numeric"]
    nominal_cols = feat["nominal"]
    ordinal_cols = feat["ordinal"]
    ordinal_cats = [feat["ordinal_order"]] * len(ordinal_cols)
    alcohol_col = [feat["alcohol_col"]]
    alcohol_cats = [feat["alcohol_order"]]

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    nominal_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    drop="if_binary",
                    sparse_output=False,
                ),
            ),
        ]
    )
    ordinal_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OrdinalEncoder(
                    categories=ordinal_cats,
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
        ]
    )
    alcohol_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="None")),
            (
                "encoder",
                OrdinalEncoder(
                    categories=alcohol_cats,
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_cols),
            ("nom", nominal_pipe, nominal_cols),
            ("ord", ordinal_pipe, ordinal_cols),
            ("alc", alcohol_pipe, alcohol_col),
        ],
        remainder="drop",
    )


def oversample_minority(
    X: pd.DataFrame,
    y: pd.Series,
    random_state: int,
) -> tuple[pd.DataFrame, pd.Series]:
    """Randomly oversample minority class rows with replacement to match majority count."""
    df_tmp = X.copy()
    df_tmp["__target__"] = y.to_numpy()
    maj = df_tmp[df_tmp["__target__"] == 0]
    min_cls = df_tmp[df_tmp["__target__"] == 1]
    min_up = min_cls.sample(replace=True, n=len(maj), random_state=random_state)
    combined = pd.concat([maj, min_up], ignore_index=True)
    combined = combined.sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    y_out = combined.pop("__target__").astype(int)
    return combined, y_out


def run_presplit_oversampling(df: pd.DataFrame, cfg: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run Random Forest with preprocessing and minority oversampling applied before train/test split."""
    seed = int(cfg["project"]["random_state"])
    feat = cfg["features"]
    target_col = cfg["data"]["target_col"]
    pos_label = cfg["data"]["positive_label"]
    alcohol_col = feat["alcohol_col"]

    non_alc = [c for c in df.columns if c != alcohol_col]
    df_clean = df.dropna(subset=non_alc).reset_index(drop=True)

    ohe = OneHotEncoder(sparse_output=False)
    nom_arr = ohe.fit_transform(df_clean[feat["nominal"]])
    nom_df = pd.DataFrame(nom_arr, columns=ohe.get_feature_names_out(feat["nominal"]))

    ord_df = pd.DataFrame(index=df_clean.index)
    for col in feat["ordinal"]:
        le = LabelEncoder()
        ord_df[col] = le.fit_transform(df_clean[col].astype(str))

    alc_num = df_clean[alcohol_col].map({"Low": 0.0, "Medium": 1.0, "High": 2.0})
    alc_imp = SimpleImputer(strategy="mean").fit_transform(alc_num.to_frame()).ravel()
    alc_df = pd.DataFrame({alcohol_col: alc_imp})

    X_full = pd.concat([df_clean[feat["numeric"]].reset_index(drop=True), nom_df, ord_df, alc_df], axis=1)
    y_full = (df_clean[target_col] == pos_label).astype(int)

    X_up, y_up = oversample_minority(X_full, y_full, random_state=seed)

    X_train, X_test, y_train, y_test = train_test_split(
        X_up,
        y_up,
        test_size=float(cfg["splits"]["presplit_test_size"]),
        random_state=seed,
        stratify=y_up,
    )

    overlap = count_split_overlap(X_train, X_test, y_test)
    overlap["rows_after_dropna"] = int(len(df_clean))
    overlap["rows_after_presplit_upsampling"] = int(len(X_up))

    models = [
        (
            "RF (Pre-Split Oversampled, Tuned)",
            RandomForestClassifier(
                n_estimators=int(cfg["models"]["rf_tuned_n_estimators"]),
                max_depth=int(cfg["models"]["rf_tuned_max_depth"]),
                random_state=seed,
                n_jobs=-1,
            ),
        ),
        (
            "RF (Pre-Split Oversampled, Default)",
            RandomForestClassifier(
                n_estimators=100,
                random_state=seed,
                n_jobs=-1,
            ),
        ),
    ]

    results: list[dict[str, Any]] = []
    for name, clf in models:
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        y_prob = clf.predict_proba(X_test)[:, 1]
        results.append(
            {
                "experiment": "presplit_oversampling",
                "model": name,
                **compute_metrics(y_test.to_numpy(), y_pred, y_prob),
                "cv_roc_auc_mean": np.nan,
                "cv_roc_auc_std": np.nan,
                "cv_bal_acc_mean": np.nan,
                "cv_bal_acc_std": np.nan,
            }
        )

    return results, overlap


def _build_models(cfg: dict[str, Any], pos_weight: float) -> list[tuple[str, Any, bool]]:
    seed = int(cfg["project"]["random_state"])
    m = cfg["models"]
    return [
        ("Dummy (Majority Class)", DummyClassifier(strategy="most_frequent"), False),
        ("Logistic Regression", LogisticRegression(max_iter=1000, random_state=seed), False),
        (
            "Logistic Regression (Balanced)",
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed),
            False,
        ),
        ("KNN (k=5)", KNeighborsClassifier(n_neighbors=int(m["knn_neighbors"])), False),
        (
            "Random Forest (Default)",
            RandomForestClassifier(
                n_estimators=int(m["rf_n_estimators"]),
                random_state=seed,
                n_jobs=-1,
            ),
            False,
        ),
        (
            "Random Forest (Balanced)",
            RandomForestClassifier(
                n_estimators=int(m["rf_n_estimators"]),
                class_weight="balanced",
                random_state=seed,
                n_jobs=-1,
            ),
            False,
        ),
        (
            "Random Forest (Train-Only Oversampled)",
            RandomForestClassifier(
                n_estimators=int(m["rf_tuned_n_estimators"]),
                max_depth=int(m["rf_tuned_max_depth"]),
                random_state=seed,
                n_jobs=-1,
            ),
            True,
        ),
        (
            "XGBoost (Default)",
            XGBClassifier(
                n_estimators=int(m["xgb_n_estimators"]),
                max_depth=int(m["xgb_max_depth"]),
                learning_rate=float(m["xgb_learning_rate"]),
                eval_metric="logloss",
                random_state=seed,
                n_jobs=-1,
            ),
            False,
        ),
        (
            "XGBoost (Balanced)",
            XGBClassifier(
                n_estimators=int(m["xgb_n_estimators"]),
                max_depth=int(m["xgb_max_depth"]),
                learning_rate=float(m["xgb_learning_rate"]),
                scale_pos_weight=pos_weight,
                eval_metric="logloss",
                random_state=seed,
                n_jobs=-1,
            ),
            False,
        ),
    ]


def _evaluate_cv(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cfg: dict[str, Any],
    estimator,
    oversample_train: bool,
) -> tuple[float, float, float, float]:
    seed = int(cfg["project"]["random_state"])
    n_splits = int(cfg["splits"]["cv_folds"])
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    aucs: list[float] = []
    bals: list[float] = []

    for fold_idx, (tr_i, va_i) in enumerate(skf.split(X_train, y_train)):
        X_tr, y_tr = X_train.iloc[tr_i], y_train.iloc[tr_i]
        X_va, y_va = X_train.iloc[va_i], y_train.iloc[va_i]

        if oversample_train:
            X_tr, y_tr = oversample_minority(X_tr, y_tr, random_state=seed + fold_idx)

        pipe = Pipeline(
            steps=[
                ("prep", build_preprocessor(cfg)),
                ("clf", clone(estimator)),
            ]
        )
        pipe.fit(X_tr, y_tr)
        y_pred = pipe.predict(X_va)
        y_prob = pipe.predict_proba(X_va)[:, 1]
        aucs.append(float(roc_auc_score(y_va, y_prob)))
        bals.append(float(balanced_accuracy_score(y_va, y_pred)))

    return float(np.mean(aucs)), float(np.std(aucs)), float(np.mean(bals)), float(np.std(bals))


def run_clean_models(df: pd.DataFrame, cfg: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Split first, then fit all preprocessing and resampling on training data only."""
    seed = int(cfg["project"]["random_state"])
    target_col = cfg["data"]["target_col"]
    pos_label = cfg["data"]["positive_label"]

    X = df.drop(columns=[target_col])
    y = (df[target_col] == pos_label).astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=float(cfg["splits"]["clean_test_size"]),
        random_state=seed,
        stratify=y,
    )

    overlap = count_split_overlap(X_train, X_test, y_test)
    pos_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
    overlap["train_scale_pos_weight"] = pos_weight

    results: list[dict[str, Any]] = []
    for name, est, use_oversample in _build_models(cfg, pos_weight):
        cv_auc_m, cv_auc_s, cv_bal_m, cv_bal_s = _evaluate_cv(
            X_train,
            y_train,
            cfg,
            estimator=est,
            oversample_train=use_oversample,
        )

        X_fit, y_fit = (
            oversample_minority(X_train, y_train, random_state=seed)
            if use_oversample
            else (X_train, y_train)
        )
        pipe = Pipeline(
            steps=[
                ("prep", build_preprocessor(cfg)),
                ("clf", clone(est)),
            ]
        )
        pipe.fit(X_fit, y_fit)
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]

        results.append(
            {
                "experiment": "clean_split",
                "model": name,
                **compute_metrics(y_test.to_numpy(), y_pred, y_prob),
                "cv_roc_auc_mean": cv_auc_m,
                "cv_roc_auc_std": cv_auc_s,
                "cv_bal_acc_mean": cv_bal_m,
                "cv_bal_acc_std": cv_bal_s,
            }
        )

    return results, overlap


def compute_feature_stats(df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Compute univariate feature-target statistics for numeric and categorical columns."""
    feat = cfg["features"]
    target_col = cfg["data"]["target_col"]
    y = (df[target_col] == cfg["data"]["positive_label"]).astype(int)
    rows: list[dict[str, Any]] = []

    for col in feat["numeric"]:
        valid = df[col].notna()
        x = df.loc[valid, col].astype(float)
        yv = y.loc[valid]
        auc = float(roc_auc_score(yv, x))
        auc_sym = max(auc, 1.0 - auc)
        corr = float(x.corr(yv))
        rows.append(
            {
                "feature": col,
                "type": "numeric",
                "missing_count": int(df[col].isna().sum()),
                "univariate_auc": auc_sym,
                "abs_effect": abs(corr),
                "metric_name": "|Pearson r|",
                "p_value": np.nan,
                "extra_stat": float(x.skew()),
            }
        )

    cat_cols = feat["nominal"] + feat["ordinal"] + [feat["alcohol_col"]]
    for col in cat_cols:
        series = df[col].fillna("Missing") if col == feat["alcohol_col"] else df[col].dropna()
        yv = y.loc[series.index]
        ct = pd.crosstab(series, yv)
        chi2, p_val, _, _ = chi2_contingency(ct)
        n = ct.to_numpy().sum()
        k = min(ct.shape) - 1
        cramers_v = float(np.sqrt(chi2 / (n * max(k, 1))))
        pos_rates = ct[1] / ct.sum(axis=1)
        rate_spread = float(pos_rates.max() - pos_rates.min())
        rows.append(
            {
                "feature": col,
                "type": "categorical",
                "missing_count": int(df[col].isna().sum()),
                "univariate_auc": np.nan,
                "abs_effect": cramers_v,
                "metric_name": "Cramers V",
                "p_value": float(p_val),
                "extra_stat": rate_spread,
            }
        )

    return pd.DataFrame(rows)
