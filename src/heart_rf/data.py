"""Config loading, checksum verification, and dataset validation."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


def load_config(path: str | Path = "config/config.yaml") -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_raw_hash(cfg: dict[str, Any]) -> str:
    raw_path = Path(cfg["data"]["raw_path"])
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Raw dataset missing at {raw_path}. Run scripts/download_data.py first."
        )
    actual = sha256_file(raw_path)
    expected = cfg["data"].get("expected_sha256")
    if expected and actual != expected:
        raise ValueError(
            f"SHA-256 mismatch for {raw_path}: expected {expected}, got {actual}"
        )
    return actual


def validate_schema(df: pd.DataFrame, cfg: dict[str, Any]) -> None:
    feat = cfg["features"]
    target_col = cfg["data"]["target_col"]
    required = (
        feat["numeric"]
        + feat["nominal"]
        + feat["ordinal"]
        + [feat["alcohol_col"], target_col]
    )
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    target_vals = set(df[target_col].dropna().unique())
    if not target_vals.issubset({"No", "Yes"}):
        raise ValueError(f"Unexpected target values: {target_vals}")


def normalize_categorical_dtypes(df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Use object dtype with np.nan for categorical columns so sklearn handles missing values cleanly."""
    out = df.copy()
    feat = cfg["features"]
    cat_cols = feat["nominal"] + feat["ordinal"] + [feat["alcohol_col"]]
    for col in cat_cols:
        if col in out.columns:
            out[col] = out[col].astype("object").where(out[col].notna(), np.nan)
    return out


def load_raw_data(cfg: dict[str, Any], verify_hash: bool = True) -> pd.DataFrame:
    if verify_hash:
        verify_raw_hash(cfg)
    df = pd.read_csv(cfg["data"]["raw_path"])
    validate_schema(df, cfg)
    return normalize_categorical_dtypes(df, cfg)
