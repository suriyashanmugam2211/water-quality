"""Data loading, exploration, cleaning, and leakage-free splitting utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
TARGET_COLUMN = "Potability"
FEATURE_COLUMNS = [
    "ph",
    "Hardness",
    "Solids",
    "Chloramines",
    "Sulfate",
    "Conductivity",
    "Organic_carbon",
    "Trihalomethanes",
    "Turbidity",
]

FEATURE_METADATA: dict[str, dict[str, Any]] = {
    "ph": {
        "display_name": "pH",
        "unit": "pH units",
        "min_valid": 0.0,
        "max_valid": 14.0,
        "default": 7.08,
        "guideline": "6.5 - 8.5 (WHO recommended)",
        "description": "Acid-base balance indicator of water.",
    },
    "Hardness": {
        "display_name": "Hardness",
        "unit": "mg/L",
        "min_valid": 0.0,
        "max_valid": 1000.0,
        "default": 196.37,
        "guideline": "< 300 mg/L as CaCO3",
        "description": "Concentration of dissolved calcium and magnesium salts.",
    },
    "Solids": {
        "display_name": "Total Dissolved Solids",
        "unit": "ppm",
        "min_valid": 0.0,
        "max_valid": 100000.0,
        "default": 22014.09,
        "guideline": "< 1000 ppm (WHO palatability)",
        "description": "Total inorganic and organic dissolved minerals.",
    },
    "Chloramines": {
        "display_name": "Chloramines",
        "unit": "ppm",
        "min_valid": 0.0,
        "max_valid": 50.0,
        "default": 7.12,
        "guideline": "<= 4.0 ppm (EPA/WHO)",
        "description": "Disinfectant compounds formed by chlorine and ammonia.",
    },
    "Sulfate": {
        "display_name": "Sulfate",
        "unit": "mg/L",
        "min_valid": 0.0,
        "max_valid": 2000.0,
        "default": 333.78,
        "guideline": "< 250 mg/L",
        "description": "Naturally occurring mineral anion affecting taste and laxative effect.",
    },
    "Conductivity": {
        "display_name": "Conductivity",
        "unit": "uS/cm",
        "min_valid": 0.0,
        "max_valid": 5000.0,
        "default": 426.21,
        "guideline": "<= 400 uS/cm (WHO)",
        "description": "Electrical conductance driven by dissolved ionic concentration.",
    },
    "Organic_carbon": {
        "display_name": "Organic Carbon",
        "unit": "ppm",
        "min_valid": 0.0,
        "max_valid": 100.0,
        "default": 14.28,
        "guideline": "< 2 ppm (treated), < 4 ppm (source)",
        "description": "Total organic matter available for disinfection byproduct formation.",
    },
    "Trihalomethanes": {
        "display_name": "Trihalomethanes",
        "unit": "ug/L",
        "min_valid": 0.0,
        "max_valid": 500.0,
        "default": 66.40,
        "guideline": "<= 80 ug/L (EPA) / <= 100 ug/L (WHO)",
        "description": "Chlorination disinfection byproducts linked to organic matter.",
    },
    "Turbidity": {
        "display_name": "Turbidity",
        "unit": "NTU",
        "min_valid": 0.0,
        "max_valid": 50.0,
        "default": 3.97,
        "guideline": "<= 5.0 NTU (WHO)",
        "description": "Optical measure of suspended particulates and cloudiness.",
    },
}


def resolve_dataset_path(csv_path: str | Path | None = None) -> Path:
    """Resolve the water_potability.csv path relative to project root."""
    if csv_path is not None:
        return Path(csv_path)
    project_root = Path(__file__).resolve().parent.parent
    return project_root / "water_potability.csv"


def load_dataset(csv_path: str | Path | None = None) -> pd.DataFrame:
    """Load the Water Potability CSV dataset and verify required columns."""
    path = resolve_dataset_path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}")

    df = pd.read_csv(path)
    expected_cols = set(FEATURE_COLUMNS + [TARGET_COLUMN])
    missing_cols = expected_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"Dataset missing required columns: {sorted(missing_cols)}")

    return df


def explore_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Compute Phase 1 exploratory statistics without mutating the dataset."""
    missing_counts = df.isnull().sum()
    missing_pct = (missing_counts / len(df) * 100.0).round(2)
    target_counts = df[TARGET_COLUMN].value_counts(dropna=False).sort_index()
    total_rows = int(len(df))

    return {
        "rows": total_rows,
        "columns": int(df.shape[1]),
        "feature_count": len(FEATURE_COLUMNS),
        "column_names": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "duplicate_count": int(df.duplicated().sum()),
        "missing_target_count": int(df[TARGET_COLUMN].isnull().sum()),
        "total_missing_cells": int(missing_counts.sum()),
        "missing_by_column": {
            col: {
                "count": int(missing_counts[col]),
                "percentage": float(missing_pct[col]),
            }
            for col in df.columns
        },
        "target_distribution": {
            "non_potable_count": int(target_counts.get(0, 0)),
            "potable_count": int(target_counts.get(1, 0)),
            "non_potable_pct": round(float(target_counts.get(0, 0) / total_rows * 100.0), 2)
            if total_rows
            else 0.0,
            "potable_pct": round(float(target_counts.get(1, 0) / total_rows * 100.0), 2)
            if total_rows
            else 0.0,
        },
        "head_records": df.head(5).replace({np.nan: None}).to_dict(orient="records"),
        "descriptive_stats": df.describe().round(4).to_dict(),
    }


def compute_iqr_outliers(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Quantify IQR-based outliers per feature (on non-null values)."""
    outlier_summary = []
    for col in FEATURE_COLUMNS:
        series = df[col].dropna()
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outlier_mask = (series < lower) | (series > upper)
        outlier_count = int(outlier_mask.sum())
        outlier_summary.append(
            {
                "feature": col,
                "display_name": FEATURE_METADATA[col]["display_name"],
                "q1": round(q1, 3),
                "median": round(float(series.median()), 3),
                "q3": round(q3, 3),
                "iqr": round(iqr, 3),
                "lower_fence": round(lower, 3),
                "upper_fence": round(upper, 3),
                "outlier_count": outlier_count,
                "outlier_pct": round(float(outlier_count / len(series) * 100.0), 2),
            }
        )
    return outlier_summary


def clean_and_split_data(
    df: pd.DataFrame,
    test_size: float = 0.20,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, dict[str, Any]]:
    """
    Phase 2 cleaning and leakage-free stratified 80/20 splitting.

    Drops rows missing the target variable and removes exact duplicates before
    splitting. Feature missing values are intentionally preserved so that median
    imputation is fitted strictly on X_train inside scikit-learn Pipelines.
    """
    initial_rows = len(df)
    cleaned = df.dropna(subset=[TARGET_COLUMN]).copy()
    rows_after_target_drop = len(cleaned)
    cleaned = cleaned.drop_duplicates().copy()
    rows_after_dedup = len(cleaned)

    X = cleaned[FEATURE_COLUMNS].copy()
    y = cleaned[TARGET_COLUMN].astype(int).copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    split_summary = {
        "initial_rows": int(initial_rows),
        "rows_dropped_missing_target": int(initial_rows - rows_after_target_drop),
        "duplicate_rows_dropped": int(rows_after_target_drop - rows_after_dedup),
        "cleaned_rows": int(rows_after_dedup),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_potable_pct": round(float((y_train == 1).mean() * 100.0), 2),
        "test_potable_pct": round(float((y_test == 1).mean() * 100.0), 2),
        "train_medians": {
            col: round(float(X_train[col].median()), 4) for col in FEATURE_COLUMNS
        },
    }

    return X_train, X_test, y_train, y_test, split_summary
