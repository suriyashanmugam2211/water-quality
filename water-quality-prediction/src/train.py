"""Model training and Joblib serialization for Water Quality Prediction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.preprocessing import (
    FEATURE_COLUMNS,
    RANDOM_STATE,
    clean_and_split_data,
    load_dataset,
)

MODEL_SPECS: dict[str, dict[str, str]] = {
    "logistic_regression": {
        "name": "Logistic Regression",
        "filename": "logistic_regression.pkl",
        "pipeline_desc": "SimpleImputer(median) -> StandardScaler -> LogisticRegression",
    },
    "decision_tree": {
        "name": "Decision Tree Classifier",
        "filename": "decision_tree.pkl",
        "pipeline_desc": "SimpleImputer(median) -> DecisionTreeClassifier",
    },
    "random_forest": {
        "name": "Random Forest Classifier",
        "filename": "random_forest.pkl",
        "pipeline_desc": "SimpleImputer(median) -> RandomForestClassifier",
    },
}


def build_pipelines(random_state: int = RANDOM_STATE) -> dict[str, Pipeline]:
    """Construct scikit-learn pipelines preventing train/test data leakage."""
    return {
        "logistic_regression": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=1000,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "decision_tree": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "classifier",
                    DecisionTreeClassifier(
                        max_depth=10,
                        min_samples_leaf=5,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=200,
                        min_samples_leaf=2,
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }


def train_and_save_models(
    csv_path: str | Path | None = None,
    models_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Train all 3 pipelines on the stratified training split and serialize via Joblib."""
    project_root = Path(__file__).resolve().parent.parent
    target_models_dir = Path(models_dir) if models_dir else project_root / "models"
    target_models_dir.mkdir(parents=True, exist_ok=True)

    df = load_dataset(csv_path)
    X_train, X_test, y_train, y_test, split_summary = clean_and_split_data(df)

    pipelines = build_pipelines()
    selection_scores: dict[str, dict[str, float]] = {}

    for key, pipeline in pipelines.items():
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        # Primary ranking metric: F1-score for Potable class (1), plus macro F1 & unsafe recall (class 0)
        f1_potable = float(f1_score(y_test, y_pred, pos_label=1, zero_division=0))
        f1_macro = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
        recall_unsafe = float(recall_score(y_test, y_pred, pos_label=0, zero_division=0))

        selection_scores[key] = {
            "f1_potable": f1_potable,
            "f1_macro": f1_macro,
            "recall_unsafe": recall_unsafe,
        }

        model_path = target_models_dir / MODEL_SPECS[key]["filename"]
        joblib.dump(pipeline, model_path)

    # Select best model by F1-score (potable F1 primary, breaking ties with unsafe water recall + macro F1)
    best_key = max(
        selection_scores.keys(),
        key=lambda k: (
            selection_scores[k]["f1_potable"],
            selection_scores[k]["recall_unsafe"],
            selection_scores[k]["f1_macro"],
        ),
    )

    best_pipeline = pipelines[best_key]
    best_model_path = target_models_dir / "best_model.pkl"
    joblib.dump(best_pipeline, best_model_path)

    metadata = {
        "best_model_key": best_key,
        "best_model_name": MODEL_SPECS[best_key]["name"],
        "feature_columns": FEATURE_COLUMNS,
        "random_state": RANDOM_STATE,
        "split_summary": split_summary,
        "selection_scores": selection_scores,
        "saved_models": {
            key: str((target_models_dir / spec["filename"]).name)
            for key, spec in MODEL_SPECS.items()
        }
        | {"best_model": "best_model.pkl"},
    }

    with open(target_models_dir / "model_metadata.json", "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)

    return metadata


if __name__ == "__main__":
    summary = train_and_save_models()
    print(f"Best model selected: {summary['best_model_name']} ({summary['best_model_key']})")
    for k, scores in summary["selection_scores"].items():
        print(
            f"  - {MODEL_SPECS[k]['name']}: "
            f"F1 (Potable)={scores['f1_potable']:.4f}, "
            f"Macro F1={scores['f1_macro']:.4f}, "
            f"Unsafe Water Recall={scores['recall_unsafe']:.4f}"
        )
