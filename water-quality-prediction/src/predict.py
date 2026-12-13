"""Inference and input validation using serialized Joblib pipelines."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.preprocessing import FEATURE_COLUMNS, FEATURE_METADATA
from src.train import MODEL_SPECS

SAFETY_DISCLAIMER = (
    "Disclaimer: This prediction is produced by a statistical machine learning model "
    "trained on historical water quality measurements and is NOT a substitute for "
    "certified laboratory microbiological, chemical, or regulatory water testing."
)

_MODEL_CACHE: dict[str, Any] = {}


def load_saved_model(
    model_key: str = "best_model",
    models_dir: str | Path | None = None,
) -> tuple[Any, str]:
    """Load a persisted scikit-learn pipeline via Joblib without retraining."""
    project_root = Path(__file__).resolve().parent.parent
    target_models_dir = Path(models_dir) if models_dir else project_root / "models"

    if model_key == "best_model":
        filename = "best_model.pkl"
        meta_path = target_models_dir / "model_metadata.json"
        if meta_path.exists():
            with open(meta_path, "r", encoding="utf-8") as fh:
                model_label = json.load(fh).get("best_model_name", "Best Performing Model")
        else:
            model_label = "Best Performing Model"
    elif model_key in MODEL_SPECS:
        filename = MODEL_SPECS[model_key]["filename"]
        model_label = MODEL_SPECS[model_key]["name"]
    else:
        raise ValueError(
            f"Unknown model_key '{model_key}'. Expected 'best_model' or one of {list(MODEL_SPECS.keys())}."
        )

    model_path = target_models_dir / filename
    if not model_path.exists():
        raise FileNotFoundError(
            f"Serialized model not found at {model_path}. Run training pipeline first."
        )

    cache_key = str(model_path.resolve())
    if cache_key not in _MODEL_CACHE:
        _MODEL_CACHE[cache_key] = joblib.load(model_path)

    return _MODEL_CACHE[cache_key], model_label


def validate_sample_inputs(sample: dict[str, Any]) -> dict[str, float]:
    """Validate and coerce all 9 required water quality features."""
    if not isinstance(sample, dict):
        raise ValueError("Input sample must be a dictionary of water quality measurements.")

    cleaned: dict[str, float] = {}
    errors: list[str] = []

    for col in FEATURE_COLUMNS:
        if col not in sample or sample[col] is None or sample[col] == "":
            errors.append(f"Missing required parameter '{col}'.")
            continue

        try:
            val = float(sample[col])
        except (TypeError, ValueError):
            errors.append(f"Parameter '{col}' must be numeric.")
            continue

        if not math.isfinite(val):
            errors.append(f"Parameter '{col}' must be a finite number.")
            continue

        meta = FEATURE_METADATA[col]
        if val < meta["min_valid"] or val > meta["max_valid"]:
            errors.append(
                f"Parameter '{meta['display_name']}' ({val}) must be between "
                f"{meta['min_valid']} and {meta['max_valid']} {meta['unit']}."
            )
            continue

        cleaned[col] = val

    if errors:
        raise ValueError(" ".join(errors))

    return cleaned


def _check_guideline_notes(cleaned: dict[str, float]) -> list[str]:
    """Check standard drinking-water reference ranges for context."""
    notes: list[str] = []
    if cleaned["ph"] < 6.5 or cleaned["ph"] > 8.5:
        notes.append(f"pH ({cleaned['ph']:.2f}) is outside typical 6.5–8.5 drinking water guidelines.")
    if cleaned["Chloramines"] > 4.0:
        notes.append(f"Chloramines ({cleaned['Chloramines']:.2f} ppm) exceeds the 4.0 ppm disinfectant limit.")
    if cleaned["Trihalomethanes"] > 80.0:
        notes.append(f"Trihalomethanes ({cleaned['Trihalomethanes']:.2f} ug/L) exceeds 80 ug/L EPA guidance.")
    if cleaned["Turbidity"] > 5.0:
        notes.append(f"Turbidity ({cleaned['Turbidity']:.2f} NTU) exceeds 5.0 NTU clarity threshold.")
    if cleaned["Solids"] > 1000.0:
        notes.append(f"Total Dissolved Solids ({cleaned['Solids']:.1f} ppm) exceeds 1,000 ppm palatability threshold.")
    return notes


def predict_water_quality(
    sample: dict[str, Any],
    model_key: str = "best_model",
    models_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Validate inputs, predict potability using the persisted model, and return probabilities."""
    cleaned = validate_sample_inputs(sample)
    model, model_label = load_saved_model(model_key=model_key, models_dir=models_dir)

    input_df = pd.DataFrame([cleaned], columns=FEATURE_COLUMNS)
    prediction = int(model.predict(input_df)[0])
    probabilities = model.predict_proba(input_df)[0]

    non_potable_prob = float(probabilities[0])
    potable_prob = float(probabilities[1])

    return {
        "prediction": prediction,
        "label": "Potable" if prediction == 1 else "Non-potable",
        "is_potable": prediction == 1,
        "probabilities": {
            "non_potable": round(non_potable_prob, 4),
            "potable": round(potable_prob, 4),
        },
        "confidence": round(max(non_potable_prob, potable_prob), 4),
        "model_key": model_key,
        "model_name": model_label,
        "validated_inputs": cleaned,
        "guideline_notes": _check_guideline_notes(cleaned),
        "disclaimer": SAFETY_DISCLAIMER,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict water potability from JSON sample.")
    parser.add_argument("--json", type=str, required=True, help="JSON string of feature values")
    parser.add_argument(
        "--model",
        type=str,
        default="best_model",
        help="Model key: best_model, logistic_regression, decision_tree, random_forest",
    )
    args = parser.parse_args()

    payload = json.loads(args.json)
    output = predict_water_quality(payload, model_key=args.model)
    print(json.dumps(output))
