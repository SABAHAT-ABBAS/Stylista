import json
from pathlib import Path
from typing import Mapping

import joblib
import numpy as np


MODEL_DIR = Path(__file__).resolve().parents[1] / "models" / "STYLISTA_FINAL_MODEL"
MODEL_PATH = MODEL_DIR / "stylista_compatibility_model.joblib"
FEATURE_COLUMNS_PATH = MODEL_DIR / "feature_columns.json"


class PredictionError(RuntimeError):
    pass


def load_feature_columns() -> list[str]:
    if not FEATURE_COLUMNS_PATH.is_file():
        raise PredictionError(
            f"Feature schema is missing: {FEATURE_COLUMNS_PATH}"
        )
    columns = json.loads(FEATURE_COLUMNS_PATH.read_text(encoding="utf-8"))
    if not isinstance(columns, list) or len(columns) != 543:
        raise PredictionError(
            f"Expected 543 feature names, received {len(columns) if isinstance(columns, list) else 'unknown'}."
        )
    if len(set(columns)) != len(columns):
        raise PredictionError("Feature schema contains duplicate names.")
    return columns


def load_model():
    try:
        model = joblib.load(MODEL_PATH)
    except (OSError, ValueError, ModuleNotFoundError) as exc:
        raise PredictionError(f"Could not load the trained model: {exc}") from exc
    return model


def features_to_vector(
    features: Mapping[str, float | int | None],
) -> tuple[list[str], np.ndarray]:
    columns = load_feature_columns()
    missing = [name for name in columns if name not in features]
    extra = sorted(set(features) - set(columns))
    if missing:
        raise PredictionError(
            f"Missing required features: {missing}"
        )
    if extra:
        raise PredictionError(
            f"Unexpected features: {extra}"
        )

    vector = np.asarray(
        [[features[name] for name in columns]],
        dtype=np.float32,
    )
    if not np.isfinite(vector).all():
        raise PredictionError(
            "All 543 features must be finite; incomplete pair statistics must not be filled."
        )
    return columns, vector


def predict(features: Mapping[str, float | int | None]) -> dict:
    _, vector = features_to_vector(features)
    model = load_model()
    if not hasattr(model, "predict") or not hasattr(model, "predict_proba"):
        raise PredictionError("The saved model does not support predict/predict_proba.")

    predicted = int(model.predict(vector)[0])
    probabilities = model.predict_proba(vector)[0]
    classes = list(getattr(model, "classes_", [0, 1]))
    score_index = classes.index(predicted) if predicted in classes else 0
    return {
        "compatibility_class": predicted,
        "score": float(probabilities[score_index]),
    }
