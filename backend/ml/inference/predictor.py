from functools import lru_cache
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


@lru_cache(maxsize=1)
def _feature_columns() -> tuple[str, ...]:
    return tuple(_read_feature_columns())


def load_feature_columns() -> list[str]:
    """The 543 feature names, read from disk once and cached."""
    return list(_feature_columns())


def _read_feature_columns() -> list[str]:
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


@lru_cache(maxsize=1)
def load_model():
    try:
        model = joblib.load(MODEL_PATH)
    except (OSError, ValueError, ModuleNotFoundError) as exc:
        raise PredictionError(f"Could not load the trained model: {exc}") from exc
    # One CPU thread per call: the model is tiny per row, and letting LightGBM
    # spin up every core for each of ~1,000 calls is what froze the laptop.
    try:
        model.set_params(n_jobs=1)
    except Exception:
        pass
    return model


def features_to_vector(
    features: Mapping[str, float | int | None],
) -> tuple[list[str], np.ndarray]:
    columns = _feature_columns()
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
    return list(columns), vector


def _compatible_index(model) -> tuple[list[int], int]:
    classes = [int(label) for label in getattr(model, "classes_", [0, 1])]
    if 1 not in classes:
        raise PredictionError(
            "The saved model does not define compatibility class 1."
        )
    return classes, classes.index(1)


def _results(model, vectors: np.ndarray) -> list[dict]:
    if not hasattr(model, "predict") or not hasattr(model, "predict_proba"):
        raise PredictionError("The saved model does not support predict/predict_proba.")
    probabilities = np.asarray(model.predict_proba(vectors))
    classes, compatible_index = _compatible_index(model)
    if probabilities.ndim != 2 or compatible_index >= probabilities.shape[1]:
        raise PredictionError(
            "The saved model probability output does not match its class schema."
        )
    # Same as model.predict(): the class with the highest probability.
    predicted = probabilities.argmax(axis=1)
    out = []
    for row, best in zip(probabilities, predicted):
        score = float(row[compatible_index])
        if not np.isfinite(score):
            raise PredictionError("The saved model returned a non-finite score.")
        out.append({"compatibility_class": int(classes[int(best)]), "score": score})
    return out


def predict(features: Mapping[str, float | int | None]) -> dict:
    _, vector = features_to_vector(features)
    return _results(load_model(), vector)[0]


def predict_many(feature_rows) -> list[dict]:
    """Score many outfits in one model call (much faster than one at a time)."""
    feature_rows = list(feature_rows)
    if not feature_rows:
        return []
    vectors = np.vstack([features_to_vector(row)[1] for row in feature_rows])
    model = load_model()
    if len(feature_rows) > 64:
        # Big batches: a few threads help, but never the whole laptop.
        import os

        threads = max(1, min(4, int(os.environ.get("OMP_NUM_THREADS", "2"))))
        try:
            model.set_params(n_jobs=threads)
            return _results(model, vectors)
        finally:
            model.set_params(n_jobs=1)
    return _results(model, vectors)


predict.many = predict_many  # recommenders use the batch path when present
