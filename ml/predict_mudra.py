"""Load the saved Mudra classifier and predict from one detected hand vector."""

from functools import lru_cache
import json
from pathlib import Path

import joblib
import numpy as np


MODEL_DIR = Path(__file__).resolve().parent / "models" / "mudra"


@lru_cache(maxsize=1)
def _load_artifacts():
    model_path = MODEL_DIR / "best_model.joblib"
    metadata_path = MODEL_DIR / "model_metadata.json"
    labels_path = MODEL_DIR / "label_mapping.json"
    missing = [str(path) for path in (model_path, metadata_path, labels_path) if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Required Mudra model artifacts unavailable: {', '.join(missing)}")
    model = joblib.load(model_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    labels = json.loads(labels_path.read_text(encoding="utf-8"))["classes"]
    return model, metadata, labels


def load_mudra_artifacts() -> None:
    _load_artifacts()


def predict_mudra(features):
    """Return a predicted label and supported confidence outputs for 63 features."""
    if features is None:
        raise ValueError("Hand landmarks are required; no feature input was provided.")
    try:
        vector = np.asarray(features, dtype=np.float32)
    except (TypeError, ValueError) as error:
        raise ValueError("Hand landmarks must be numeric.") from error
    model, metadata, labels = _load_artifacts()
    expected = int(metadata["feature_dimensions"])
    if vector.ndim != 1 or vector.shape[0] != expected:
        raise ValueError(f"Expected one {expected}-value hand landmark vector.")
    if not np.isfinite(vector).all():
        raise ValueError("Hand landmarks contain NaN or infinite values.")
    if np.all(vector == 0):
        raise ValueError("No hand detection is available; zero sentinels cannot be classified.")

    batch = vector.reshape(1, -1)
    predicted = str(model.predict(batch)[0])
    result = {"predicted_class": predicted, "confidence": None}
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(batch)[0]
        result["confidence"] = float(np.max(probabilities))
        result["class_probabilities"] = {
            str(label): float(probability)
            for label, probability in zip(model.classes_, probabilities)
        }
    elif hasattr(model, "decision_function"):
        scores = np.asarray(model.decision_function(batch))
        if scores.ndim == 1:
            scores = scores.reshape(1, -1)
        result["decision_scores"] = {
            str(label): float(score)
            for label, score in zip(model.classes_, scores[0])
        }
        result["score_type"] = "uncalibrated decision score, not probability"
    if predicted not in labels:
        raise RuntimeError(f"Saved model returned unknown class label: {predicted}")
    return result
