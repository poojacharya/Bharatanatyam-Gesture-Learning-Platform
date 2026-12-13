"""Load the selected Navarasa classifier and predict its required feature vector."""

from functools import lru_cache
import json
from pathlib import Path

import joblib
import numpy as np


MODEL_DIR = Path(__file__).resolve().parent / "models" / "navarasa"


@lru_cache(maxsize=1)
def _load_artifacts():
    model_path = MODEL_DIR / "best_model.joblib"
    metadata_path = MODEL_DIR / "model_metadata.json"
    labels_path = MODEL_DIR / "label_mapping.json"
    missing = [str(path) for path in (model_path, metadata_path, labels_path) if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Required Navarasa model artifacts unavailable: {', '.join(missing)}"
        )
    model = joblib.load(model_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    labels = json.loads(labels_path.read_text(encoding="utf-8"))["classes"]
    return model, metadata, labels


def load_navarasa_artifacts() -> None:
    _load_artifacts()


def predict_navarasa(features, feature_set=None):
    """Predict one class from the selected 52/1434/1486-value feature set.

    The required feature set is determined by model metadata. For a combined
    model, concatenate face landmarks first and blendshapes second.
    """
    if features is None:
        raise ValueError("Navarasa features are required; no feature input was provided.")
    try:
        vector = np.asarray(features, dtype=np.float32)
    except (TypeError, ValueError) as error:
        raise ValueError("Navarasa features must be numeric.") from error
    model, metadata, labels = _load_artifacts()
    expected_set = metadata["selected_feature_set"]
    if feature_set is not None and feature_set != expected_set:
        raise ValueError(
            f"This model requires '{expected_set}' features, not '{feature_set}'."
        )
    expected = int(metadata["feature_dimensions"])
    if vector.ndim != 1 or vector.shape[0] != expected:
        raise ValueError(
            f"This model requires one {expected}-value '{expected_set}' feature vector."
        )
    if not np.isfinite(vector).all():
        raise ValueError("Navarasa features contain NaN or infinite values.")
    if np.all(vector == 0):
        raise ValueError("No face detection is available; zero sentinels cannot be classified.")

    batch = vector.reshape(1, -1)
    predicted = str(model.predict(batch)[0])
    result = {
        "predicted_class": predicted,
        "feature_set": expected_set,
        "confidence": None,
    }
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
