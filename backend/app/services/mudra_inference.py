from __future__ import annotations

from pathlib import Path
from threading import Lock

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from ml.predict_mudra import load_mudra_artifacts, predict_mudra
from backend.app.schemas.recognition import MudraPredictionResponse


PROJECT_ROOT = Path(__file__).resolve().parents[3]
HAND_LANDMARKER_PATH = PROJECT_ROOT / "ml" / "models" / "hand_landmarker.task"
EXPECTED_FEATURE_DIMENSIONS = 63
MAX_IMAGE_PIXELS = 20_000_000


class InvalidImageError(ValueError):
    pass


class MudraInferenceService:
    def __init__(self) -> None:
        if not HAND_LANDMARKER_PATH.is_file():
            raise FileNotFoundError(
                f"MediaPipe hand landmark model is missing: {HAND_LANDMARKER_PATH}"
            )
        load_mudra_artifacts()
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(
                model_asset_path=str(HAND_LANDMARKER_PATH)
            ),
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._lock = Lock()

    def close(self) -> None:
        with self._lock:
            self._landmarker.close()

    def predict_image(self, image_bytes: bytes) -> MudraPredictionResponse:
        encoded = np.frombuffer(image_bytes, dtype=np.uint8)
        try:
            image_bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        except cv2.error as error:
            raise InvalidImageError(
                "The uploaded file is not a readable image."
            ) from error
        if image_bgr is None:
            raise InvalidImageError("The uploaded file is not a readable image.")
        height, width = image_bgr.shape[:2]
        if width * height > MAX_IMAGE_PIXELS:
            raise InvalidImageError(
                f"Image dimensions exceed the {MAX_IMAGE_PIXELS:,}-pixel limit."
            )

        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
        with self._lock:
            result = self._landmarker.detect(mp_image)

        hands = result.hand_landmarks or []
        if not hands:
            return MudraPredictionResponse(
                status="no_hand_detected",
                predicted_mudra=None,
                confidence=None,
                class_probabilities=None,
                detection_count=0,
                feature_dimensions=None,
                message="No hand was detected. No prediction was made.",
            )
        if len(hands) > 1:
            return MudraPredictionResponse(
                status="multiple_hands_detected",
                predicted_mudra=None,
                confidence=None,
                class_probabilities=None,
                detection_count=len(hands),
                feature_dimensions=None,
                message=(
                    "Multiple hands were detected. Submit an image with one visible "
                    "hand; no prediction was made."
                ),
            )

        features = np.asarray(
            [
                coordinate
                for landmark in hands[0]
                for coordinate in (landmark.x, landmark.y, landmark.z)
            ],
            dtype=np.float32,
        )
        if features.shape != (EXPECTED_FEATURE_DIMENSIONS,):
            raise RuntimeError(
                "MediaPipe returned an unexpected feature dimension: "
                f"{features.shape}; expected ({EXPECTED_FEATURE_DIMENSIONS},)."
            )

        prediction = predict_mudra(features)
        return MudraPredictionResponse(
            status="ok",
            predicted_mudra=prediction["predicted_class"],
            confidence=prediction.get("confidence"),
            class_probabilities=prediction.get("class_probabilities"),
            detection_count=1,
            feature_dimensions=int(features.size),
            message="One hand detected and classified.",
        )


_service: MudraInferenceService | None = None
_service_lock = Lock()


def get_mudra_inference_service() -> MudraInferenceService:
    global _service
    if _service is None:
        with _service_lock:
            if _service is None:
                _service = MudraInferenceService()
    return _service


def close_mudra_inference_service() -> None:
    global _service
    with _service_lock:
        if _service is not None:
            _service.close()
            _service = None
