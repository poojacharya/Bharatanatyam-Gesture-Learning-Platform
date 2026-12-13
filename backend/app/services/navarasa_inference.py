from threading import Lock

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from backend.app.schemas.recognition import NavarasaPredictionResponse
from backend.app.services.mudra_inference import (
    InvalidImageError,
    MAX_IMAGE_PIXELS,
    PROJECT_ROOT,
)
from ml.predict_navarasa import load_navarasa_artifacts, predict_navarasa


FACE_LANDMARKER_PATH = PROJECT_ROOT / "ml" / "models" / "face_landmarker.task"
FACE_LANDMARK_COUNT = 478
BLENDSHAPE_COUNT = 52
EXPECTED_FEATURE_DIMENSIONS = 1486


class NavarasaInferenceService:
    def __init__(self) -> None:
        if not FACE_LANDMARKER_PATH.is_file():
            raise FileNotFoundError(
                f"MediaPipe face landmark model is missing: {FACE_LANDMARKER_PATH}"
            )
        load_navarasa_artifacts()
        options = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(
                model_asset_path=str(FACE_LANDMARKER_PATH)
            ),
            num_faces=2,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=False,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._lock = Lock()

    def close(self) -> None:
        with self._lock:
            self._landmarker.close()

    def predict_image(self, image_bytes: bytes) -> NavarasaPredictionResponse:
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

        faces = result.face_landmarks or []
        if not faces:
            return NavarasaPredictionResponse(
                status="no_face_detected",
                predicted_navarasa=None,
                confidence=None,
                class_probabilities=None,
                detection_count=0,
                feature_dimensions=None,
                message="No face was detected. No prediction was made.",
            )
        if len(faces) > 1:
            return NavarasaPredictionResponse(
                status="multiple_faces_detected",
                predicted_navarasa=None,
                confidence=None,
                class_probabilities=None,
                detection_count=len(faces),
                feature_dimensions=None,
                message=(
                    "Multiple faces were detected. Submit an image with one visible "
                    "face; no prediction was made."
                ),
            )
        if len(faces[0]) != FACE_LANDMARK_COUNT:
            raise RuntimeError(
                "MediaPipe returned an unexpected face landmark count: "
                f"{len(faces[0])}; expected {FACE_LANDMARK_COUNT}."
            )

        blendshape_results = result.face_blendshapes or []
        if len(blendshape_results) != 1:
            return self._blendshapes_unavailable()
        blendshapes = blendshape_results[0]
        if len(blendshapes) != BLENDSHAPE_COUNT:
            return self._blendshapes_unavailable(
                f"Expected {BLENDSHAPE_COUNT} blendshape values; "
                f"received {len(blendshapes)}."
            )

        landmarks = np.asarray(
            [
                coordinate
                for landmark in faces[0]
                for coordinate in (landmark.x, landmark.y, landmark.z)
            ],
            dtype=np.float32,
        )
        blendshape_values = np.asarray(
            [category.score for category in blendshapes], dtype=np.float32
        )
        if landmarks.shape != (FACE_LANDMARK_COUNT * 3,):
            raise RuntimeError(
                f"Expected 1,434 face landmark values; received {landmarks.size}."
            )
        if blendshape_values.shape != (BLENDSHAPE_COUNT,):
            return self._blendshapes_unavailable(
                f"Expected {BLENDSHAPE_COUNT} blendshape values; "
                f"received {blendshape_values.size}."
            )

        combined_features = np.concatenate((landmarks, blendshape_values))
        if combined_features.shape != (EXPECTED_FEATURE_DIMENSIONS,):
            raise RuntimeError(
                "Navarasa feature dimension mismatch: "
                f"received {combined_features.size}; "
                f"expected {EXPECTED_FEATURE_DIMENSIONS}."
            )
        if not np.isfinite(combined_features).all():
            return self._blendshapes_unavailable(
                "Extracted face features contain non-finite values."
            )

        prediction = predict_navarasa(combined_features, feature_set="combined")
        return NavarasaPredictionResponse(
            status="ok",
            predicted_navarasa=prediction["predicted_class"],
            confidence=prediction.get("confidence"),
            class_probabilities=prediction.get("class_probabilities"),
            detection_count=1,
            feature_dimensions=int(combined_features.size),
            message="One face and its blendshapes were detected and classified.",
        )

    @staticmethod
    def _blendshapes_unavailable(
        message: str = "Blendshape features are unavailable.",
    ) -> NavarasaPredictionResponse:
        return NavarasaPredictionResponse(
            status="blendshapes_unavailable",
            predicted_navarasa=None,
            confidence=None,
            class_probabilities=None,
            detection_count=1,
            feature_dimensions=None,
            message=f"{message} No prediction was made.",
        )


_service: NavarasaInferenceService | None = None
_service_lock = Lock()


def get_navarasa_inference_service() -> NavarasaInferenceService:
    global _service
    if _service is None:
        with _service_lock:
            if _service is None:
                _service = NavarasaInferenceService()
    return _service


def close_navarasa_inference_service() -> None:
    global _service
    with _service_lock:
        if _service is not None:
            _service.close()
            _service = None
