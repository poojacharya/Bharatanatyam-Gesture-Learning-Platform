from typing import Literal

from pydantic import BaseModel, Field


class MudraPredictionResponse(BaseModel):
    status: Literal["ok", "no_hand_detected", "multiple_hands_detected"] = Field(
        description="Detection and inference outcome."
    )
    predicted_mudra: str | None = Field(
        description="Predicted label; null when no prediction was made."
    )
    confidence: float | None = Field(
        description="Highest model probability; null when no prediction was made."
    )
    class_probabilities: dict[str, float] | None = Field(
        description="Per-class model probabilities; null when no prediction was made."
    )
    detection_count: int = Field(description="Number of detected hands, up to two.")
    feature_dimensions: int | None = Field(
        description="Landmark vector size used for inference, or null without one hand."
    )
    message: str


class NavarasaPredictionResponse(BaseModel):
    status: Literal[
        "ok",
        "no_face_detected",
        "multiple_faces_detected",
        "blendshapes_unavailable",
    ] = Field(description="Face detection and inference outcome.")
    predicted_navarasa: str | None = Field(
        description="Predicted rasa label; null when no prediction was made."
    )
    confidence: float | None = Field(
        description="Highest model probability; null when no prediction was made."
    )
    class_probabilities: dict[str, float] | None = Field(
        description="Per-class model probabilities; null when no prediction was made."
    )
    detection_count: int = Field(description="Number of detected faces, up to two.")
    feature_dimensions: int | None = Field(
        description="Combined feature vector size, or null when unavailable."
    )
    message: str
