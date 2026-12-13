"""Geometric normalization used by saved landmark experiment pipelines."""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class HandLandmarkNormalizer(BaseEstimator, TransformerMixin):
    """Canonicalize hand pose while retaining orientation and handedness cues."""

    def fit(self, X, _y=None):
        array = np.asarray(X)
        if array.ndim != 2 or array.shape[1] != 64:
            raise ValueError("Expected 63 landmark values followed by a handedness flag.")
        return self

    def transform(self, X):
        array = np.asarray(X, dtype=np.float32)
        if array.ndim != 2 or array.shape[1] != 64:
            raise ValueError("Expected 63 landmark values followed by a handedness flag.")

        points = array[:, :63].reshape(-1, 21, 3).copy()
        is_left = array[:, 63] > 0.5
        points -= points[:, :1, :]
        points[is_left, :, 0] *= -1.0

        axis = points[:, 9, :2]
        scale = np.linalg.norm(axis, axis=1)
        if np.any(scale < 1e-6):
            raise ValueError("Cannot normalize hand landmarks with a zero palm scale.")
        angle = np.arctan2(axis[:, 1], axis[:, 0])
        rotation = (-np.pi / 2.0) - angle
        cosine = np.cos(rotation)
        sine = np.sin(rotation)

        x = points[:, :, 0].copy()
        y = points[:, :, 1].copy()
        points[:, :, 0] = x * cosine[:, None] - y * sine[:, None]
        points[:, :, 1] = x * sine[:, None] + y * cosine[:, None]
        points /= scale[:, None, None]

        retained_orientation = np.column_stack((np.sin(angle), np.cos(angle)))
        return np.concatenate(
            (points.reshape(len(points), -1), retained_orientation, is_left[:, None]),
            axis=1,
        ).astype(np.float32, copy=False)


class FaceLandmarkNormalizer(BaseEstimator, TransformerMixin):
    """Align face landmarks to the eye line while preserving roll information."""

    def __init__(self, include_blendshapes=False):
        self.include_blendshapes = include_blendshapes

    def fit(self, X, _y=None):
        array = np.asarray(X)
        expected = 1486 if self.include_blendshapes else 1434
        if array.ndim != 2 or array.shape[1] != expected:
            raise ValueError(f"Expected {expected} face feature values.")
        return self

    def transform(self, X):
        array = np.asarray(X, dtype=np.float32)
        landmark_width = 1434
        expected = 1486 if self.include_blendshapes else landmark_width
        if array.ndim != 2 or array.shape[1] != expected:
            raise ValueError(f"Expected {expected} face feature values.")

        points = array[:, :landmark_width].reshape(-1, 478, 3).copy()
        left_eye = points[:, 33, :]
        right_eye = points[:, 263, :]
        eye_vector = right_eye[:, :2] - left_eye[:, :2]
        scale = np.linalg.norm(eye_vector, axis=1)
        if np.any(scale < 1e-6):
            raise ValueError("Cannot normalize face landmarks with a zero eye distance.")

        center = (left_eye + right_eye) / 2.0
        points -= center[:, None, :]
        angle = np.arctan2(eye_vector[:, 1], eye_vector[:, 0])
        cosine = np.cos(angle)
        sine = np.sin(angle)
        x = points[:, :, 0].copy()
        y = points[:, :, 1].copy()
        points[:, :, 0] = x * cosine[:, None] + y * sine[:, None]
        points[:, :, 1] = -x * sine[:, None] + y * cosine[:, None]
        points /= scale[:, None, None]

        pieces = [
            points.reshape(len(points), -1),
            np.column_stack((np.sin(angle), np.cos(angle))),
        ]
        if self.include_blendshapes:
            pieces.append(array[:, landmark_width:])
        return np.concatenate(pieces, axis=1).astype(np.float32, copy=False)
