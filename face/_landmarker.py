"""Shared MediaPipe FaceLandmarker loader for `face/mouth.py` and `face/locate.py`."""

import urllib.request
from functools import cache
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)
MODEL_PATH = Path.home() / ".cache" / "mediapipe" / "face_landmarker.task"


def ensure_model() -> Path:
    if not MODEL_PATH.is_file():
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        # Download beside it and rename, so an interrupted download never leaves a truncated model
        # that every later run would trust.
        partial = MODEL_PATH.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URL, partial)
        partial.replace(MODEL_PATH)
    return MODEL_PATH


@cache
def landmarker() -> vision.FaceLandmarker:
    """Return a cached FaceLandmarker instance."""
    options = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(ensure_model())),
        num_faces=1,
        min_face_detection_confidence=0.4,
        min_face_presence_confidence=0.4,
        min_tracking_confidence=0.4,
    )
    return vision.FaceLandmarker.create_from_options(options)


def detect_landmarks(bgr_image: np.ndarray):
    """Run FaceLandmarker on a BGR image and return the first face's normalized landmarks, or None."""
    rgb = np.ascontiguousarray(cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB))
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker().detect(mp_image)
    if not result.face_landmarks:
        return None
    return result.face_landmarks[0]

