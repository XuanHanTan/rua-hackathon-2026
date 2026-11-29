"""The mouth's XYZ from the wrist camera (eye gap gives distance). In the sim, use sim.truth.face_xyz()."""

from __future__ import annotations

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision
import numpy as np

from common.camera_model import Frame, capture, nominal_lens
from common.ctx import Ctx
from common.geometry import EYE_GAP_METRES, Lens
from common.poses import Vec3
from face.mouth import resolve_face_landmarker_model

_UPPER_INNER_LIP_IDX = 13
_LOWER_INNER_LIP_IDX = 14
_LEFT_IRIS_IDX = 468
_RIGHT_IRIS_IDX = 473
_LEFT_EYE_OUTER_IDX = 33
_RIGHT_EYE_OUTER_IDX = 263
_OUTER_EYE_SPAN_METRES = 0.088


def _lens_from_ctx(ctx: Ctx, image_shape: tuple[int, ...]) -> Lens:
    size = (int(image_shape[0]), int(image_shape[1]))
    if ctx.scene is not None and ctx.scene.survey:
        survey = ctx.scene.survey
        if "focal_px" in survey:
            return Lens(
                focal_px=float(survey["focal_px"]),
                size=size,
                flip=str(survey.get("image_flip", "none")),
            )
    return nominal_lens(size)


def estimate_mouth_from_frame(
    frame: Frame,
    lens: Lens,
    border_pad_frac: float = 0.15,
) -> Vec3 | None:
    """Detect mouth in `frame.image` and return world [x, y, z] in metres, or None."""
    h, w = frame.image.shape[:2]
    rgb = cv2.cvtColor(frame.image, cv2.COLOR_BGR2RGB)
    pad_y = int(round(h * border_pad_frac))
    pad_x = int(round(w * border_pad_frac))
    if pad_x > 0 or pad_y > 0:
        rgb = cv2.copyMakeBorder(rgb, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=(128, 128, 128))
    ph, pw = rgb.shape[:2]

    model = resolve_face_landmarker_model()
    options = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model)),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=0.2,
        min_face_presence_confidence=0.2,
    )
    with vision.FaceLandmarker.create_from_options(options) as landmarker:
        result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))

    if not result.face_landmarks:
        return None

    face = result.face_landmarks[0]
    landmarks_px = np.array([[lm.x * pw - pad_x, lm.y * ph - pad_y] for lm in face], dtype=np.float64)

    upper = landmarks_px[_UPPER_INNER_LIP_IDX]
    lower = landmarks_px[_LOWER_INNER_LIP_IDX]
    mouth_x = float((upper[0] + lower[0]) * 0.5)
    mouth_y = float((upper[1] + lower[1]) * 0.5)

    if len(landmarks_px) > _RIGHT_IRIS_IDX:
        eye_gap_px = float(np.linalg.norm(landmarks_px[_RIGHT_IRIS_IDX] - landmarks_px[_LEFT_IRIS_IDX]))
        baseline_m = EYE_GAP_METRES
    else:
        eye_gap_px = float(np.linalg.norm(landmarks_px[_RIGHT_EYE_OUTER_IDX] - landmarks_px[_LEFT_EYE_OUTER_IDX]))
        baseline_m = _OUTER_EYE_SPAN_METRES

    if eye_gap_px < 4.0:
        return None

    distance_m = lens.focal_px * baseline_m / eye_gap_px
    ray_world = frame.ray((mouth_y, mouth_x), lens)
    xyz = frame.position + distance_m * ray_world
    return (float(xyz[0]), float(xyz[1]), float(xyz[2]))


async def face_xyz(ctx: Ctx) -> Vec3 | None:
    """Capture a settled wrist frame and return the mouth XYZ in base frame, or None."""
    if ctx.camera == "sim_wrist":
        try:
            from sim import truth

            return truth.face_xyz()
        except Exception:
            pass

    frame = await capture(ctx)
    lens = _lens_from_ctx(ctx, frame.image.shape)
    return estimate_mouth_from_frame(frame, lens)
