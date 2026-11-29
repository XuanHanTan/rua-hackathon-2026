"""The mouth's XYZ from the wrist camera (eye gap gives distance). In the sim, use sim.truth.face_xyz()."""

import math

import cv2
import numpy as np

from common.camera_model import capture, nominal_lens
from common.ctx import Ctx
from common.geometry import Lens, face_distance
from common.poses import Vec3
from face._landmarker import detect_landmarks

# MediaPipe Face Landmarker indices: eye corners and inner lips.
_RIGHT_EYE = (33, 133)
_LEFT_EYE = (362, 263)
_UPPER_LIP = 13
_LOWER_LIP = 14


def _eye_and_mouth_pixels(image: np.ndarray) -> tuple[float, float, float] | None:
    """Return (mouth_y, mouth_x, eye_gap_px) in `image`, trying upright and 90-degree rotations."""
    h, w = image.shape[:2]
    rotations = (
        (None, lambda y, x: (y, x)),
        (cv2.ROTATE_90_CLOCKWISE, lambda y, x: (h - 1 - x, y)),
        (cv2.ROTATE_180, lambda y, x: (h - 1 - y, w - 1 - x)),
        (cv2.ROTATE_90_COUNTERCLOCKWISE, lambda y, x: (x, w - 1 - y)),
    )
    for rot_code, map_back in rotations:
        candidate = image if rot_code is None else cv2.rotate(image, rot_code)
        landmarks = detect_landmarks(candidate)
        if landmarks is None:
            continue
        ch, cw = candidate.shape[:2]
        rx = 0.5 * (landmarks[_RIGHT_EYE[0]].x + landmarks[_RIGHT_EYE[1]].x) * cw
        ry = 0.5 * (landmarks[_RIGHT_EYE[0]].y + landmarks[_RIGHT_EYE[1]].y) * ch
        lx = 0.5 * (landmarks[_LEFT_EYE[0]].x + landmarks[_LEFT_EYE[1]].x) * cw
        ly = 0.5 * (landmarks[_LEFT_EYE[0]].y + landmarks[_LEFT_EYE[1]].y) * ch
        eye_gap_px = math.hypot(lx - rx, ly - ry)
        if eye_gap_px < 5.0:
            continue
        mx = 0.5 * (landmarks[_UPPER_LIP].x + landmarks[_LOWER_LIP].x) * cw
        my = 0.5 * (landmarks[_UPPER_LIP].y + landmarks[_LOWER_LIP].y) * ch
        orig_y, orig_x = map_back(my, mx)
        return orig_y, orig_x, eye_gap_px
    return None


def find_mouth_pixel(image: np.ndarray) -> tuple[float, float] | None:
    """Mouth pixel (y, x) for `common.startup.calibrate`, or None if no face is visible."""
    found = _eye_and_mouth_pixels(image)
    return (found[0], found[1]) if found is not None else None


def _lens_from_ctx(ctx: Ctx, size: tuple[int, int]) -> Lens:
    if ctx.scene is not None and "focal_px" in ctx.scene.survey:
        return Lens(
            focal_px=float(ctx.scene.survey["focal_px"]),
            size=size,
            flip=str(ctx.scene.survey.get("flip", "none")),
        )
    if ctx.camera != "sim_wrist":
        # Uncalibrated USB HD webcam (~60 deg horizontal FOV -> focal_px ~ 0.75 * width).
        return Lens(focal_px=0.75 * size[1], size=size, flip="none")
    return nominal_lens(size)


async def face_xyz(ctx: Ctx) -> Vec3 | None:
    """Locate the mouth in 3D (metres, arm base frame) from the wrist camera, or None if not found."""
    if ctx.camera == "sim_wrist":
        from sim import truth  # noqa: PLC0415

        return truth.face_xyz()

    frame = await capture(ctx)
    found = _eye_and_mouth_pixels(frame.image)
    if found is None:
        return None
    mouth_y, mouth_x, eye_gap_px = found
    lens = _lens_from_ctx(ctx, frame.image.shape[:2])
    distance = face_distance(eye_gap_px, lens.focal_px)
    ray = frame.ray((mouth_y, mouth_x), lens)
    point = frame.position + distance * ray
    return tuple(float(v) for v in point)
