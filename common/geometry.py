"""Pixels to metres: a pixel's ray from the camera, where it meets a known height, face distance."""

import numpy as np

from common.poses import Vec3

EYE_GAP_METRES = 0.063


def pixel_ray(pixel_yx: tuple[float, float], image_size: tuple[int, int], focal_px: float, flip: str) -> np.ndarray:
    """Unit direction in camera coordinates through this pixel. flip is from startup calibration."""
    raise NotImplementedError("common.geometry.pixel_ray")


def ray_to_height(origin: np.ndarray, direction: np.ndarray, height: float) -> Vec3:
    """Where a world-frame ray from origin meets the plane Z = height."""
    raise NotImplementedError("common.geometry.ray_to_height")


def face_distance(eye_gap_px: float, focal_px: float) -> float:
    """Distance to a face in metres from the pixel gap between its eyes."""
    raise NotImplementedError("common.geometry.face_distance")
