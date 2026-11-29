"""Pixels to metres.

Camera frame follows MuJoCo: x is image right, y is image up, and the camera looks along -z.
A camera pose is (position (3,), rotation (3, 3)) whose columns are those axes in world coordinates.
Pixels are (y, x) in the image as delivered. `Lens.flip` says how that image is mirrored relative to
the camera model; the four flips keep the image's shape (a 90-degree rotation would not).
"""

from dataclasses import dataclass

import numpy as np

from common.poses import Vec3

EYE_GAP_METRES = 0.063
FLIPS = ("none", "mirror_x", "mirror_y", "rot180")


@dataclass(frozen=True)
class Lens:
    focal_px: float
    size: tuple[int, int]  # (height, width) of the delivered image
    flip: str = "none"


def _flip(y, x, size: tuple[int, int], flip: str):
    """Model pixel to delivered pixel. Each flip is its own inverse."""
    height, width = size
    if flip in ("mirror_x", "rot180"):
        x = width - x
    if flip in ("mirror_y", "rot180"):
        y = height - y
    return y, x


def pixel_ray(pixel_yx: tuple[float, float], lens: Lens) -> np.ndarray:
    """Unit direction, in camera coordinates, of the ray through this delivered pixel."""
    y, x = _flip(float(pixel_yx[0]), float(pixel_yx[1]), lens.size, lens.flip)
    height, width = lens.size
    direction = np.array([(x - width / 2) / lens.focal_px, -(y - height / 2) / lens.focal_px, -1.0])
    return direction / np.linalg.norm(direction)


def project(point, cam_pos: np.ndarray, cam_rot: np.ndarray, lens: Lens) -> tuple[float, float] | None:
    """The delivered pixel (y, x) where a world point appears, or None if it is behind the camera."""
    local = cam_rot.T @ (np.asarray(point, dtype=float) - cam_pos)
    if local[2] >= 0:
        return None
    height, width = lens.size
    x = width / 2 + lens.focal_px * local[0] / -local[2]
    y = height / 2 - lens.focal_px * local[1] / -local[2]
    return _flip(y, x, lens.size, lens.flip)


def ray_to_height(origin, direction, height: float) -> Vec3 | None:
    """Where a world-frame ray meets the plane Z = height, or None if it never does."""
    origin = np.asarray(origin, dtype=float)
    direction = np.asarray(direction, dtype=float)
    if abs(direction[2]) < 1e-9:
        return None
    distance = (height - origin[2]) / direction[2]
    if distance <= 0:
        return None
    return tuple(float(v) for v in origin + distance * direction)


def triangulate(origins, directions) -> tuple[np.ndarray, float]:
    """The point closest to every ray, and the RMS distance from it to the rays."""
    lhs = np.zeros((3, 3))
    rhs = np.zeros(3)
    units = [np.asarray(d, dtype=float) / np.linalg.norm(d) for d in directions]
    for origin, unit in zip(origins, units, strict=True):
        across = np.eye(3) - np.outer(unit, unit)
        lhs += across
        rhs += across @ np.asarray(origin, dtype=float)
    point = np.linalg.solve(lhs, rhs)
    distances = [
        np.linalg.norm((np.eye(3) - np.outer(unit, unit)) @ (point - np.asarray(origin, dtype=float)))
        for origin, unit in zip(origins, units, strict=True)
    ]
    return point, float(np.sqrt(np.mean(np.square(distances))))


def face_distance(eye_gap_px: float, focal_px: float) -> float:
    """Distance to a face in metres from the pixel gap between its eyes."""
    return EYE_GAP_METRES * focal_px / eye_gap_px


def _reprojection_error(focal, flip, poses, pixels, size) -> float:
    """Median pixel error after triangulating every point from all views and projecting it back.

    A wrong focal length or flip makes the views disagree about where each point is.
    """
    height, width = size
    origins = np.stack([position for position, _ in poses])
    directions = []
    for (_, rotation), seen in zip(poses, pixels, strict=True):
        y, x = _flip(seen[:, 0], seen[:, 1], size, flip)
        local = np.column_stack([(x - width / 2) / focal, -(y - height / 2) / focal, -np.ones(len(x))])
        world = local @ rotation.T
        directions.append(world / np.linalg.norm(world, axis=1, keepdims=True))
    directions = np.stack(directions)  # (views, points, 3)
    across = np.eye(3) - directions[..., :, None] * directions[..., None, :]
    points = np.linalg.solve(across.sum(axis=0), np.einsum("vnij,vj->ni", across, origins)[..., None])[..., 0]
    errors = []
    for (position, rotation), seen in zip(poses, pixels, strict=True):
        in_camera = (points - position) @ rotation
        depth = -in_camera[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            px = width / 2 + focal * in_camera[:, 0] / depth
            py = height / 2 - focal * in_camera[:, 1] / depth
        py, px = _flip(py, px, size, flip)
        errors.append(np.where(depth > 0, np.hypot(py - seen[:, 0], px - seen[:, 1]), np.nan))
    errors = np.concatenate(errors)
    return float(np.nanmedian(errors)) if np.isfinite(errors).any() else np.inf


def fit_lens(
    poses: list[tuple[np.ndarray, np.ndarray]],
    first: np.ndarray,
    later: list[np.ndarray],
    size: tuple[int, int],
) -> tuple[Lens, float]:
    """Find the focal length and flip under which every point triangulates consistently.

    poses[0] took `first` (N, 2) pixels; poses[k + 1] saw the same points at later[k] (N, 2).
    Assumes nothing about where the points are, but needs one view that rotates the camera
    (a pure slide can't tell a long lens from a far scene). Returns the lens and its median error.
    """
    pixels = [np.asarray(first, dtype=float)] + [np.asarray(points, dtype=float) for points in later]
    best = (np.inf, 0.0, "none")
    for flip in FLIPS:
        for focal in np.arange(150.0, 1500.0, 4.0):
            error = _reprojection_error(focal, flip, poses, pixels, size)
            if error < best[0]:
                best = (error, focal, flip)
    _, coarse, flip = best
    for focal in np.arange(coarse - 4.0, coarse + 4.0, 0.1):
        error = _reprojection_error(focal, flip, poses, pixels, size)
        if error < best[0]:
            best = (error, focal, flip)
    error, focal, flip = best
    return Lens(float(focal), size, flip), float(error)


# The modelled focal length stands unless the best fit explains the views clearly better.
MODEL_ERROR_SLACK = 1.15


def choose_lens(
    poses: list[tuple[np.ndarray, np.ndarray]],
    first: np.ndarray,
    later: list[np.ndarray],
    size: tuple[int, int],
    modelled: Lens,
) -> tuple[Lens, float]:
    """The modelled lens (with the fitted flip) when it explains the views nearly as well as the best
    fit; otherwise the fit. Small moves only loosely fix the focal length, so the model is the better
    estimate unless the camera really differs from it. Returns the lens and its median pixel error."""
    fitted, best_error = fit_lens(poses, first, later, size)
    pixels = [np.asarray(first, dtype=float)] + [np.asarray(points, dtype=float) for points in later]
    model_error = _reprojection_error(modelled.focal_px, fitted.flip, poses, pixels, size)
    if model_error <= best_error * MODEL_ERROR_SLACK:
        return Lens(modelled.focal_px, size, fitted.flip), model_error
    return fitted, best_error
