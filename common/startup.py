"""Self-calibration at startup (spec: Startup self-calibration). Nothing is measured by hand.

1. Survey pose: the highest pose the planner says is reachable, looking at the food zone.
2. Lens: photos at the survey pose, after stepping 3 cm along the arm's reach and down, and after a
   small shoulder pan. How the table moved between them fixes the focal length and any image
   mirroring (geometry.fit_lens). The arm has no sideways wrist, so it can only keep the gripper's
   angle while moving in the vertical plane through the shoulder; the pan adds sideways parallax.
3. Face: photos toward the person's seat, the mouth located in each and triangulated.
"""

from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np

from common import poses
from common.camera_model import Frame, capture, nominal_lens
from common.ctx import Ctx
from common.geometry import Lens, choose_lens, triangulate
from common.motion import move_to, pan, reachable, slide, tool_xyz
from common.poses import Pose, Vec3

# Extra views as (metres along the arm's reach, metres up), each from the starting pose.
SURVEY_STEPS = ((0.03, 0.0), (0.0, -0.03))
FACE_STEPS = ((-0.03, 0.0), (0.0, -0.03))
PAN_STEP = 0.2  # radians of shoulder pan for one more view
FACE_STANDOFF = 0.09  # FACE_APPROACH sits this far back from the mouth, toward the arm
MAX_LENS_ERROR_PX = 3.0
MAX_MOUTH_RESIDUAL = 0.005

MouthFinder = Callable[[np.ndarray], tuple[float, float] | None]


@dataclass
class Calibration:
    survey: Pose
    lens: Lens
    lens_error_px: float  # median pixel error of the fit; nan when the nominal lens was kept
    mouth: Vec3 | None  # None until a face was found
    face_approach: Pose


async def find_survey(ctx: Ctx) -> Pose:
    """The best survey pose this arm can reach. Only asks the planner, so nothing moves."""
    for pose in poses.SURVEY_CANDIDATES:
        if await reachable(ctx, pose.xyz, pose.approach, pose.jaw_yaw) is not None:
            return pose
    raise RuntimeError("None of the survey poses in poses.SURVEY_CANDIDATES is reachable")


async def views(ctx: Ctx, start: Pose, steps: tuple[tuple[float, float], ...]) -> list[Frame]:
    """A frame at `start`, one after each (along-reach, up) step, and one after a shoulder pan.

    Steps that the arm can't make are skipped; at least one extra view is required.
    """
    if not await move_to(ctx, start):
        raise RuntimeError(f"Cannot reach {start}")
    frames = [await capture(ctx)]
    x, y, _ = await tool_xyz(ctx)
    reach = np.array([x, y]) / np.hypot(x, y)
    for along, up in steps:
        offset = (float(along * reach[0]), float(along * reach[1]), up)
        if await slide(ctx, offset):
            frames.append(await capture(ctx))
            await slide(ctx, tuple(-v for v in offset))
    if await pan(ctx, PAN_STEP):
        frames.append(await capture(ctx))
        await pan(ctx, -PAN_STEP)
    if len(frames) < 2:
        raise RuntimeError(f"Could not move for a second view from {start}")
    return frames


def track_features(first: np.ndarray, later: list[np.ndarray]) -> tuple[np.ndarray, list[np.ndarray]]:
    """Corners in `first` and where each reappears in every image of `later`, as (N, 2) (y, x) arrays.

    Drops points that fail a forward-backward check and points that barely move, which ride with
    the camera (the claw).
    """
    gray = cv2.cvtColor(first, cv2.COLOR_BGR2GRAY)
    corners = cv2.goodFeaturesToTrack(gray, maxCorners=500, qualityLevel=0.01, minDistance=7)
    if corners is None:
        return np.empty((0, 2)), [np.empty((0, 2)) for _ in later]
    keep = np.ones(len(corners), dtype=bool)
    tracked = []
    for image in later:
        other = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        forward, ok_forward, _ = cv2.calcOpticalFlowPyrLK(gray, other, corners, None, winSize=(21, 21), maxLevel=3)
        back, ok_back, _ = cv2.calcOpticalFlowPyrLK(other, gray, forward, None, winSize=(21, 21), maxLevel=3)
        round_trip = np.linalg.norm((back - corners).reshape(-1, 2), axis=1)
        moved = np.linalg.norm((forward - corners).reshape(-1, 2), axis=1)
        keep &= ok_forward.ravel().astype(bool) & ok_back.ravel().astype(bool) & (round_trip < 1.0) & (moved > 1.5)
        tracked.append(forward.reshape(-1, 2))
    points = corners.reshape(-1, 2)[keep][:, ::-1]
    return points, [p[keep][:, ::-1] for p in tracked]


def measure_lens(frames: list[Frame]) -> tuple[Lens, float]:
    """The lens the survey frames support (geometry.choose_lens); the nominal one if they can't say."""
    size = frames[0].image.shape[:2]
    points, later = track_features(frames[0].image, [f.image for f in frames[1:]])
    if len(points) >= 20:
        poses = [(f.position, f.rotation) for f in frames]
        lens, error = choose_lens(poses, points, later, size, nominal_lens(size))
        if error <= MAX_LENS_ERROR_PX:
            return lens, error
        print(f"startup: lens fit error {error:.1f} px is too high; keeping the nominal lens")
    else:
        print(f"startup: only {len(points)} trackable points; keeping the nominal lens")
    return nominal_lens(size), float("nan")


def face_approach_for(mouth: Vec3) -> Pose:
    """FACE_STANDOFF back from the mouth, horizontally toward the arm base, at mouth height."""
    toward_arm = -np.array(mouth[:2]) / np.hypot(*mouth[:2])
    x, y = np.array(mouth[:2]) + FACE_STANDOFF * toward_arm
    return Pose((float(x), float(y), mouth[2]))


async def find_mouth(ctx: Ctx, lens: Lens, find: MouthFinder) -> Vec3 | None:
    """Look toward the seat from a few positions and triangulate the mouth."""
    frames = await views(ctx, poses.FACE_APPROACH, FACE_STEPS)
    origins, directions = [], []
    for frame in frames:
        if (pixel := find(frame.image)) is not None:
            origins.append(frame.position)
            directions.append(frame.ray(pixel, lens))
    if len(origins) < 2:
        return None
    point, residual = triangulate(origins, directions)
    if residual > MAX_MOUTH_RESIDUAL:
        print(f"startup: mouth sightings disagree by {residual * 1000:.0f} mm")
        return None
    return tuple(float(v) for v in point)


async def calibrate(ctx: Ctx, find_mouth_pixel: MouthFinder | None = None) -> Calibration:
    """Run the whole self-calibration. Without a mouth finder the face step is skipped."""
    survey = await find_survey(ctx)
    lens, error = measure_lens(await views(ctx, survey, SURVEY_STEPS))
    mouth = await find_mouth(ctx, lens, find_mouth_pixel) if find_mouth_pixel else None
    approach = face_approach_for(mouth) if mouth is not None else poses.FACE_APPROACH
    if mouth is not None and await reachable(ctx, approach.xyz) is None:
        print(f"startup: {approach.xyz} in front of the face is out of reach; using the default")
        approach = poses.FACE_APPROACH
    await move_to(ctx, survey)
    return Calibration(survey=survey, lens=lens, lens_error_px=error, mouth=mouth, face_approach=approach)
