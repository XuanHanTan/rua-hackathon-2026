"""Self-calibration at startup (spec: Startup self-calibration). Nothing is measured by hand."""

from dataclasses import dataclass

from common.ctx import Ctx
from common.poses import Pose, Vec3


@dataclass
class Calibration:
    survey: Pose
    focal_px: float
    flip: str  # how the image is rotated or mirrored relative to the camera model
    mouth: Vec3 | None  # the face found at startup; None until someone sits down


async def calibrate(ctx: Ctx) -> Calibration:
    raise NotImplementedError("common.startup.calibrate")
