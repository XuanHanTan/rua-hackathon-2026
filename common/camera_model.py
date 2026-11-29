"""Joint angles to the wrist camera's pose, using the sim's MuJoCo arm model as a calculator.

The model and the camera mount are the ones sim/ renders with, so a pixel means the same thing in
the sim and (after startup calibration fixes the lens) on the real arm, whose mount RUA models too.
"""

import sys
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import mujoco
import numpy as np

from common.geometry import Lens, pixel_ray

if TYPE_CHECKING:
    from common.ctx import Ctx

SIM_DIRECTORY = Path(__file__).resolve().parents[1] / "sim"
JOINT_NAMES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")


@cache
def _model() -> tuple[mujoco.MjModel, mujoco.MjData, float]:
    sys.path.insert(0, str(SIM_DIRECTORY))
    import scene  # noqa: PLC0415  the sim's wrist camera mount
    import so101_model  # noqa: PLC0415  downloads the pinned arm model on first use

    pin = so101_model.So101MujocoModelPin.load()
    spec = mujoco.MjSpec.from_file(str(so101_model.prepare_so101_mujoco_model(pin)))
    spec.body(pin.camera_board_frame).add_camera(
        name="wrist",
        pos=scene.WRIST_CAMERA_POSITION,
        quat=scene.WRIST_CAMERA_QUATERNION,
        fovy=scene.WRIST_CAMERA_FIELD_OF_VIEW_DEGREES,
    )
    model = spec.compile()
    return model, mujoco.MjData(model), scene.WRIST_CAMERA_FIELD_OF_VIEW_DEGREES


def camera_pose(joints: list[float]) -> tuple[np.ndarray, np.ndarray]:
    """Camera position (3,) in metres and rotation (3, 3) whose columns are its axes in world."""
    model, data, _ = _model()
    for name, angle in zip(JOINT_NAMES, joints, strict=True):
        data.qpos[model.joint(name).qposadr[0]] = angle
    mujoco.mj_kinematics(model, data)
    mujoco.mj_camlight(model, data)
    camera = model.camera("wrist").id
    return data.cam_xpos[camera].copy(), data.cam_xmat[camera].reshape(3, 3).copy()


def nominal_lens(size: tuple[int, int]) -> Lens:
    """The modelled lens for an image of this (height, width). Startup calibration measures the real one."""
    _, _, fovy = _model()
    return Lens(focal_px=(size[0] / 2) / np.tan(np.radians(fovy / 2)), size=size, flip="none")


@dataclass
class Frame:
    """One wrist image and where the camera was when it was taken."""

    image: np.ndarray  # BGR, as OpenCV decodes it
    joints: list[float]
    position: np.ndarray
    rotation: np.ndarray

    def ray(self, pixel_yx: tuple[float, float], lens: Lens) -> np.ndarray:
        """World direction of the ray through this pixel."""
        return self.rotation @ pixel_ray(pixel_yx, lens)


async def capture(ctx: "Ctx", attempts: int = 3) -> Frame:
    """Settle, then take a wrist image whose joint angles didn't change while it was taken."""
    from common.motion import settle, wrist_jpeg  # noqa: PLC0415  motion imports ctx, which is heavy

    arm = ctx.station.arm(ctx.arm_name)
    for _ in range(attempts):
        await settle()
        before = (await arm.state()).measured_joints
        jpeg = await wrist_jpeg(ctx)
        after = (await arm.state()).measured_joints
        if max(abs(a - b) for a, b in zip(before, after, strict=True)) < 0.003:
            image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            position, rotation = camera_pose(after)
            return Frame(image, list(after), position, rotation)
    raise RuntimeError("The arm kept moving while capturing a wrist image")
