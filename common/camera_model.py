"""Joint angles to the wrist camera's pose, using the sim's MuJoCo arm model as a calculator."""

import numpy as np


def camera_pose(joints: list[float]) -> tuple[np.ndarray, np.ndarray]:
    """Camera position (3,) in metres and rotation (3, 3) camera-to-world for these joint angles."""
    raise NotImplementedError("common.camera_model.camera_pose")
