"""The spoon taped to the outside of the fixed finger, in the arm model's gripper_link frame.

The handle lies against the fixed finger's outer face, tilted MOUNT.angle_deg toward the fingers, eating
side facing them, the bowl starting MOUNT.overhang past the fingertip. A block of MOUNT.standoff between
finger and handle pushes the spoon outward. Shared by the sim (to draw it) and skills/rice.py (to aim it).
Same geometry as tools/spoon_lab.py, which picks the mount values.
"""

from dataclasses import dataclass

import mujoco
import numpy as np

BOWL_HALF_LENGTH = 0.028
BOWL_HALF_WIDTH = 0.019
BOWL_DEPTH = 0.010
HANDLE_LENGTH = 0.10
HALF_THICKNESS = 0.0015
FINGERTIP_Z = -0.105  # the fixed finger's tip, along the jaw's pointing line (gripper_link frame)
FINGER_OUTER = ((-0.035, -0.035), (-0.045, -0.035), (-0.055, -0.033), (-0.065, -0.032), (-0.075, -0.028),
                (-0.085, -0.024), (-0.095, -0.018), (-0.105, -0.012))  # (z, outer x) of the fixed finger
GRIPPER_BODY = "gripper_link"


@dataclass(frozen=True)
class Mount:
    angle_deg: float = 25.0  # spoon tilted toward the fingers, from the jaw's pointing line
    overhang: float = 0.015  # where the bowl starts, past the fingertip
    standoff: float = 0.03  # block between the finger and the handle


# The mount on the real arm. Update from tools/spoon_lab.py's winner.
MOUNT = Mount()


@dataclass(frozen=True)
class SpoonFrame:
    centre: np.ndarray  # middle of the bowl's rim
    along: np.ndarray  # toward the tip
    across: np.ndarray
    normal: np.ndarray  # out of the eating side
    spacer: float  # block thickness under the handle's back end


def spoon_frame(mount: Mount = MOUNT) -> SpoonFrame:
    beta = np.radians(mount.angle_deg)
    along = np.array([np.sin(beta), 0.0, -np.cos(beta)])
    normal = np.array([np.cos(beta), 0.0, np.sin(beta)])
    across = np.cross(normal, along)
    tan = np.tan(beta)
    x0 = min(x - HALF_THICKNESS - (FINGERTIP_Z - z) * tan for z, x in FINGER_OUTER) - mount.standoff

    def line_x(z: float) -> float:
        return x0 + (FINGERTIP_Z - z) * tan

    spacer = (FINGER_OUTER[1][1] - HALF_THICKNESS) - line_x(FINGER_OUTER[1][0])
    neck_z = FINGERTIP_Z - mount.overhang * np.cos(beta)
    neck = np.array([line_x(neck_z), 0.0, neck_z])
    return SpoonFrame(neck + BOWL_HALF_LENGTH * along, along, across, normal, float(spacer))


def _quat(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.column_stack([x, y, z]).flatten())
    return q


def add_spoon(body: mujoco.MjsBody, mount: Mount = MOUNT, prefix: str = "") -> None:
    """Add the spoon's collision geoms (and the drawn-only block) to the gripper_link body of an MjSpec."""
    f = spoon_frame(mount)
    look = dict(rgba=[0.96, 0.96, 0.93, 1], friction=[0.8, 0.01, 0.001], condim=3, density=900)
    neck = f.centre - BOWL_HALF_LENGTH * f.along
    for z, x in FINGER_OUTER:
        t = (z - neck[2]) / f.along[2]
        point = neck + t * f.along
        gap = x - (point[0] + HALF_THICKNESS)
        if t < 0 and gap > 0.001 and -t < HANDLE_LENGTH:
            body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[gap / 2, 0.009, 0.005],
                          pos=[point[0] + HALF_THICKNESS + gap / 2, 0, z], rgba=[0.93, 0.55, 0.2, 1],
                          contype=0, conaffinity=0, group=1)
    axes = _quat(f.along, f.across, f.normal)
    body.add_geom(name=f"{prefix}spoon_handle", type=mujoco.mjtGeom.mjGEOM_BOX,
                  size=[HANDLE_LENGTH / 2, 0.006, HALF_THICKNESS], pos=neck - (HANDLE_LENGTH / 2) * f.along,
                  quat=axes, **look)
    bottom = 0.55
    body.add_geom(name=f"{prefix}spoon_bottom", type=mujoco.mjtGeom.mjGEOM_BOX,
                  size=[BOWL_HALF_LENGTH * bottom, BOWL_HALF_WIDTH * bottom, 0.0006],
                  pos=f.centre - BOWL_DEPTH * f.normal, quat=axes, **look)
    panels = 16
    for k in range(panels):
        a0, a1 = 2 * np.pi * k / panels, 2 * np.pi * (k + 1) / panels
        am = (a0 + a1) / 2

        def rim(a: float, s: float) -> np.ndarray:
            return f.centre + s * (BOWL_HALF_LENGTH * np.cos(a) * f.along + BOWL_HALF_WIDTH * np.sin(a) * f.across)

        low = rim(am, bottom) - BOWL_DEPTH * f.normal
        high = rim(am, 1.0)
        tangent = rim(a1, 1.0) - rim(a0, 1.0)
        width = np.linalg.norm(tangent) * 0.7
        tangent /= np.linalg.norm(tangent)
        up = high - low
        up -= (up @ tangent) * tangent
        length = np.linalg.norm(up)
        up /= length
        body.add_geom(name=f"{prefix}spoon_wall_{k}", type=mujoco.mjtGeom.mjGEOM_BOX,
                      size=[width, length / 2 + 0.0008, 0.0006], pos=(low + high) / 2,
                      quat=_quat(tangent, up, np.cross(tangent, up)), **look)
