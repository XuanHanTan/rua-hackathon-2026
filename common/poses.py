"""Shared poses, speeds and heights. Sim defaults; startup calibration replaces them on the real arm.

Frame: metres, +X forward from the arm base, +Y left (the person's side), +Z up, table at Z = 0.
Measured reach in the sim: pointing straight down, the jaws reach only 6 to 8 cm above the table
in the food zone, and toward the person the arm can only point along a line out from its base.
"""

from dataclasses import dataclass

Vec3 = tuple[float, float, float]


@dataclass(frozen=True)
class Pose:
    xyz: Vec3
    # "down", "forward", a world direction (x, y, z), or None to let the solver choose.
    approach: str | Vec3 | None = None


HOME = Pose((0.14, 0.0, 0.20))
SURVEY = Pose((0.17, 0.0, 0.16), (1.0, 0.0, -1.0))  # wrist camera sees plate, bowl, cup and tongs
CARRY = Pose((0.15, 0.06, 0.18))
FACE_APPROACH = Pose((0.04, 0.155, 0.26))
# Where tools/try_part.py releases food when no face is involved.
AIR = Pose((0.15, 0.12, 0.18))

MOUTH_DEFAULT: Vec3 = (0.042, 0.248, 0.255)

FAST = 1.0  # rad/s, away from the face
SLOW = 0.25  # rad/s, within NEAR_FACE_RADIUS of the face
NEAR_FACE_RADIUS = 0.25
NEAR_FACE_STEP = 0.02
BITE_STANDOFF = 0.045
SAFETY_BOX = 0.08
SETTLE_SECONDS = 0.3

HOVER_ABOVE = 0.04  # above the food's top, within the arm's top-down reach

PLATE_TOP = 0.012
CUP_RIM = 0.035
BOWL_RIM = 0.025
# Fallback height of each food kind's centre when it can't be measured.
DEFAULT_HEIGHT = {"fruit": 0.021, "fry": 0.037, "chip": 0.008}
