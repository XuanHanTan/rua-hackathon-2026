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
    # Jaw yaw in radians (it also rolls the wrist image); None lets motion.reachable pick one.
    jaw_yaw: float | None = None


# Reachable on the venue arm, whose wrist_flex stops at +76 degrees and elbow at +91 (its rest pose),
# so nothing folds in closer than about 18 cm from the base. The sim takes the same joint travel.
HOME = Pose((0.18, 0.0, 0.20))
# Survey poses, best first: the wrist camera sees the whole chip bowl with nothing under the claw, and
# the scan's 3 cm steps along the reach and down stay reachable. Found with the camera model and the
# venue arm's planner; startup takes the first the planner can reach.
SURVEY_CANDIDATES = (
    Pose((0.20, 0.0, 0.20), (1.0, 0.0, -0.5), 0.79),
    Pose((0.22, 0.0, 0.20), (1.0, 0.0, -0.5), 0.79),
)
SURVEY = SURVEY_CANDIDATES[0]
CARRY = Pose((0.18, 0.06, 0.18))
# Pointing toward the seat on the arm's left, tilted up a little, so the wrist camera sees a seated face;
# found on the venue arm (the solver's own angle looked at the person's chest).
FACE_APPROACH = Pose((0.04, 0.155, 0.28), (0.0, 1.0, 0.3))
# Where tools/try_part.py releases food when no face is involved.
AIR = Pose((0.15, 0.12, 0.18))

MOUTH_DEFAULT: Vec3 = (0.05, 0.247, 0.255)

FAST = 1.0  # rad/s, away from the face
SLOW = 0.25  # rad/s, within NEAR_FACE_RADIUS of the face
NEAR_FACE_RADIUS = 0.25
NEAR_FACE_STEP = 0.02
BITE_STANDOFF = 0.045
SAFETY_BOX = 0.08
SETTLE_SECONDS = 0.3
REST_HEIGHT = 0.05  # jaws lower than this after enabling means the arm is still in its rest pose

# The venue table is 5 cm below RUA's Z = 0 in the arm's model: the base stands on 2 cm blocks, and the
# jaws still stopped about 3 cm above the food (real/start.sh moves the table guard down to match).
# Food on the table sits from here up.
TABLE_Z = -0.05

HOVER_ABOVE = 0.04  # above the food's top, within the arm's top-down reach

PLATE_TOP = 0.012
CUP_RIM = 0.035
BOWL_RIM = 0.025
# Fallback height of each kind's top when the scan can't measure it.
DEFAULT_HEIGHT = {"fruit": 0.030, "fry": 0.069, "chip": 0.025, "tongs": 0.026}
