"""A Dorito from the bowl with the bare gripper; release opens the jaws; stow has nothing to put away.

A chip lying flat can't be pinched, so pick goes for a chip that leans and pinches it across its face
6 to 11 mm below its top (as deep as the heap allows), not by the tip: there the chip is 1.5 to 2 cm
wide, so the fingers' 2.4 cm pads hold a strip of it. Pointing straight down, the fixed finger sits
on the side the chip's upper face looks toward, and the moving finger swings in from under the raised
part and presses the chip against it.

The jaws are commanded fully shut and stall on the chip, so the squeeze is the station's
[gripper] force_fraction: tune that on the real arm so a Dorito holds without cracking. Jaws that
stall far wider than a chip have hit something solid (the heap, the bowl wall), so the next try goes
shallower, then on to the next chip.

On the real arm, food.xyz comes from the scan (Gemini on the survey photo), which is only roughly
right. pick then looks, moves closer and looks again: in each wrist photo Gemini marks the leaning
chips by their raised edge and middle, and the same chip's marks are triangulated across the looks,
which gives its top, lean and facing without an exact camera model. Each look is closer than the
last, so camera errors shrink as the jaws arrive. If no chip is found, the facing is guessed:
toward the arm base first, then to either side.

In the sim, chips and their tilt come from sim.truth instead, unless CHIPS_USE_GEMINI=1.

Contract (spec: Code layout and contracts): pick starts at HOVER above the food with the gripper open
and ends at CARRY holding it, or back at SURVEY returning False. Import only from common/.
"""

import math
import os
from dataclasses import dataclass

import cv2
import numpy as np

from common import gemini, jev
from common.camera_model import capture, nominal_lens
from common.geometry import Lens, project, ray_to_height, triangulate
from common.ctx import Ctx
from hebbian_rua.client.contract.station_api import QuaternionOrientation

from common.motion import _exact, gripper, move_to, reachable, wrist_jpeg
from common.poses import CARRY, FAST, SLOW, SURVEY, TABLE_Z, Pose, Vec3
from common.scene_map import Food


# Fingertip gap along the closing line against the gripper opening fraction, from the arm model's
# finger meshes with the venue arm's jaw travel: nearly linear over the small openings used to grip.
TIP_GAP_AT_CLOSED = -0.0003  # the tips just meet when fully shut
TIP_GAP_PER_OPENING = 0.163  # metres of gap per unit of opening fraction (-0.124 to 1.948 rad travel)
GRIP_OPENING = 0.0  # fully shut: the jaws stall on the chip at the station's force cap
BLOCKED_GAP = 0.01  # jaws that stop with a gap wider than this are on something solid, not a chip

FIXED_FINGER_FACE = 0.005  # the fixed finger's inner face, along the tool's +X from the tool point
FINGER_CLEARANCE = 0.003  # gap left between the fixed finger and the chip's upper face on the way down
MIN_TILT = math.radians(20)  # flatter chips can't be pinched from above
MAX_LEAN = math.radians(80)  # a steeper measured lean is treated as this
MIN_ACROSS = math.sin(MIN_TILT)  # the closing line keeps at least this much of the face normal
# Approach tilts to try, from straight down; negative leans back toward the base.
APPROACH_TILTS = tuple(math.radians(t) for t in (0, 15, 30, 45, 60, -15, -30))
BACK_OFF = 0.03  # the grip is approached from this far back along the approach
# The scoop: in low along the reach, the fixed finger sliding under a chip's overhanging edge.
# Approach tilts from straight down, best first: hand-guided grasps on real Doritos (data/grasps/) came
# in at 24 to 32 degrees.
SCOOP_TILTS = tuple(math.radians(t) for t in (26, 20, 32, 40, 50))
SCOOP_ROLLS = tuple(math.radians(t) for t in range(-90, 91, 15))  # jaw turns off the arm's plane to try
TURN_THRESHOLD = math.radians(15)  # turn the wrist when the food lies further than this from square
SCOOP_CLEARANCE = 0.002  # the fixed finger's face passes this far under the edge
SCOOP_DEPTH = 0.012  # the fingertips go this far past the edge
SCOOP_BACK_OFF = 0.04  # the scoop starts this far back along its approach
SCOOP_OPENING = 0.30  # the moving finger clears the chip on the way in
SCOOP_EDGE_HEIGHT = TABLE_Z - 0.01  # watched on the venue arm: 3 cm lower than "2 cm above the table" reaches the food
ALIGN_STEPS = 8  # looks at the scoop's start before going in
MAX_NUDGE = 0.02  # largest correction per look, in metres
NUDGE_GAIN = 0.7  # move this share of the measured offset, so the aim converges without overshooting
MAX_GEMINI_NUDGE = 0.03  # largest sideways move Gemini's own estimate may ask for per look
CATCH_EXTRA = 0.02  # once Gemini says it will catch, the fingers go this much further in
SCOOP_FORWARD = 0.0  # the first aim is this far beyond the food's point along the reach
PILE_RADIUS = 0.10  # chips this close to the food's point, in XY, are in its bowl (about 10 cm across)
DISTANCE_PENALTY = 0.3  # metres of height a chip loses per metre it lies from the food's point
ASSUMED_TILT = math.radians(45)  # real arm: the lean assumed when nothing measured it
HELD_RISE = 0.03  # sim: a chip whose top rose this much is in the jaws

# Fingertips this far below the chip's top, deepest first: deeper holds a wider strip of chip; when the
# moving finger lands on what the chip leans on, the next depth is shallower.
GRIP_DEPTHS = (0.011, 0.008, 0.006)
PINCH_OPENING = 0.26  # about 4 cm between the fingertips on the way down
RELEASE_OPENING = 0.26
TOP_DOWN_CEILING = 0.06  # pointing down, the jaws can't reach much higher than this over the bowl
LOOK_MIN = 0.015  # the close-up looks down from at least this far above the scanned chip
LOOK_HEIGHT = 0.10  # where the first look goes when looking straight down is out of reach
LOOK_BACK_OFFS = (0.07, 0.04)  # later looks: from this far back along the chosen approach
SAME_CHIP_GAP = 0.03  # a later look's chip is the same one when its edge ray passes this close
LIFT_HEIGHT = 0.12
MAX_ATTEMPTS = 2  # lifts that came up empty before giving up (the spec: retry once)

Chip = tuple[Vec3, Vec3]  # (its top, face normal)


def opening_for_gap(gap: float) -> float:
    """The gripper opening fraction that leaves this fingertip gap, in metres."""
    return (gap - TIP_GAP_AT_CLOSED) / TIP_GAP_PER_OPENING


def jaws_blocked(opening: float) -> bool:
    """True when the closed jaws stopped too wide to be on a chip."""
    return opening > opening_for_gap(BLOCKED_GAP)


@dataclass(frozen=True)
class Pinch:
    xyz: Vec3  # where the tool point (at the fingertips) goes
    rotation: np.ndarray  # tool axes as columns: X toward the fixed finger, Z along the approach

    @property
    def approach(self) -> np.ndarray:
        return self.rotation[:, 2]

    @property
    def jaw_yaw(self) -> float:
        """Heading of the closing line, for printing: where the fixed finger points, seen from above."""
        return math.atan2(self.rotation[1, 0], self.rotation[0, 0]) % (2 * math.pi)


def tilt_of(normal: Vec3) -> float:
    """How far a chip leans from flat, in radians, from either of its face normals."""
    n = np.asarray(normal, dtype=float)
    return math.atan2(math.hypot(n[0], n[1]), abs(n[2]))


def approach_for(tilt: float, toward: Vec3, pan_axis=(0.0, 0.0)) -> np.ndarray:
    """A unit approach `tilt` radians from straight down, leaning out along the arm's reach to `toward`
    (negative leans back toward the base). The 5-joint arm can only tilt in that vertical plane."""
    out = np.asarray(toward[:2], dtype=float) - np.asarray(pan_axis[:2], dtype=float)
    out /= np.linalg.norm(out)
    return np.array([math.sin(tilt) * out[0], math.sin(tilt) * out[1], -math.cos(tilt)])


def pinch(top: Vec3, normal: Vec3, depth: float, approach=(0.0, 0.0, -1.0)) -> Pinch | None:
    """The pose that pinches a leaning chip `depth` below its top, coming in along `approach`.

    The jaws close along the face normal, less its part along the approach, with the fixed finger on
    the upper-face side; None when that leaves too little of the normal (MIN_ACROSS) to pinch across."""
    n = np.asarray(normal, dtype=float)
    n = n / np.linalg.norm(n)
    n = n if n[2] > 0 else -n
    tilt = tilt_of(n)
    if tilt < MIN_TILT:
        raise ValueError(f"A chip tilted {math.degrees(tilt):.0f} degrees is too flat to pinch")
    a = np.asarray(approach, dtype=float)
    a = a / np.linalg.norm(a)
    across = n - (n @ a) * a
    if np.linalg.norm(across) < MIN_ACROSS:
        return None
    x = across / np.linalg.norm(across)
    downhill = np.array([0.0, 0.0, -1.0]) - (-n[2]) * n  # steepest descent within the chip's face
    downhill /= np.linalg.norm(downhill)
    on_chip = np.asarray(top, dtype=float) + downhill * (depth / math.sin(tilt))
    xyz = on_chip + x * (FINGER_CLEARANCE - FIXED_FINGER_FACE)
    return Pinch(xyz=tuple(float(v) for v in xyz), rotation=np.column_stack([x, np.cross(a, x), a]))


def scoop(edge: Vec3, approach, closing) -> Pinch:
    """The pose that slides the fixed finger under a chip's edge along `approach`, the jaws closing
    along `closing` (toward the fixed finger, mostly down): its face SCOOP_CLEARANCE under the edge,
    the fingertips SCOOP_DEPTH past it."""
    a = np.asarray(approach, dtype=float)
    a = a / np.linalg.norm(a)
    x = np.asarray(closing, dtype=float)
    x = x - (x @ a) * a
    x /= np.linalg.norm(x)
    xyz = np.asarray(edge, dtype=float) + SCOOP_DEPTH * a + (SCOOP_CLEARANCE - FIXED_FINGER_FACE) * x
    return Pinch(xyz=tuple(float(v) for v in xyz), rotation=np.column_stack([x, np.cross(a, x), a]))


def quaternion_of(rotation: np.ndarray) -> list[float]:
    """A rotation matrix as the station's quaternion, ordered x, y, z, w."""
    r = np.asarray(rotation, dtype=float)
    w = math.sqrt(max(0.0, 1 + r[0, 0] + r[1, 1] + r[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + r[0, 0] - r[1, 1] - r[2, 2])) / 2, r[2, 1] - r[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - r[0, 0] + r[1, 1] - r[2, 2])) / 2, r[0, 2] - r[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1 - r[0, 0] - r[1, 1] + r[2, 2])) / 2, r[1, 0] - r[0, 1])
    return [x, y, z, w]


def rotation_of(quaternion) -> np.ndarray:
    """The station's x, y, z, w quaternion as a rotation matrix."""
    x, y, z, w = np.asarray(quaternion, dtype=float) / np.linalg.norm(quaternion)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def rank_chips(chips: list[Chip], near: Vec3) -> list[Chip]:
    """Leaning chips in the food's heap, best first: high tops close to the food's point."""

    def distance(chip: Chip) -> float:
        return math.hypot(chip[0][0] - near[0], chip[0][1] - near[1])

    usable = [c for c in chips if tilt_of(c[1]) >= MIN_TILT and distance(c) <= PILE_RADIUS]
    return sorted(usable, key=lambda c: c[0][2] - DISTANCE_PENALTY * distance(c), reverse=True)


def guessed_normals(top: Vec3) -> list[Vec3]:
    """Real arm, chip facing unknown: upper face toward the arm base, then to either side."""
    inward = math.atan2(-top[1], -top[0])
    normals = []
    for turn in (0.0, -math.pi / 2, math.pi / 2):
        facing = inward + turn
        normals.append(
            (
                math.sin(ASSUMED_TILT) * math.cos(facing),
                math.sin(ASSUMED_TILT) * math.sin(facing),
                math.cos(ASSUMED_TILT),
            )
        )
    return normals


def lifted(before: dict[str, Vec3], after: dict[str, Vec3]) -> list[str]:
    """Chips whose top rose at least HELD_RISE between the two readings."""
    return [name for name, top in after.items() if name in before and top[2] - before[name][2] >= HELD_RISE]


def chip_from_edge(edge: Vec3, middle: Vec3) -> Chip:
    """A chip's top and upward face normal from the middle of its raised edge and its own middle:
    it rises toward the edge, so its upper face looks from the edge toward the middle. The lean is
    clamped to MIN_TILT..MAX_LEAN, since a measured lean outside that is noise."""
    rise = edge[2] - middle[2]
    run = np.array(middle[:2], dtype=float) - np.array(edge[:2], dtype=float)
    facing = run / np.linalg.norm(run)
    lean = min(max(math.atan2(rise, float(np.linalg.norm(run))), MIN_TILT), MAX_LEAN)
    normal = (math.sin(lean) * facing[0], math.sin(lean) * facing[1], math.cos(lean))
    return tuple(float(v) for v in edge), tuple(float(v) for v in normal)


def lens_from_survey(survey: dict, size: tuple[int, int]) -> Lens | None:
    """The lens the scan measured, from a scene map's survey record, or None if it has none."""
    if "focal_px" not in survey:
        return None
    return Lens(float(survey["focal_px"]), size, survey.get("flip", "none"))


def _in_sim(ctx: Ctx) -> bool:
    return ctx.camera.startswith("sim_")


def _sim_chips() -> dict[str, Chip]:
    from sim import truth  # noqa: PLC0415  sim only

    state = truth.read_state()
    names = sorted(n for n in state["bodies"] if truth.label_of(n) == "chip")
    return {
        n: (top, tuple(state["axes"][n])) for n, top in zip(names, truth.top_xyz("chip"), strict=True)
    }


def _lens(ctx: Ctx, size) -> Lens:
    return (lens_from_survey(ctx.scene.survey, size) if ctx.scene else None) or nominal_lens(size)


async def _look(ctx: Ctx) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """A wrist photo; for each leaning chip Gemini marks, the camera position and the world rays
    through the middle of its raised edge and through its middle."""
    frame = await capture(ctx)
    size = frame.image.shape[:2]
    ok, jpeg = cv2.imencode(".jpg", frame.image)
    try:
        marks = gemini.leaning_chips(jpeg.tobytes()) if ok else []
    except Exception as error:  # noqa: BLE001  a failed look ends the approach early
        print(f"chips: Gemini look failed ({error})")
        return []
    lens = _lens(ctx, size)
    sightings = []
    for mark in marks:
        edge = np.mean([gemini.to_pixel(p, size) for p in mark["edge"]], axis=0)
        middle = gemini.to_pixel(mark["middle"], size)
        sightings.append((frame.position, frame.ray(tuple(edge), lens), frame.ray(middle, lens)))
    return sightings


def _ray_gap(point, origin, ray) -> float:
    offset = np.asarray(point, dtype=float) - origin
    return float(np.linalg.norm(offset - (offset @ ray) * ray))


def _estimate(sightings, height: float) -> Chip | None:
    """The chip from its sightings: triangulated once there are two, else assumed at `height`."""
    if len(sightings) >= 2:
        edge, _ = triangulate([s[0] for s in sightings], [s[1] for s in sightings])
        middle, _ = triangulate([s[0] for s in sightings], [s[2] for s in sightings])
        if np.hypot(*(middle - edge)[:2]) < 1e-3:
            return None
        return chip_from_edge(tuple(edge), tuple(middle))
    origin, edge_ray, middle_ray = sightings[0]
    edge = ray_to_height(origin, edge_ray, height)
    middle = ray_to_height(origin, middle_ray, height)
    if edge is None or middle is None or math.hypot(middle[0] - edge[0], middle[1] - edge[1]) < 1e-3:
        return None
    run = math.hypot(middle[0] - edge[0], middle[1] - edge[1])
    return chip_from_edge(edge, (middle[0], middle[1], edge[2] - run * math.tan(ASSUMED_TILT)))


async def _first_reachable(ctx: Ctx, seen, food: Food, pan_axis):
    """Of one look's chips, nearest the scanned point first, the first with a reachable pinch."""
    def distance(s):
        hit = ray_to_height(s[0], s[1], food.xyz[2])
        return math.inf if hit is None else math.hypot(hit[0] - food.xyz[0], hit[1] - food.xyz[1])

    for sighting in sorted(seen, key=distance):
        chip = _estimate([sighting], food.xyz[2])
        if chip is not None and await _grip_for(ctx, chip[0], chip[1], GRIP_DEPTHS[-1], pan_axis) is not None:
            return sighting
    return None


async def _move_closer(ctx: Ctx, chip: Chip, back_off: float, pan_axis) -> bool:
    """To look again from closer: back along the pinch's approach, else looking down from above,
    else from above at whatever angle the planner can reach."""
    grip = await _grip_for(ctx, chip[0], chip[1], GRIP_DEPTHS[-1], pan_axis)
    if grip is not None:
        closer = tuple(float(v) for v in np.asarray(grip.xyz) - back_off * grip.approach)
        if await _reachable_exactly(ctx, closer, grip.rotation):
            return await _move_exact(ctx, closer, grip.rotation, SLOW)
    above = await _highest_down(ctx, chip[0][:2], chip[0][2] + back_off, chip[0][2] + LOOK_MIN)
    if above is not None:
        return await move_to(ctx, above, speed=SLOW)
    # The camera only has to see the chip: let the planner choose the angle.
    for height in (back_off, back_off + 0.03, back_off + 0.06):
        if await move_to(ctx, (chip[0][0], chip[0][1], chip[0][2] + height), speed=SLOW):
            return True
    return False


async def _approach_by_looking(ctx: Ctx, food: Food, pan_axis) -> Chip | None:
    """Look, move closer, look again: Gemini marks the leaning chips in each wrist photo, the same
    chip's marks are triangulated across the looks, and each look is closer than the last."""
    look = await _highest_down(ctx, food.xyz[:2], TOP_DOWN_CEILING, food.xyz[2] + LOOK_MIN)
    if look is None:
        look = Pose((food.xyz[0], food.xyz[1], food.xyz[2] + LOOK_HEIGHT))
    if not await move_to(ctx, look):
        print("chips: can't reach a pose to look at the plate from")
        return None
    chip, sightings = None, []
    for back_off in (None, *LOOK_BACK_OFFS):
        if back_off is not None and not await _move_closer(ctx, chip, back_off, pan_axis):
            print(f"chips: can't look again from {back_off * 100:.1f} cm back; using {len(sightings)} looks")
            break
        seen = await _look(ctx)
        if not seen:
            break
        if chip is None:
            chosen = await _first_reachable(ctx, seen, food, pan_axis)
            if chosen is None:
                print(f"chips: look 1: {len(seen)} leaning chips, none with a reachable pinch")
                return None
        else:
            chosen = min(seen, key=lambda s: _ray_gap(chip[0], s[0], s[1]))
            if _ray_gap(chip[0], chosen[0], chosen[1]) > SAME_CHIP_GAP:
                print("chips: lost the chip between looks")
                break
        sightings.append(chosen)
        chip = _estimate(sightings, food.xyz[2]) or chip
        if chip is None:
            break
        print(f"chips: look {len(sightings)}: {len(seen)} leaning chips; target top {np.round(chip[0], 3).tolist()} lean {math.degrees(tilt_of(chip[1])):.0f} deg")
    return chip


async def _candidates(ctx: Ctx, food: Food, pan_axis) -> list[Chip]:
    if _in_sim(ctx) and not os.environ.get("CHIPS_USE_GEMINI"):
        return rank_chips(list(_sim_chips().values()), food.xyz)
    chip = await _approach_by_looking(ctx, food, pan_axis)
    return ([chip] if chip is not None else []) + [(food.xyz, normal) for normal in guessed_normals(food.xyz)]


async def _held(ctx: Ctx, before: dict[str, Vec3], label: str = "chip") -> bool:
    opening = (await ctx.station.arm(ctx.arm_name).state()).gripper_opening
    if _in_sim(ctx):
        rose = lifted(before, {n: c[0] for n, c in _sim_chips().items()})
        print(f"chips: jaws at {opening:.3f}; lifted {rose or 'nothing'}")
        return bool(rose)
    jpeg = await wrist_jpeg(ctx)
    try:
        held = jev.held(jpeg) >= 0.5
    except NotImplementedError:
        held = gemini.holding(jpeg, label)
    print(f"chips: jaws at {opening:.3f}; held={held}")
    return held


async def _highest_down(ctx: Ctx, xy, start: float, lowest: float, jaw_yaw: float | None = None) -> Pose | None:
    """The highest reachable pointing-down pose over xy, from `start` down to `lowest`.

    Pointing down, the reach ceiling drops with distance from the base (about 6 cm over the bowl's
    near side, lower at its far wall)."""
    z = start
    while z >= lowest:
        pose = Pose((float(xy[0]), float(xy[1]), z), "down", jaw_yaw)
        if await reachable(ctx, pose.xyz, pose.approach, pose.jaw_yaw) is not None:
            return pose
        z -= 0.005
    return None


async def _move_exact(ctx: Ctx, xyz, rotation: np.ndarray, speed: float) -> bool:
    orientation = QuaternionOrientation(quaternion=quaternion_of(rotation))
    result = await ctx.arm.move_to_pose(list(xyz), orientation, max_joint_speed=speed)
    return result.completed and not result.was_limited


async def _reachable_exactly(ctx: Ctx, xyz, rotation: np.ndarray) -> bool:
    orientation = QuaternionOrientation(quaternion=quaternion_of(rotation))
    return _exact(await ctx.station.arm(ctx.arm_name).preview_pose(list(xyz), orientation)) is not None


def _backed_off(grip: Pinch) -> tuple[float, float, float]:
    return tuple(float(v) for v in np.asarray(grip.xyz) - BACK_OFF * grip.approach)


async def _grip_for(ctx: Ctx, top: Vec3, normal: Vec3, depth: float, pan_axis) -> Pinch | None:
    """The reachable pinch that closes most squarely across the chip, over APPROACH_TILTS."""
    grips = [pinch(top, normal, depth, approach_for(tilt, top, pan_axis)) for tilt in APPROACH_TILTS]
    grips = [g for g in grips if g is not None]
    grips.sort(key=lambda g: -abs(float(g.rotation[:, 0] @ np.asarray(normal, dtype=float))))
    for grip in grips:
        if await _reachable_exactly(ctx, grip.xyz, grip.rotation) and await _reachable_exactly(ctx, _backed_off(grip), grip.rotation):
            return grip
    return None


async def _try(ctx: Ctx, grip: Pinch) -> bool:
    """In along the approach beside the chip and close the jaws. False if a move doesn't complete."""
    await gripper(ctx, PINCH_OPENING)
    if not await _move_exact(ctx, _backed_off(grip), grip.rotation, FAST):
        return False
    if not await _move_exact(ctx, grip.xyz, grip.rotation, SLOW):
        return False
    await gripper(ctx, GRIP_OPENING)
    return True


async def _lift(ctx: Ctx, grip: Pinch) -> bool:
    """Back out along the approach with the wrist unchanged, so the chip doesn't swing among the
    others, then up clear of the bowl."""
    await _move_exact(ctx, _backed_off(grip), grip.rotation, SLOW)
    return await move_to(ctx, (grip.xyz[0], grip.xyz[1], LIFT_HEIGHT), speed=SLOW)


async def _scoop_for(ctx: Ctx, edge: Vec3, pan_axis, roll: float = 0.0) -> tuple[Pinch, float] | None:
    """The reachable scoop at this edge with the jaws turned closest to `roll` off the arm's plane
    (0 is the fixed finger straight below), and the roll it got."""
    down = np.array([0.0, 0.0, -1.0])
    for candidate in sorted(SCOOP_ROLLS, key=lambda r: abs(r - roll)):
        for tilt in SCOOP_TILTS:
            a = approach_for(tilt, edge, pan_axis)
            below = down - (down @ a) * a
            below /= np.linalg.norm(below)
            closing = math.cos(candidate) * below + math.sin(candidate) * np.cross(a, below)
            grip = scoop(edge, a, closing)
            start = tuple(float(v) for v in np.asarray(grip.xyz) - SCOOP_BACK_OFF * grip.approach)
            if await _reachable_exactly(ctx, grip.xyz, grip.rotation) and await _reachable_exactly(ctx, start, grip.rotation):
                return grip, candidate
    return None


def nudge(tip_px, edge_px, focal: float, depth: float, camera_rotation, sideways) -> np.ndarray:
    """The sideways move that brings the fingertips in line with a chip edge, from their pixels in one
    photo: the pixel offset at the fingertips' depth from the camera, kept only along `sideways` (a
    horizontal unit across the arm's reach). An edge further away also looks higher in the photo,
    which isn't an aiming error, so nothing else is kept. Capped at MAX_NUDGE."""
    dy, dx = np.asarray(edge_px, dtype=float) - np.asarray(tip_px, dtype=float)
    rotation = np.asarray(camera_rotation, dtype=float)
    offset = depth / focal * (dx * rotation[:, 0] - dy * rotation[:, 1])
    side = np.asarray(sideways, dtype=float)
    move = (offset @ side) * side
    length = float(np.linalg.norm(move))
    return move * (MAX_NUDGE / length) if length > MAX_NUDGE else move


def food_turn(ends, roll: float) -> float:
    """How far to turn the wrist so the jaws close square across the food, from its two ends in the
    photo, in radians within -90 to 90 degrees. With the wrist unturned (roll 0) the fixed finger is
    below the moving one, so the jaws close top to bottom in the photo and a food lying left to right
    is square to them; turning the wrist turns that line with it."""
    (y0, x0), (y1, x1) = ends
    lying = math.atan2(-(y1 - y0), x1 - x0)  # the food's angle from left-to-right in the photo
    turn = lying - roll
    while turn > math.pi / 2:
        turn -= math.pi
    while turn <= -math.pi / 2:
        turn += math.pi
    return turn


def sideways_of(point, pan_axis) -> np.ndarray:
    """The horizontal unit across the arm's reach at `point` (to the arm's left)."""
    out = np.asarray(point[:2], dtype=float) - np.asarray(pan_axis[:2], dtype=float)
    out /= np.linalg.norm(out)
    return np.array([-out[1], out[0], 0.0])


async def _line_up(ctx: Ctx, edge, pan_axis, label: str = "chip") -> tuple[Pinch | None, tuple | None, bool]:
    """Go to the start of a scoop at `edge`, ask Gemini whether going in will catch a chip, and nudge
    the target (with a fresh reachable scoop each time) until it says yes. Returns the scoop, its
    start, and whether Gemini said it will catch."""
    found = await _scoop_for(ctx, edge, pan_axis)
    if found is None:
        print(f"chips: no reachable scoop at {np.round(edge, 3).tolist()}")
        return None, None, False
    grip, roll = found
    for step in range(ALIGN_STEPS):
        start = tuple(float(v) for v in np.asarray(grip.xyz) - SCOOP_BACK_OFF * grip.approach)
        tilt = math.degrees(math.acos(-grip.approach[2]))
        print(f"chips: scoop toward {np.round(edge, 3).tolist()}, approach {tilt:.0f} deg from down, wrist turned {math.degrees(roll):.0f} deg")
        await gripper(ctx, GRIP_OPENING)  # closed, so the fingertips are easy to see
        if not await _move_exact(ctx, start, grip.rotation, FAST):
            return grip, start, False
        frame = await capture(ctx)
        size = frame.image.shape[:2]
        ok, jpeg = cv2.imencode(".jpg", frame.image)
        verdict = gemini.will_catch(jpeg.tobytes(), label) if ok else {"will_catch": False, "tip": None, "edge": None, "ends": None, "why": ""}
        print(f"chips: will it catch? {verdict['will_catch']} ({verdict['why']})")
        if verdict["will_catch"]:
            return grip, start, True  # Gemini sees the actual alignment; trust it
        turn = food_turn(verdict["ends"], roll) if verdict["ends"] else 0.0
        side = sideways_of(edge, pan_axis)
        if verdict["move_left_cm"] is not None:
            # Gemini's own estimate; "left in the photo" is the camera's -x, taken across the reach.
            toward = -float(frame.rotation[:, 0] @ side)
            move = math.copysign(min(abs(verdict["move_left_cm"]) / 100, MAX_GEMINI_NUDGE), verdict["move_left_cm"]) * math.copysign(1.0, toward) * side
        elif verdict["tip"] is not None and verdict["edge"] is not None:
            depth = float((np.asarray(start) - frame.position) @ -frame.rotation[:, 2])
            move = NUDGE_GAIN * nudge(gemini.to_pixel(verdict["tip"], size), gemini.to_pixel(verdict["edge"], size), _lens(ctx, size).focal_px, depth, frame.rotation, side)
        else:
            break
        moved = tuple(float(v) for v in np.asarray(edge) + move)
        wanted = roll + (turn if abs(turn) >= TURN_THRESHOLD else 0.0)
        found = await _scoop_for(ctx, moved, pan_axis, wanted)
        if found is None:
            print(f"chips: no reachable scoop after nudging {np.round(move * 1000).tolist()} mm")
            break
        print(f"chips: nudging {np.round(move * 1000).tolist()} mm, turning the wrist to {math.degrees(found[1]):.0f} deg (wanted {math.degrees(wanted):.0f})")
        edge, (grip, roll) = moved, found
    return grip, None, False


async def _scoop_pick(ctx: Ctx, food: Food, pan_axis) -> bool:
    """Start a scoop aimed at the food's point, let Gemini nudge it onto a chip edge it will catch,
    then slide the fixed finger under that edge, CATCH_EXTRA further than planned, and close."""
    before = {n: c[0] for n, c in _sim_chips().items()} if _in_sim(ctx) else {}
    out = np.asarray(food.xyz[:2], dtype=float) - np.asarray(pan_axis[:2], dtype=float)
    out /= np.linalg.norm(out)
    aim = (food.xyz[0] + SCOOP_FORWARD * out[0], food.xyz[1] + SCOOP_FORWARD * out[1], SCOOP_EDGE_HEIGHT)
    grip, start, catches = await _line_up(ctx, aim, pan_axis, food.label)
    if not catches:
        print("chips: Gemini doesn't think it will catch a chip; not going in")
        return False
    forward = np.array([grip.approach[0], grip.approach[1], 0.0])
    forward /= np.linalg.norm(forward)  # forward along the reach only: down is the table
    deeper = tuple(float(v) for v in np.asarray(grip.xyz) + CATCH_EXTRA * forward)
    target = deeper if await _reachable_exactly(ctx, deeper, grip.rotation) else grip.xyz
    await gripper(ctx, SCOOP_OPENING)
    await _move_exact(ctx, target, grip.rotation, SLOW)  # may stop short against the heap; close anyway
    await gripper(ctx, GRIP_OPENING)
    await _move_exact(ctx, start, grip.rotation, SLOW)
    await move_to(ctx, (grip.xyz[0], grip.xyz[1], LIFT_HEIGHT), speed=SLOW)
    if await _held(ctx, before, food.label):
        return True
    await gripper(ctx, SCOOP_OPENING)
    return False


async def pick(ctx: Ctx, food: Food) -> bool:
    pan_axis = (await ctx.station.arm(ctx.arm_name).state()).shoulder_pan_axis_position_meters or (0.0, 0.0)
    if not _in_sim(ctx) or os.environ.get("CHIPS_USE_GEMINI"):
        for _ in range(MAX_ATTEMPTS):
            if await _scoop_pick(ctx, food, pan_axis):
                return await move_to(ctx, CARRY, speed=SLOW)
        await move_to(ctx, SURVEY)
        return False
    attempts = 0
    for top, normal in await _candidates(ctx, food, pan_axis):
        for depth in GRIP_DEPTHS:
            grip = await _grip_for(ctx, top, normal, depth, pan_axis)
            if grip is None:
                print(f"chips: top {np.round(top, 3)}: no reachable approach at {depth * 1000:.0f} mm down")
                continue
            before = {n: c[0] for n, c in _sim_chips().items()} if _in_sim(ctx) else {}
            tilt = math.degrees(math.acos(-grip.approach[2]))
            print(f"chips: top {np.round(top, 3)}, approach {tilt:.0f} deg from down, yaw {math.degrees(grip.jaw_yaw):.0f}, {depth * 1000:.0f} mm down")
            if not await _try(ctx, grip):
                break
            opening = (await ctx.station.arm(ctx.arm_name).state()).gripper_opening
            if jaws_blocked(opening):
                print(f"chips: jaws stopped at {opening:.3f}, on something solid; shallower")
                await gripper(ctx, PINCH_OPENING)
                await _lift(ctx, grip)
                continue
            attempts += 1
            if await _lift(ctx, grip) and await _held(ctx, before):
                return await move_to(ctx, CARRY, speed=SLOW)
            if attempts >= MAX_ATTEMPTS:
                await move_to(ctx, SURVEY)
                return False
            await gripper(ctx, PINCH_OPENING)
            break  # it slipped out; try the next chip
    await move_to(ctx, SURVEY)
    return False


async def release(ctx: Ctx) -> None:
    """Open just enough to drop the chip; the jaws barely need to move at the mouth."""
    await gripper(ctx, RELEASE_OPENING)


async def stow(ctx: Ctx) -> None:
    """Bare gripper: nothing to put away."""
    return None
