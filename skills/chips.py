"""A Dorito from the bowl with the bare gripper; release opens the jaws; stow has nothing to put away.

A chip lying flat can't be pinched, so pick goes for a chip that leans and pinches it across its face
in a band 6 to 11 mm below its top, as deep as the heap allows, not by the tip: there the chip is 1.5 to 2 cm wide, so the
fingers' 2.4 cm pads hold a strip of it. Pointing straight down, the fixed finger sits on the side the
chip's upper face looks toward, clear of the chip, and the moving finger swings in from under the
raised part and presses the chip against it.

The jaws are commanded fully shut and stall on the chip, so the squeeze is the station's
[gripper] force_fraction: tune that on the real arm so a Dorito holds without cracking. Jaws that
stall far wider than a chip have hit something solid (the bowl wall, the heap), so pick moves on to
the next chip.

In the sim, the chips and their tilt come from sim.truth. On the real arm, food.xyz is the chip's top
and the facing is guessed: toward the arm base first, then to either side.

Contract (spec: Code layout and contracts): pick starts at HOVER above the food with the gripper open
and ends at CARRY holding it, or back at SURVEY returning False. Import only from common/.
"""

import math
from dataclasses import dataclass

import numpy as np

from common import jev
from common.ctx import Ctx
from common.motion import gripper, move_to, reachable, wrist_jpeg
from common.poses import CARRY, HOVER_ABOVE, SLOW, SURVEY, Pose, Vec3
from common.scene_map import Food


# Fingertip gap along the closing line against the gripper opening fraction, from the arm model's
# finger meshes with the venue arm's jaw travel: nearly linear over the small openings used to grip.
TIP_GAP_AT_CLOSED = -0.0019  # the TPU tips overlap when fully shut
TIP_GAP_PER_OPENING = 0.128  # metres of gap per unit of opening fraction
GRIP_OPENING = 0.0  # fully shut: the jaws stall on the chip at the station's force cap
BLOCKED_GAP = 0.01  # jaws that stop with a gap wider than this are on something solid, not a chip

FIXED_FINGER_FACE = 0.005  # the fixed finger's inner face, along the tool's +X from the tool point
FINGER_CLEARANCE = 0.003  # gap left between the fixed finger and the chip's upper face on the way down
MIN_TILT = math.radians(20)  # flatter chips can't be pinched from above
PILE_RADIUS = 0.06  # chips this close to the food's point, in XY, belong to its heap
DISTANCE_PENALTY = 0.3  # metres of height a chip loses per metre it lies from the food's point
ASSUMED_TILT = math.radians(45)  # real arm: the lean assumed when nothing measured it
HELD_RISE = 0.03  # sim: a chip whose top rose this much is in the jaws

# Fingertips this far below the chip's top, deepest first: deeper holds a wider strip of chip; when the
# moving finger lands on what the chip leans on, the next depth is shallower.
GRIP_DEPTHS = (0.011, 0.008, 0.006)
PINCH_OPENING = 0.35  # about 4 cm between the fingertips on the way down
RELEASE_OPENING = 0.35
TOP_DOWN_CEILING = 0.06  # pointing down, the jaws can't reach much higher than this over the bowl
ABOVE_MIN = 0.015  # the descent to the grip starts at least this far above it
LIFT_HEIGHT = 0.12
MAX_ATTEMPTS = 2  # lifts that came up empty before giving up (the spec: retry once)
HELD_MIN_OPENING = 0.02  # real arm without Jev: jaws stopped wider than this have something in them

Chip = tuple[Vec3, Vec3]  # (its top, face normal)


def opening_for_gap(gap: float) -> float:
    """The gripper opening fraction that leaves this fingertip gap, in metres."""
    return (gap - TIP_GAP_AT_CLOSED) / TIP_GAP_PER_OPENING


def jaws_blocked(opening: float) -> bool:
    """True when the closed jaws stopped too wide to be on a chip."""
    return opening > opening_for_gap(BLOCKED_GAP)


@dataclass(frozen=True)
class Pinch:
    xyz: Vec3  # where the tool point (at the fingertips) goes, pointing down
    jaw_yaw: float  # turns the fixed finger toward where the chip's upper face looks


def tilt_of(normal: Vec3) -> float:
    """How far a chip leans from flat, in radians, from either of its face normals."""
    n = np.asarray(normal, dtype=float)
    return math.atan2(math.hypot(n[0], n[1]), abs(n[2]))


def pinch(top: Vec3, normal: Vec3, depth: float) -> Pinch:
    """The pointing-down pose that pinches a leaning chip `depth` below its top."""
    n = np.asarray(normal, dtype=float)
    n = n if n[2] > 0 else -n
    tilt = tilt_of(n)
    if tilt < MIN_TILT:
        raise ValueError(f"A chip tilted {math.degrees(tilt):.0f} degrees is too flat to pinch")
    facing = n[:2] / np.linalg.norm(n[:2])
    along = depth / math.tan(tilt) + FINGER_CLEARANCE - FIXED_FINGER_FACE
    xyz = (float(top[0] + facing[0] * along), float(top[1] + facing[1] * along), float(top[2] - depth))
    return Pinch(xyz=xyz, jaw_yaw=math.atan2(facing[1], facing[0]) % (2 * math.pi))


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


def _in_sim(ctx: Ctx) -> bool:
    return ctx.camera.startswith("sim_")


def _sim_chips() -> dict[str, Chip]:
    from sim import truth  # noqa: PLC0415  sim only

    state = truth.read_state()
    names = sorted(n for n in state["bodies"] if truth.label_of(n) == "chip")
    return {
        n: (top, tuple(state["axes"][n])) for n, top in zip(names, truth.top_xyz("chip"), strict=True)
    }


def _candidates(ctx: Ctx, food: Food) -> list[Chip]:
    if _in_sim(ctx):
        return rank_chips(list(_sim_chips().values()), food.xyz)
    return [(food.xyz, normal) for normal in guessed_normals(food.xyz)]


async def _held(ctx: Ctx, before: dict[str, Vec3]) -> bool:
    opening = (await ctx.station.arm(ctx.arm_name).state()).gripper_opening
    if _in_sim(ctx):
        rose = lifted(before, {n: c[0] for n, c in _sim_chips().items()})
        print(f"chips: jaws at {opening:.3f}; lifted {rose or 'nothing'}")
        return bool(rose)
    try:
        held = jev.held(await wrist_jpeg(ctx)) >= 0.5
    except NotImplementedError:
        held = opening > HELD_MIN_OPENING
    print(f"chips: jaws at {opening:.3f}; held={held}")
    return held


async def _above(ctx: Ctx, grip: Pinch, top: Vec3) -> Pose | None:
    """The highest reachable pointing-down pose above the grip, at least ABOVE_MIN over it.

    Pointing down, the reach ceiling drops with distance from the base (about 6 cm over the bowl's
    near side, lower at its far wall)."""
    z = min(top[2] + HOVER_ABOVE, TOP_DOWN_CEILING)
    while z >= grip.xyz[2] + ABOVE_MIN:
        pose = Pose((grip.xyz[0], grip.xyz[1], z), "down", grip.jaw_yaw)
        if await reachable(ctx, pose.xyz, pose.approach, pose.jaw_yaw) is not None:
            return pose
        z -= 0.005
    return None


async def _try(ctx: Ctx, grip: Pinch, top: Vec3) -> bool:
    """Down beside the chip and close the jaws. False if the pose is out of reach."""
    await gripper(ctx, PINCH_OPENING)
    above = await _above(ctx, grip, top)
    if above is None or not await move_to(ctx, above) or not await move_to(ctx, Pose(grip.xyz, "down", grip.jaw_yaw), speed=SLOW):
        return False
    await gripper(ctx, GRIP_OPENING)
    return True


async def _lift(ctx: Ctx, grip: Pinch, top: Vec3) -> bool:
    """Straight up with the wrist unchanged, so the chip doesn't swing among the others, then clear."""
    above = await _above(ctx, grip, top)
    if above is not None:
        await move_to(ctx, above, speed=SLOW)
    return await move_to(ctx, (grip.xyz[0], grip.xyz[1], LIFT_HEIGHT), speed=SLOW)


async def pick(ctx: Ctx, food: Food) -> bool:
    attempts = 0
    for top, normal in _candidates(ctx, food):
        for depth in GRIP_DEPTHS:
            grip = pinch(top, normal, depth)
            before = {n: c[0] for n, c in _sim_chips().items()} if _in_sim(ctx) else {}
            print(f"chips: top {np.round(top, 3)}, yaw {math.degrees(grip.jaw_yaw):.0f}, {depth * 1000:.0f} mm down")
            if not await _try(ctx, grip, top):
                break  # this chip's facing is out of reach; try the next chip
            opening = (await ctx.station.arm(ctx.arm_name).state()).gripper_opening
            if jaws_blocked(opening):
                print(f"chips: jaws stopped at {opening:.3f}, on something solid; shallower")
                await gripper(ctx, PINCH_OPENING)
                await _lift(ctx, grip, top)
                continue
            attempts += 1
            if await _lift(ctx, grip, top) and await _held(ctx, before):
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
