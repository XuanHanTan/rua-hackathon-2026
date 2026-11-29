"""A Dorito from the bowl with the bare gripper; release opens the jaws; stow has nothing to put away.

A chip lying flat can't be pinched, so pick goes for a chip that leans and pinches its highest corner
across its face. Pointing straight down, the fixed finger sits on the side the chip's upper face looks
toward, clear of the chip, and the moving finger swings in from under the raised corner and presses
the chip against it. Pinching just below the corner takes one chip; deeper takes the nested ones too.

In the sim, the chips and their tilt come from sim.truth. On the real arm, food.xyz is the raised
corner and the facing is guessed: toward the arm base first, then to either side.

Contract (spec: Code layout and contracts): pick starts at HOVER above the food with the gripper open
and ends at CARRY holding it, or back at SURVEY returning False. Import only from common/.
"""

import math
from dataclasses import dataclass

import numpy as np

from common import jev
from common.ctx import Ctx
from common.motion import gripper, move_to, slide, wrist_jpeg
from common.poses import CARRY, HOVER_ABOVE, SLOW, SURVEY, Pose, Vec3
from common.scene_map import Food

FIXED_FINGER_FACE = 0.005  # the fixed finger's inner face, along the tool's +X from the tool point
FINGER_CLEARANCE = 0.003  # gap left between the fixed finger and the chip's upper face on the way down
MIN_TILT = math.radians(20)  # flatter chips can't be pinched from above
PILE_RADIUS = 0.06  # chips this close to the food's point, in XY, belong to its heap
DISTANCE_PENALTY = 0.3  # metres of corner height a chip loses per metre it lies from the food's point
ASSUMED_TILT = math.radians(45)  # real arm: the lean assumed when nothing measured it
HELD_RISE = 0.03  # sim: a chip whose top rose this much is in the jaws

GRIP_DEPTHS = (0.005, 0.008)  # fingertips below the corner: shallow takes one chip; the retry goes deeper
PINCH_OPENING = 0.35  # about 4 cm between the fingertips on the way down
RELEASE_OPENING = 0.35
TOP_DOWN_CEILING = 0.06  # pointing down, the jaws can't reach much higher than this over the bowl
LIFT_HEIGHT = 0.12
MAX_ATTEMPTS = 2  # the spec: retry once, then give up
HELD_MIN_OPENING = 0.02  # real arm without Jev: jaws stopped wider than this have something in them

Chip = tuple[Vec3, Vec3]  # (highest corner, face normal)


@dataclass(frozen=True)
class Pinch:
    xyz: Vec3  # where the tool point (at the fingertips) goes, pointing down
    jaw_yaw: float  # turns the fixed finger toward where the chip's upper face looks


def tilt_of(normal: Vec3) -> float:
    """How far a chip leans from flat, in radians, from either of its face normals."""
    n = np.asarray(normal, dtype=float)
    return math.atan2(math.hypot(n[0], n[1]), abs(n[2]))


def pinch(top: Vec3, normal: Vec3, depth: float) -> Pinch:
    """The pointing-down pose that pinches a leaning chip `depth` below its highest corner."""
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
    """Leaning chips in the food's heap, best first: high corners close to the food's point."""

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
    return {n: (top, tuple(state["axes"][n])) for n, top in zip(names, truth.top_xyz("chip"), strict=True)}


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


async def _try(ctx: Ctx, grip: Pinch, top: Vec3) -> bool:
    """Down beside the corner, pinch, lift clear of the bowl. False if the pose is out of reach."""
    await gripper(ctx, PINCH_OPENING)
    above_z = max(min(top[2] + HOVER_ABOVE, TOP_DOWN_CEILING), grip.xyz[2])
    above = Pose((grip.xyz[0], grip.xyz[1], above_z), "down", grip.jaw_yaw)
    if not await move_to(ctx, above) or not await move_to(ctx, Pose(grip.xyz, "down", grip.jaw_yaw), speed=SLOW):
        return False
    await gripper(ctx, 0.0)
    await slide(ctx, (0.0, 0.0, 0.02))
    return await move_to(ctx, (grip.xyz[0], grip.xyz[1], LIFT_HEIGHT), speed=SLOW)


async def pick(ctx: Ctx, food: Food) -> bool:
    attempts = 0
    for top, normal in _candidates(ctx, food):
        for depth in GRIP_DEPTHS:
            grip = pinch(top, normal, depth)
            before = {n: c[0] for n, c in _sim_chips().items()} if _in_sim(ctx) else {}
            print(f"chips: corner {np.round(top, 3)}, yaw {math.degrees(grip.jaw_yaw):.0f}, {depth * 1000:.0f} mm down")
            if not await _try(ctx, grip, top):
                break  # this chip's facing is out of reach; try the next chip
            attempts += 1
            if await _held(ctx, before):
                return await move_to(ctx, CARRY, speed=SLOW)
            if attempts >= MAX_ATTEMPTS:
                await move_to(ctx, SURVEY)
                return False
    await move_to(ctx, SURVEY)
    return False


async def release(ctx: Ctx) -> None:
    """Open just enough to drop the chip; the jaws barely need to move at the mouth."""
    await gripper(ctx, RELEASE_OPENING)


async def stow(ctx: Ctx) -> None:
    """Bare gripper: nothing to put away."""
    return None
