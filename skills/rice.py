"""A spoonful of rice with the spoon taped to the fixed finger (sim/spoon.py has the mount).

RUA aims the jaws, but the spoon sits past them at an angle, so every move here solves joints for the
spoon on the arm model (skills/spoon_ik.py) and sends them with move_to_joints. Once rice is on the
spoon, every move keeps it level.

pick digs in at SCOOP.dig_deg on the near side of the pile, drags outward while levelling, lifts, then
checks the spoon (Jev on the real arm, sim truth in the sim) and scoops again a little to the side, up
to MAX_SCOOPS times. release and stow do nothing: the spoon stays taped on and the person eats off it.

Hooks for feed and the offer menu (a food part without them gets the default jaw moves):
    hover(ctx, food)                 offer pose above the rice, spoon clear of it
    carry_to(ctx, xyz, speed=...)    move the spoon's bowl to xyz, level, for every move after pick
    eaten(ctx)                       the spoon is empty, replacing the "bitten?" check

Contract (spec: Code layout and contracts): pick ends at CARRY holding the food, or back at SURVEY
returning False. Import only from common/ (plus this part's spoon_ik and the shared sim/spoon.py).
"""

import os

import cv2
import numpy as np

from common import gemini, jev
from common.camera_model import capture, nominal_lens
from common.ctx import Ctx
from common.geometry import Lens, ray_to_height
from common.motion import gripper, move_to, settle, wrist_jpeg
from common.poses import FAST, SLOW, SURVEY
from common.scene_map import Food
from skills import spoon_ik

MAX_SCOOPS = 3
MAX_AIM_SHIFT = 0.04  # Gemini's scoop spot is ignored if it's further than this from the scanned rice
SIDESTEP = 0.012  # each new scoop starts this far to the side of the last
MIN_GRAINS = 3  # sim: fewer grains than this on the spoon is an empty scoop
RICE_ON_SPOON = 0.5
EMPTY = 0.5
# A level spoon can't come within about 18 cm of the arm's base, so carry_to aims up to MAX_LOWER lower
# or MAX_OUT further from the base when the exact spot can't keep it level.
MAX_LOWER = 0.04
MAX_OUT = 0.03
CARRY_SPOT = (0.15, 0.12, 0.18)  # the spoon's CARRY: lifted, near the arm, toward the person
JOINT_STEP = 0.06  # radians between the joint targets sent along a path


async def _joints(ctx: Ctx) -> np.ndarray:
    return np.array((await ctx.station.arm(ctx.arm_name).state()).measured_joints, dtype=float)


async def _run(ctx: Ctx, path: list[spoon_ik.Waypoint], speed: float) -> bool:
    for q, phase in spoon_ik.thin(path, JOINT_STEP):
        result = await ctx.arm.move_to_joints([float(v) for v in q], max_joint_speed=speed)
        if not result.completed or result.was_limited:
            print(f"rice: '{phase}' did not complete: {result.outcome} {result.detail}")
            return False
    return True


def _in_sim(ctx: Ctx) -> bool:
    return ctx.camera == "sim_wrist"


def _entry(food: Food, sideways: float) -> tuple[np.ndarray, float]:
    """Where the spoon's centre goes into the rice: the near side of the pile, so the drag runs across it."""
    top = food.xyz[2]
    xy = np.array(food.xyz[:2])
    radial = xy / np.linalg.norm(xy)
    side = np.array([-radial[1], radial[0]])
    spot = xy - (spoon_ik.SCOOP.drag / 2) * radial + sideways * side
    return np.array([*spot, top - spoon_ik.SCOOP.depth]), top


async def _rice_on_spoon(ctx: Ctx) -> bool:
    await settle()
    if _in_sim(ctx):
        from sim import truth  # noqa: PLC0415

        grains = truth.grains_in_spoon()
        print(f"rice: {grains} grains on the spoon")
        return grains >= MIN_GRAINS
    return jev.rice_on_spoon(await wrist_jpeg(ctx)) >= RICE_ON_SPOON


async def _aim(ctx: Ctx, food: Food) -> Food:
    """From the hover, Gemini points where the rice is deepest; the scan's height stays.

    The real arm always asks; the sim uses its exact rice position unless RICE_USE_GEMINI=1.
    """
    if _in_sim(ctx) and not os.environ.get("RICE_USE_GEMINI"):
        return food
    frame = await capture(ctx)
    point = gemini.scoop_spot(cv2.imencode(".jpg", frame.image)[1].tobytes())
    if point is None:
        return food
    size = frame.image.shape[:2]
    survey = ctx.scene.survey if ctx.scene is not None else {}
    lens = Lens(float(survey["focal_px"]), size, survey.get("flip", "none")) if "focal_px" in survey else nominal_lens(size)
    xyz = ray_to_height(frame.position, frame.ray(gemini.to_pixel(point, size), lens), food.xyz[2])
    if xyz is None or np.hypot(xyz[0] - food.xyz[0], xyz[1] - food.xyz[1]) > MAX_AIM_SHIFT:
        print(f"rice: ignoring Gemini's scoop spot {xyz}")
        return food
    print(f"rice: Gemini moved the scoop {100 * np.hypot(xyz[0] - food.xyz[0], xyz[1] - food.xyz[1]):.1f} cm")
    return Food(food.id, food.label, food.kind, (xyz[0], xyz[1], food.xyz[2]), food.pixel)


async def hover(ctx: Ctx, food: Food) -> bool:
    """Hold the spoon tip-down 10 cm above where it will dig: the offer pose, clear of the rice.

    The jaws close first so the moving finger stays out of the rice.
    """
    await gripper(ctx, 0.0)
    entry, top = _entry(food, 0.0)
    path, why = spoon_ik.scoop_path(spoon_ik.arm(), entry, await _joints(ctx), rice_top=top)
    if not path:
        print(f"rice: no hover: {why}")
        return False
    return await _run(ctx, path[:1], FAST)


async def pick(ctx: Ctx, food: Food) -> bool:
    arm = spoon_ik.arm()
    if await hover(ctx, food):
        food = await _aim(ctx, food)
    for attempt in range(MAX_SCOOPS):
        sideways = SIDESTEP * ((attempt + 1) // 2) * (1 if attempt % 2 else -1)
        entry, top = _entry(food, sideways)
        path, why = spoon_ik.scoop_path(arm, entry, await _joints(ctx), rice_top=top)
        if not path:
            print(f"rice: scoop {attempt + 1} can't be planned: {why}")
            continue
        if not await _run(ctx, path[:1], FAST) or not await _run(ctx, path[1:], SLOW):
            break
        if await _rice_on_spoon(ctx):
            return await carry_to(ctx, CARRY_SPOT, speed=SLOW)
        print(f"rice: scoop {attempt + 1} came up empty")
    await move_to(ctx, SURVEY)
    return False


async def release(ctx: Ctx) -> None:
    return None


async def stow(ctx: Ctx) -> None:
    return None


def level_target(xyz, q_now: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """The spot nearest xyz, up to MAX_LOWER below or MAX_OUT further out, where the spoon can be level."""
    arm = spoon_ik.arm()
    xyz = np.asarray(xyz, dtype=float)
    radial = np.array([*xyz[:2], 0.0]) / np.linalg.norm(xyz[:2])
    offsets = sorted(((drop, out) for drop in np.arange(0.0, MAX_LOWER + 1e-9, 0.005)
                      for out in np.arange(0.0, MAX_OUT + 1e-9, 0.005)), key=lambda o: np.hypot(*o))
    for drop, out in offsets:
        spot = xyz - [0, 0, drop] + out * radial
        q = arm.seed(spot, 0.0, near=q_now, starts=30 if drop == out == 0 else 8)
        if q is not None:
            return spot, q
    return None


async def carry_to(ctx: Ctx, xyz, *, speed: float = SLOW) -> bool:
    """Move the spoon's bowl to xyz in a straight line, keeping it level."""
    q_now = await _joints(ctx)
    found = level_target(xyz, q_now)
    if found is None:
        print(f"rice: can't hold the spoon level near {tuple(round(v, 3) for v in xyz)}")
        return False
    spot, _ = found
    if np.linalg.norm(spot - xyz) > 1e-6:
        print(f"rice: spoon aimed {100 * np.linalg.norm(spot - xyz):.1f} cm off {tuple(round(v, 3) for v in xyz)} to stay level")
    path = spoon_ik.level_path(spoon_ik.arm(), q_now, spot, "carry")
    if path is None:
        print(f"rice: no level path to {tuple(round(v, 3) for v in spot)}")
        return False
    return await _run(ctx, path, speed)


async def eaten(ctx: Ctx) -> bool:
    """The rice is off the spoon. The sim can't empty a spoon, so there the mouth closing alone decides."""
    if _in_sim(ctx):
        return True
    await settle()
    return jev.spoon_empty(await wrist_jpeg(ctx)) >= EMPTY
