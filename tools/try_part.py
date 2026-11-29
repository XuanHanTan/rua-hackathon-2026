"""Run one part on its own, in the sim or on the real arm.

    uv run python -m tools.try_part fruit                 # first fruit in the sim
    uv run python -m tools.try_part fruit --label grape
    uv run python -m tools.try_part fries --xyz 0.15 -0.07 0.04   # real arm: a tape-measured position
    uv run python -m tools.try_part feed                  # feed with an empty gripper
    uv run python -m tools.try_part rice --mouth          # sim started with --rice: scoop, then up to the mouth

Food parts run HOME -> HOVER -> pick -> CARRY -> AIR -> release -> stow -> HOME.
The fixed moves always run; a part function that isn't built yet is reported and skipped.
A part with hover() or carry_to() (rice) uses them instead of the jaw moves for HOVER and after pick.
"""

import argparse
import asyncio
import importlib
import sys

import numpy as np

from common import poses
from common.ctx import Ctx, connect
from common.motion import gripper, move_to, settle
from common.scene_map import Food, from_sim_truth

KIND_OF_PART = {"fruit": "fruit", "fries": "fry", "chips": "chip", "rice": "rice"}


class Report:
    def __init__(self) -> None:
        self.failed = False

    def line(self, step: str, status: str) -> None:
        print(f"  {step:<28} {status}")

    async def move(self, step: str, done) -> bool:
        ok = await done
        self.line(step, "ok" if ok else "FAILED")
        self.failed |= not ok
        return ok

    async def part(self, step: str, call) -> object:
        try:
            result = await call
        except NotImplementedError:
            self.line(step, "not built yet")
            return None
        self.line(step, f"returned {result}" if result is not None else "done")
        return result


def target_food(part: str, label: str | None, xyz: list[float] | None) -> Food:
    kind = KIND_OF_PART[part]
    if xyz is not None:
        return Food(id=0, label=label or kind, kind=kind, xyz=tuple(xyz))
    foods = [f for f in from_sim_truth().of_kind(kind) if label is None or f.label == label]
    if not foods:
        sys.exit(f"No {label or kind} in the sim scene")
    return foods[0]


async def hover(ctx: Ctx, report: Report, skill, food: Food) -> None:
    if hasattr(skill, "hover"):
        await report.move("HOVER (part's own)", skill.hover(ctx, food))
        return
    x, y, z = food.xyz
    above = (x, y, z + poses.HOVER_ABOVE)
    if await move_to(ctx, above, "down"):
        report.line("HOVER (pointing down)", "ok")
    else:
        await report.move("HOVER (solver's angle)", move_to(ctx, above))


def carry(ctx: Ctx, skill, pose: poses.Pose):
    if hasattr(skill, "carry_to"):
        return skill.carry_to(ctx, pose.xyz, speed=poses.SLOW)
    return move_to(ctx, pose)


async def to_mouth(ctx: Ctx, report: Report, skill) -> None:
    """Sim only: the spoon up to BITE_STANDOFF in front of the sim's mouth in short steps, a pause, and back."""
    from sim import truth  # noqa: PLC0415

    mouth = np.array(truth.face_xyz())
    start = np.array(poses.FACE_APPROACH.xyz)
    bite = mouth + poses.BITE_STANDOFF * (start - mouth) / np.linalg.norm(start - mouth)
    if not await report.move("FACE_APPROACH", skill.carry_to(ctx, tuple(start), speed=poses.SLOW)):
        return
    steps = max(1, int(np.ceil(np.linalg.norm(bite - start) / poses.NEAR_FACE_STEP)))
    for i in range(1, steps + 1):
        if not await skill.carry_to(ctx, tuple(start + i / steps * (bite - start)), speed=poses.SLOW):
            report.line(f"BITE_POINT step {i}/{steps}", "FAILED")
            report.failed = True
            break
    else:
        report.line("BITE_POINT", "ok")
    await settle()
    await report.part(f"{skill.__name__}.eaten", skill.eaten(ctx))
    await report.move("back to FACE_APPROACH", skill.carry_to(ctx, tuple(start), speed=poses.SLOW))


async def try_food(ctx: Ctx, report: Report, part: str, food: Food, mouth: bool = False) -> None:
    skill = importlib.import_module(f"skills.{part}")
    print(f"Trying skills.{part} on {food.label} at {food.xyz}")
    await report.move("open gripper", gripper(ctx, 1.0))
    await report.move("HOME", move_to(ctx, poses.HOME))
    await hover(ctx, report, skill, food)
    await report.part(f"skills.{part}.pick", skill.pick(ctx, food))
    await report.move("CARRY", carry(ctx, skill, poses.CARRY))
    if mouth and hasattr(skill, "carry_to"):
        await to_mouth(ctx, report, skill)
    await report.move("AIR", carry(ctx, skill, poses.AIR))
    await report.part(f"skills.{part}.release", skill.release(ctx))
    await report.part(f"skills.{part}.stow", skill.stow(ctx))
    await report.move("HOME", move_to(ctx, poses.HOME))


class EmptyGripper:
    """Stands in for a food part when feed runs without food."""

    @staticmethod
    async def release(ctx: Ctx) -> None:
        await gripper(ctx, 1.0)

    @staticmethod
    async def stow(ctx: Ctx) -> None:
        return None


async def try_feed(ctx: Ctx, report: Report) -> None:
    feed = importlib.import_module("skills.feed")
    print("Trying skills.feed with an empty gripper")
    await report.move("HOME", move_to(ctx, poses.HOME))
    await report.move("CARRY", move_to(ctx, poses.CARRY))
    await report.part("skills.feed.feed", feed.feed(ctx, EmptyGripper))
    await report.move("HOME", move_to(ctx, poses.HOME))


async def run(args: argparse.Namespace) -> int:
    report = Report()
    food = None if args.part == "feed" else target_food(args.part, args.label, args.xyz)
    async with connect(f"try_part {args.part}") as ctx:
        if food is None:
            await try_feed(ctx, report)
        else:
            await try_food(ctx, report, args.part, food, args.mouth)
    print("A fixed move failed." if report.failed else "All fixed moves ran.")
    return 1 if report.failed else 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("part", choices=[*KIND_OF_PART, "feed"])
    parser.add_argument("--label", help="grape, melon_cube, fry, chip or rice (default: the first of the part's kind)")
    parser.add_argument("--xyz", type=float, nargs=3, metavar=("X", "Y", "Z"), help="food centre in metres, for the real arm")
    parser.add_argument("--mouth", action="store_true", help="sim, rice: take the spoon up to the mouth before AIR")
    sys.exit(asyncio.run(run(parser.parse_args())))


if __name__ == "__main__":
    main()
