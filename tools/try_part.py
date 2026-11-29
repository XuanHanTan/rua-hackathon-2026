"""Run one part on its own, in the sim or on the real arm.

    uv run python -m tools.try_part fruit                 # first fruit in the sim
    uv run python -m tools.try_part fruit --label grape
    uv run python -m tools.try_part fries --xyz 0.15 -0.07 0.04   # real arm: a tape-measured position
    uv run python -m tools.try_part chips --scan          # calibrate, Gemini scan, then the highest one found
    uv run python -m tools.try_part chips --label fry --xyz 0.35 -0.02 0 --feed   # pick, then feed it to you
    uv run python -m tools.try_part feed                  # feed with an empty gripper

Food parts run HOME -> HOVER -> pick -> CARRY -> AIR -> release -> stow -> HOME.
The fixed moves always run; a part function that isn't built yet is reported and skipped.
"""

import argparse
import asyncio
import importlib
import sys

from common import gemini, poses
from common.ctx import Ctx, connect
from common.motion import gripper, move_to
from common.scene_map import Food, from_sim_truth, scan
from common.startup import calibrate

KIND_OF_PART = {"fruit": "fruit", "fries": "fry", "chips": "chip"}
FACE_APPROACH_SPEED = 0.1  # rad/s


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


async def hover(ctx: Ctx, report: Report, food: Food) -> None:
    x, y, z = food.xyz
    above = (x, y, z + poses.HOVER_ABOVE)
    if await move_to(ctx, above, "down"):
        report.line("HOVER (pointing down)", "ok")
    else:
        await report.move("HOVER (solver's angle)", move_to(ctx, above))


async def try_food(ctx: Ctx, report: Report, part: str, food: Food, webcam: int | None = None, standoff: float = poses.BITE_STANDOFF) -> None:
    skill = importlib.import_module(f"skills.{part}")
    print(f"Trying skills.{part} on {food.label} at {food.xyz}")
    await report.move("open gripper", gripper(ctx, 1.0))
    await report.move("HOME", move_to(ctx, poses.HOME))
    await hover(ctx, report, food)
    picked = await report.part(f"skills.{part}.pick", skill.pick(ctx, food))
    await report.move("CARRY", move_to(ctx, poses.CARRY))
    if webcam is not None:
        if not picked:
            print("  Nothing picked, so nothing to feed.")
        else:
            from face.mouth import MouthWatcher  # noqa: PLC0415  opens the laptop webcam

            # Into the face pose gently first: at feed()'s 0.25 rad/s the venue arm's wrist trips its
            # tracking guard on this move.
            await report.move("FACE_APPROACH (slow)", move_to(ctx, poses.FACE_APPROACH, speed=FACE_APPROACH_SPEED))
            watcher = MouthWatcher(camera_index=webcam)
            watcher.start()
            try:
                feed = importlib.import_module("skills.feed")
                await report.part("skills.feed.feed", feed.feed(ctx, skill, watcher, standoff=standoff))
            finally:
                watcher.stop()
        await report.move("HOME", move_to(ctx, poses.HOME))
        return
    await report.move("AIR", move_to(ctx, poses.AIR))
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


async def scanned_food(ctx: Ctx, part: str, label: str | None) -> Food | None:
    """Self-calibrate, scan with Gemini, and return the highest food of the part's kind it found."""
    print("Calibrating and scanning with Gemini...")
    calibration = await calibrate(ctx)
    ctx.scene = await scan(ctx, calibration, gemini.detector)
    for found in ctx.scene.foods:
        print(f"  {found.label:<11} {tuple(round(v, 3) for v in found.xyz)}")
    foods = [f for f in ctx.scene.of_kind(KIND_OF_PART[part]) if label is None or f.label == label]
    return max(foods, key=lambda f: f.xyz[2]) if foods else None


async def run(args: argparse.Namespace) -> int:
    report = Report()
    food = None if args.part == "feed" or args.scan else target_food(args.part, args.label, args.xyz)
    async with connect(f"try_part {args.part}") as ctx:
        if args.scan and args.part != "feed":
            food = await scanned_food(ctx, args.part, args.label)
            if food is None:
                print(f"Gemini found no {args.label or KIND_OF_PART[args.part]}.")
                return 1
        if food is None:
            await try_feed(ctx, report)
        else:
            await try_food(ctx, report, args.part, food, args.webcam if args.feed else None, args.standoff)
    print("A fixed move failed." if report.failed else "All fixed moves ran.")
    return 1 if report.failed else 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("part", choices=[*KIND_OF_PART, "feed"])
    parser.add_argument("--label", help="grape, melon_cube, fry or chip (default: the first of the part's kind)")
    parser.add_argument("--xyz", type=float, nargs=3, metavar=("X", "Y", "Z"), help="food centre in metres, for the real arm")
    parser.add_argument("--scan", action="store_true", help="find the food with the startup calibration and a Gemini scan")
    parser.add_argument("--feed", action="store_true", help="after the pick, feed it to the person (skills.feed) instead of releasing it in the air")
    parser.add_argument("--webcam", type=int, default=1, help="OpenCV index of the laptop webcam that watches the mouth (default 1)")
    parser.add_argument("--standoff", type=float, default=poses.BITE_STANDOFF, help="how far short of the mouth the fingertips stop, in metres (default the spec's BITE_STANDOFF)")
    sys.exit(asyncio.run(run(parser.parse_args())))


if __name__ == "__main__":
    main()
