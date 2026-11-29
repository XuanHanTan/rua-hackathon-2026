"""The full round: WAIT -> OFFER -> PICK -> FEED -> WAIT (spec: One round). Run: uv run python main.py"""

import asyncio
import time

from common import gemini, poses
from common.ctx import Ctx, connect
from common.motion import gripper, move_to, wrist_jpeg
from common.scene_map import Food, SceneMap, Sighting, from_sim_truth, scan
from common.startup import calibrate
from common.tts import say
from face.locate import find_mouth_pixel
from face.mouth import MouthWatcher
from skills import chips, feed, fries, fruit

SKILL_FOR_KIND = {"fruit": fruit, "fry": fries, "chip": chips}
RESCAN_INTERVAL = 15.0
OPEN_HOLD_SECONDS = 0.5
OFFER_HOLD_SECONDS = 3.0


def _gemini_detector(image) -> list[Sighting]:
    import cv2  # noqa: PLC0415

    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        return []
    h, w = image.shape[:2]
    detections = gemini.detect(buf.tobytes())
    return [
        Sighting(
            label=d.label,
            kind=d.kind,
            pixel=(d.point[0] * h / 1000.0, d.point[1] * w / 1000.0),
        )
        for d in detections
    ]


async def _scan_scene(ctx: Ctx, calibration) -> SceneMap:
    if ctx.camera == "sim_wrist" and calibration is None:
        return from_sim_truth()
    return await scan(ctx, calibration, _gemini_detector)


async def _wait_for_open(watcher: MouthWatcher, ctx: Ctx, calibration) -> SceneMap:
    """Wait at SURVEY until mouth is held open for OPEN_HOLD_SECONDS; rescan every 15 s."""
    last_scan = time.monotonic()
    open_since: float | None = None
    while True:
        now = time.monotonic()
        if watcher.is_open:
            if open_since is None:
                open_since = now
            elif now - open_since >= OPEN_HOLD_SECONDS:
                return ctx.scene
        else:
            open_since = None

        if now - last_scan >= RESCAN_INTERVAL:
            ctx.scene = await _scan_scene(ctx, calibration)
            last_scan = time.monotonic()
        await asyncio.sleep(0.05)


async def _offer_and_pick(
    ctx: Ctx, watcher: MouthWatcher, plan: gemini.Plan
) -> tuple[Food, object] | None:
    """Hover over each food in `plan.offer_order`, speaking its line; return the picked food + skill."""
    foods_by_id = {f.id: f for f in ctx.scene.foods}
    for food_id in plan.offer_order:
        food = foods_by_id.get(food_id)
        if food is None:
            continue
        above = (food.xyz[0], food.xyz[1], food.xyz[2] + poses.HOVER_ABOVE)
        if not await move_to(ctx, above, "down"):
            if not await move_to(ctx, above):
                continue
        say(plan.lines.get(food_id, f"{food.label}?"))
        offer_start = time.monotonic()
        while time.monotonic() - offer_start < OFFER_HOLD_SECONDS:
            if watcher.reopened_since(offer_start):
                skill = SKILL_FOR_KIND.get(food.kind)
                if skill is not None:
                    return food, skill
            await asyncio.sleep(0.05)
    return None


async def main() -> None:
    async with connect("feeding robot") as ctx:
        use_sim = ctx.camera == "sim_wrist"
        watcher = MouthWatcher(use_sim=use_sim)
        watcher.start()
        try:
            await gripper(ctx, 1.0)
            await move_to(ctx, poses.HOME)
            calibration = None
            if not use_sim:
                calibration = await calibrate(ctx, find_mouth_pixel)
                ctx.scene = await scan(ctx, calibration, _gemini_detector)
            else:
                await move_to(ctx, poses.SURVEY)
                ctx.scene = from_sim_truth()

            while True:
                if not ctx.scene.foods:
                    say("No food left on the table.")
                    await asyncio.sleep(5.0)
                    ctx.scene = await _scan_scene(ctx, calibration)
                    continue

                plan = gemini.plan(ctx.scene)
                await _wait_for_open(watcher, ctx, calibration)
                say(plan.greeting)

                choice = await _offer_and_pick(ctx, watcher, plan)
                if choice is None:
                    await move_to(ctx, poses.SURVEY)
                    continue

                food, skill = choice
                picked = await skill.pick(ctx, food)
                if not picked:
                    await move_to(ctx, poses.SURVEY)
                    continue

                await feed.feed(ctx, skill, watcher=watcher)
                await move_to(ctx, poses.SURVEY)
                ctx.scene = await _scan_scene(ctx, calibration)
        finally:
            watcher.stop()


if __name__ == "__main__":
    asyncio.run(main())
