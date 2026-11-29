"""The full round: WAIT -> OFFER -> PICK -> FEED -> WAIT (spec: One round). Run: uv run python main.py"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import sys
import threading
import time
from typing import Any

from common import poses
from common.ctx import Ctx, connect
from common.motion import move_to
from common.scene_map import Food
from common.tts import say
from face.mouth import MouthWatcher
from skills.feed import feed

WAIT_RESCAN_INTERVAL_S = 15.0
START_OPEN_DWELL_S = 0.5
OFFER_HOLD_S = 3.0


def _start_keyboard_listener(abort_event: threading.Event, watcher: MouthWatcher, sim_mode: bool) -> None:
    """Listen on stdin: 'q' aborts & retreats; in sim mode space/'b' toggle mouth."""
    def _listen() -> None:
        while not abort_event.is_set():
            line = sys.stdin.readline()
            if not line:
                break
            cmd = line.strip().lower()
            if cmd in ("q", "stop", "abort"):
                abort_event.set()
                break
            if sim_mode and cmd in ("", "space", "o", "open"):
                watcher.set_sim_open(not watcher.is_open)
            elif sim_mode and cmd in ("b", "bite", "c", "close"):
                watcher.set_sim_open(False)

    threading.Thread(target=_listen, name="KeyboardEStop", daemon=True).start()


def _skill_for_kind(kind: str) -> Any:
    module_map = {"fruit": "skills.fruit", "fry": "skills.fries", "chip": "skills.chips"}
    if kind not in module_map:
        raise ValueError(f"Unknown food kind: {kind}")
    return importlib.import_module(module_map[kind])


async def run_round_loop(ctx: Ctx, watcher: MouthWatcher, abort_event: threading.Event) -> None:
    from common.gemini import plan as gemini_plan
    from common.scene_map import scan as scan_scene

    setattr(ctx, "mouth_watcher", watcher)
    setattr(ctx, "abort_event", abort_event)

    last_scan_s = 0.0
    plan_data: dict[str, Any] = {"greeting": "Hello! Ready when you are.", "offers": []}

    while not abort_event.is_set():
        now = time.monotonic()
        if ctx.scene is None or not ctx.scene.foods or (now - last_scan_s >= WAIT_RESCAN_INTERVAL_S):
            await move_to(ctx, poses.SURVEY, speed=poses.FAST)
            ctx.scene = await scan_scene(ctx)
            plan_data = await gemini_plan(ctx.scene)
            last_scan_s = time.monotonic()

        if watcher.open_duration_s() < START_OPEN_DWELL_S:
            await asyncio.sleep(0.05)
            continue

        say(str(plan_data.get("greeting", "What would you like?")))
        await asyncio.sleep(0.6)

        foods_by_id: dict[int, Food] = {f.id: f for f in ctx.scene.foods}
        selected: Food | None = None
        for offer in plan_data.get("offers", []):
            if abort_event.is_set():
                return
            food = foods_by_id.get(offer.get("id"))
            if food is None:
                continue
            x, y, z = food.xyz
            await move_to(ctx, (x, y, z + poses.HOVER_ABOVE), "down", speed=poses.FAST)
            offer_start = time.monotonic()
            say(str(offer.get("line", f"{food.label}?")))

            while time.monotonic() - offer_start < OFFER_HOLD_S:
                if abort_event.is_set():
                    return
                if watcher.reopened_since(offer_start):
                    selected = food
                    break
                await asyncio.sleep(0.05)
            if selected is not None:
                break

        if selected is None:
            continue

        skill = _skill_for_kind(selected.kind)
        picked = await skill.pick(ctx, selected)
        if not picked:
            say("Missed that one. Let's try again.")
            await move_to(ctx, poses.SURVEY, speed=poses.FAST)
            continue

        await feed(ctx, skill)
        await move_to(ctx, poses.SURVEY, speed=poses.FAST)


async def main(sim_mode: bool = False) -> None:
    from common.startup import calibrate

    abort_event = threading.Event()
    async with connect("feeding robot") as ctx:
        with MouthWatcher(sim_mode=sim_mode) as watcher:
            _start_keyboard_listener(abort_event, watcher, sim_mode=sim_mode)
            ctx.scene = await calibrate(ctx)
            try:
                await run_round_loop(ctx, watcher, abort_event)
            except KeyboardInterrupt:
                abort_event.set()
            finally:
                await ctx.station.arm(ctx.arm_name).stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim", action="store_true", help="Use sim.truth / keyboard stand-ins.")
    args = parser.parse_args()
    asyncio.run(main(sim_mode=args.sim))
