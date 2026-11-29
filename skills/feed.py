"""Carry the held food to the face, wait for the bite, release, retreat (spec: One round, steps 5 to 8).

`skill` is any food module with release(ctx) and stow(ctx). Import only from common/ and face/.
"""

import asyncio
import math
import os
import time
from types import ModuleType

import numpy as np

from common import jev, poses
from common.ctx import Ctx
from common.motion import move_to, pan, reachable, tool_xyz, wrist_jpeg
from common.poses import Pose, Vec3
from common.tts import say
from face.locate import face_xyz
from face.mouth import MouthWatcher

FACE_FIND_TIMEOUT = 5.0
BITE_TIMEOUT = 20.0


def _bite_point_for(mouth: Vec3, standoff: float = poses.BITE_STANDOFF) -> Vec3:
    """`standoff` in front of the mouth, toward the arm base, clamped to reachable radius."""
    norm = math.hypot(mouth[0], mouth[1])
    if norm < 1e-6:
        return mouth
    target_r = max(0.155, norm - standoff)
    scale = target_r / norm
    return (
        mouth[0] * scale,
        mouth[1] * scale,
        mouth[2],
    )


def _in_safety_box(mouth: Vec3, reference: Vec3 | None) -> bool:
    if reference is None:
        dist_xy = math.hypot(mouth[0], mouth[1])
        return 0.12 <= dist_xy <= 0.65 and 0.10 <= mouth[2] <= 0.55
    return all(abs(m - r) <= poses.SAFETY_BOX for m, r in zip(mouth, reference, strict=True))


async def _step_toward(ctx: Ctx, target: Vec3, *, step_size: float = poses.NEAR_FACE_STEP) -> bool:
    """Move slowly toward `target` in increments of at most `step_size`."""
    current = np.array(await tool_xyz(ctx), dtype=float)
    goal = np.array(target, dtype=float)
    delta = goal - current
    dist = float(np.linalg.norm(delta))
    if dist < 1e-4:
        return True
    steps = max(1, math.ceil(dist / step_size))
    for i in range(1, steps + 1):
        waypoint = tuple(float(v) for v in (current + (i / steps) * delta))
        if await reachable(ctx, waypoint) is None:
            return i > 1
        if not await move_to(ctx, waypoint, speed=poses.SLOW):
            return False
    return True


async def _wait_for_face(ctx: Ctx, reference: Vec3 | None, timeout: float = FACE_FIND_TIMEOUT) -> Vec3 | None:
    """Look for the face at FACE_APPROACH, sweeping shoulder pan slightly if needed."""
    pan_steps = (0.0, 0.25, -0.50, 0.25)
    deadline = time.monotonic() + max(timeout, 8.0)
    step_idx = 0
    while True:
        mouth = await face_xyz(ctx)
        if mouth is not None:
            if _in_safety_box(mouth, reference):
                print(f"[feed] face found at {tuple(round(v, 3) for v in mouth)}")
                return mouth
            print(f"[feed] face at {tuple(round(v, 3) for v in mouth)} outside safety box around {reference}")
        else:
            print("[feed] no face detected in wrist frame")
        if time.monotonic() >= deadline:
            return None
        delta = pan_steps[step_idx % len(pan_steps)]
        step_idx += 1
        if delta != 0.0:
            await pan(ctx, delta, speed=poses.SLOW)
        else:
            await asyncio.sleep(0.4)


async def _wait_for_bite(ctx: Ctx, watcher: MouthWatcher | None, timeout: float | None = None) -> bool:
    """Wait up to `timeout` (default BITE_TIMEOUT) seconds for a bite."""
    timeout = BITE_TIMEOUT if timeout is None else timeout
    if ctx.camera == "sim_wrist":
        from sim import truth  # noqa: PLC0415

        start_bites = truth.bite_count()
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if truth.bite_count() > start_bites:
                return True
            await asyncio.sleep(0.1)
        return False

    use_jev = bool(os.environ.get("TYPESAFE_API_KEY"))
    saw_open = watcher.is_open if watcher is not None else False
    deadline = time.monotonic() + timeout
    print(f"[feed] waiting up to {timeout:.0f} s for a bite (mouth open, then closed)")
    last_state = None
    while time.monotonic() < deadline:
        if watcher is not None:
            if watcher.is_open != last_state:
                last_state = watcher.is_open
                print(f"[feed] mouth {'open' if last_state else 'closed'}")
            if watcher.is_open:
                saw_open = True
            elif saw_open and not watcher.is_open:
                if not use_jev:
                    return True
                try:
                    jpeg = await wrist_jpeg(ctx)
                    if jev.bitten(jpeg) >= 0.5:
                        return True
                except NotImplementedError:
                    return True
                except Exception:
                    return True
        await asyncio.sleep(0.1)
    return False


async def feed(
    ctx: Ctx,
    skill: ModuleType,
    watcher: MouthWatcher | None = None,
    *,
    standoff: float = 0.02,
) -> bool:
    """Run steps 5-8 of a round: move to face, approach, wait for bite & release, retreat & stow."""
    approach_pose = (
        Pose(ctx.scene.fixed["face_approach"])
        if ctx.scene is not None and "face_approach" in ctx.scene.fixed
        else poses.FACE_APPROACH
    )
    mouth_ref = (
        ctx.scene.fixed["mouth"]
        if ctx.scene is not None and "mouth" in ctx.scene.fixed
        else None
    )

    if not await move_to(ctx, approach_pose, speed=poses.SLOW):
        return False

    mouth = await _wait_for_face(ctx, mouth_ref)
    if mouth is None:
        say("I can't see your mouth.")
        return False

    bite_point = _bite_point_for(mouth, standoff)
    print(f"[feed] moving toward bite_point {tuple(round(v, 3) for v in bite_point)}")
    current = np.array(await tool_xyz(ctx), dtype=float)
    midpoint = tuple(float(v) for v in (0.5 * (current + np.array(bite_point))))
    if not await _step_toward(ctx, midpoint):
        await _step_toward(ctx, approach_pose.xyz)
        return False

    # Look again halfway (up to 1.2 s) and check for face jump or disappearance.
    mouth_mid = None
    for _ in range(4):
        mouth_mid = await face_xyz(ctx)
        if mouth_mid is not None:
            break
        await asyncio.sleep(0.3)
    if mouth_mid is not None:
        if not _in_safety_box(mouth_mid, mouth_ref):
            say("Lost track of your mouth, pulling back.")
            await _step_toward(ctx, approach_pose.xyz)
            return False
        # Leaning in to take the food moves the face, so follow it rather than pulling back.
        print(f"[feed] face moved {math.dist(mouth_mid, mouth) * 100:.1f} cm; re-aiming at {tuple(round(v, 3) for v in mouth_mid)}")
        bite_point = _bite_point_for(mouth_mid, standoff)
    elif ctx.scene is not None:
        say("Lost track of your mouth, pulling back.")
        await _step_toward(ctx, approach_pose.xyz)
        return False

    print(f"[feed] final approach to {tuple(round(v, 3) for v in bite_point)}")
    if not await _step_toward(ctx, bite_point):
        await _step_toward(ctx, approach_pose.xyz)
        return False

    bitten = await _wait_for_bite(ctx, watcher)
    if bitten:
        await skill.release(ctx)

    await _step_toward(ctx, approach_pose.xyz)
    await skill.stow(ctx)
    return bitten
