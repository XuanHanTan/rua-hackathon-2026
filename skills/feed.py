"""Carry the held food to the face, wait for the bite, release, retreat (spec: One round, steps 5 to 8).

`skill` is any food module with release(ctx) and stow(ctx). Import only from common/ and face/.
"""

from __future__ import annotations

import asyncio
import math
import time
from types import ModuleType

import numpy as np

from common import poses
from common.ctx import Ctx
from common.motion import move_to, settle, wrist_jpeg
from common.poses import Vec3
from common.tts import say
from face.locate import face_xyz

FACE_SEARCH_TIMEOUT_S = 5.0
MAX_FACE_JUMP_M = 0.05
BITE_TIMEOUT_S = 10.0


def compute_bite_point(
    mouth_xyz: Vec3,
    approach_from_xyz: Vec3,
    standoff_m: float = poses.BITE_STANDOFF,
) -> Vec3:
    """Return BITE_POINT `standoff_m` (4-5 cm) in front of the mouth toward `approach_from_xyz`."""
    m = np.asarray(mouth_xyz, dtype=np.float64)
    a = np.asarray(approach_from_xyz, dtype=np.float64)
    vec = a - m
    dist = float(np.linalg.norm(vec))
    direction = np.array([0.0, -1.0, 0.0], dtype=np.float64) if dist < 1e-6 else (vec / dist)
    pt = m + standoff_m * direction
    return (float(pt[0]), float(pt[1]), float(pt[2]))


def is_within_safety_box(
    point_xyz: Vec3,
    startup_mouth_xyz: Vec3 | None,
    half_extent_m: float = poses.SAFETY_BOX,
) -> bool:
    """True if `point_xyz` is within ±`half_extent_m` of `startup_mouth_xyz` on every axis."""
    if startup_mouth_xyz is None:
        return True
    p = np.asarray(point_xyz, dtype=np.float64)
    s = np.asarray(startup_mouth_xyz, dtype=np.float64)
    return bool(np.all(np.abs(p - s) <= half_extent_m))


def interpolate_waypoints(
    start_xyz: Vec3,
    end_xyz: Vec3,
    max_step_m: float = poses.NEAR_FACE_STEP,
) -> list[Vec3]:
    """Generate waypoints from start_xyz (exclusive) to end_xyz (inclusive) in <= max_step_m steps."""
    s = np.asarray(start_xyz, dtype=np.float64)
    e = np.asarray(end_xyz, dtype=np.float64)
    dist = float(np.linalg.norm(e - s))
    if dist < 1e-6:
        return [end_xyz]
    n_steps = max(1, int(math.ceil(dist / max_step_m)))
    return [tuple(float(v) for v in (s + (i / n_steps) * (e - s))) for i in range(1, n_steps + 1)]


async def _move_stepped(
    ctx: Ctx,
    start_xyz: Vec3,
    end_xyz: Vec3,
    *,
    check_abort: bool = True,
) -> Vec3 | None:
    """Move in <= 2 cm steps at SLOW speed (0.25 rad/s). Returns last reached XYZ, or None if aborted/blocked."""
    abort_event = getattr(ctx, "abort_event", None)
    current = start_xyz
    for wp in interpolate_waypoints(start_xyz, end_xyz, poses.NEAR_FACE_STEP):
        if check_abort and abort_event is not None and abort_event.is_set():
            return None
        if not await move_to(ctx, wp, speed=poses.SLOW):
            return None
        current = wp
    return current


async def _locate_safe_mouth(ctx: Ctx, startup_mouth: Vec3 | None) -> Vec3 | None:
    deadline = time.monotonic() + FACE_SEARCH_TIMEOUT_S
    while True:
        mouth = await face_xyz(ctx)
        if mouth is not None and is_within_safety_box(mouth, startup_mouth):
            return mouth
        if time.monotonic() >= deadline:
            return None
        await asyncio.sleep(0.35)


async def _check_bitten(ctx: Ctx) -> bool:
    """Bite = mouth closed (MouthWatcher) and Jev 'bitten?' agrees (fallback: mouth close alone)."""
    watcher = getattr(ctx, "mouth_watcher", None)
    if watcher is not None:
        if watcher.is_open or watcher.closed_duration_s() < 0.2:
            return False
    elif ctx.camera == "sim_wrist":
        try:
            from sim import truth

            if truth.mouth_open():
                return False
        except Exception:
            pass

    try:
        from common.jev import bitten

        jpeg = await wrist_jpeg(ctx)
        return float(bitten(jpeg)) >= 0.5
    except Exception:
        return True


def _approach_and_startup(ctx: Ctx) -> tuple[Vec3, Vec3 | None]:
    fixed = ctx.scene.fixed if ctx.scene is not None else {}
    face_approach = fixed.get("face_approach", poses.FACE_APPROACH.xyz)
    startup_mouth = fixed.get("mouth_at_startup") or fixed.get("mouth") or poses.MOUTH_DEFAULT
    return face_approach, startup_mouth


async def feed(ctx: Ctx, skill: ModuleType) -> bool:
    """Run steps 5-8: FACE_APPROACH -> stepped BITE_POINT -> bite & release -> retreat & stow."""
    face_approach, startup_mouth = _approach_and_startup(ctx)

    # Step 5: Move to FACE_APPROACH, settle, find mouth & compute BITE_POINT.
    if not await move_to(ctx, face_approach, speed=poses.FAST):
        say("Cannot reach face approach pose.")
        return False
    await settle()

    mouth_xyz = await _locate_safe_mouth(ctx, startup_mouth)
    if mouth_xyz is None:
        say("I cannot see your mouth safely. Returning the food.")
        return False

    bite_point = compute_bite_point(mouth_xyz, face_approach)
    if not is_within_safety_box(bite_point, startup_mouth):
        say("Mouth is outside the safety box.")
        return False

    # Step 6: Approach in <= 2 cm steps, pausing halfway to re-verify face_xyz.
    waypoints = interpolate_waypoints(face_approach, bite_point, poses.NEAR_FACE_STEP)
    mid_idx = max(1, len(waypoints) // 2)
    current_xyz = face_approach
    abort_event = getattr(ctx, "abort_event", None)

    for wp in waypoints[:mid_idx]:
        if abort_event is not None and abort_event.is_set():
            await _move_stepped(ctx, current_xyz, face_approach, check_abort=False)
            return False
        if not await move_to(ctx, wp, speed=poses.SLOW):
            await _move_stepped(ctx, current_xyz, face_approach, check_abort=False)
            return False
        current_xyz = wp

    await settle()
    refreshed = await face_xyz(ctx)
    if (
        refreshed is None
        or float(np.linalg.norm(np.asarray(refreshed) - np.asarray(mouth_xyz))) > MAX_FACE_JUMP_M
        or not is_within_safety_box(refreshed, startup_mouth)
    ):
        say("Face moved or lost during approach. Retreating.")
        await _move_stepped(ctx, current_xyz, face_approach, check_abort=False)
        return False

    bite_point = compute_bite_point(refreshed, face_approach)
    if not is_within_safety_box(bite_point, startup_mouth):
        await _move_stepped(ctx, current_xyz, face_approach, check_abort=False)
        return False

    reached = await _move_stepped(ctx, current_xyz, bite_point)
    if reached is None:
        await _move_stepped(ctx, current_xyz, face_approach, check_abort=False)
        return False
    current_xyz = reached

    # Step 7: Hold still up to 10s for bite, then release.
    deadline = time.monotonic() + BITE_TIMEOUT_S
    bitten_ok = False
    while time.monotonic() < deadline:
        if abort_event is not None and abort_event.is_set():
            await _move_stepped(ctx, current_xyz, face_approach, check_abort=False)
            return False
        if await _check_bitten(ctx):
            bitten_ok = True
            break
        await asyncio.sleep(0.1)

    if not bitten_ok:
        say("No bite detected. Pulling back.")
        await _move_stepped(ctx, current_xyz, face_approach, check_abort=False)
        return False

    await skill.release(ctx)
    await settle()

    # Step 8: Retreat slowly to FACE_APPROACH, then stow.
    await _move_stepped(ctx, current_xyz, face_approach, check_abort=False)
    await skill.stow(ctx)
    return True
