"""Small motion helpers shared by every part. Moves are checked with preview_pose before they run."""

import asyncio

from hebbian_rua.client.contract.station_api import (
    ApproachDirection,
    GraspOrientation,
    NamedApproach,
    PreviewRefused,
    ProjectedPoseOutcome,
    QuaternionOrientation,
)

from common.ctx import Ctx
from common.poses import FAST, HOME, REST_HEIGHT, SETTLE_SECONDS, SLOW, Pose, Vec3


def _grasp(approach: str | Vec3, jaw_yaw: float) -> GraspOrientation:
    direction = (
        NamedApproach(approach) if isinstance(approach, str) else ApproachDirection(list(approach))
    )
    return GraspOrientation(approach=direction, jaw_yaw_radians=jaw_yaw)


def _exact(preview) -> QuaternionOrientation | None:
    if isinstance(preview, PreviewRefused):
        return None
    outcome = preview.outcome
    if isinstance(outcome, ProjectedPoseOutcome) and outcome.within_tolerance:
        return QuaternionOrientation(quaternion=outcome.pose.quaternion)
    return None


async def reachable(
    ctx: Ctx, xyz: Vec3, approach: str | Vec3 | None = None, jaw_yaw: float | None = None
) -> QuaternionOrientation | None:
    """The orientation that reaches xyz exactly with this approach, or None if the arm can't.

    With a jaw yaw, only that yaw is tried; without one, any reachable yaw will do.
    """
    arm = ctx.station.arm(ctx.arm_name)
    if approach is None:
        return _exact(await arm.preview_pose(list(xyz)))
    preview = await arm.preview_pose(list(xyz), _grasp(approach, jaw_yaw or 0.0))
    if (orientation := _exact(preview)) is not None or jaw_yaw is not None or isinstance(preview, PreviewRefused):
        return orientation
    for yaws in preview.jaw_yaw_ranges:
        if yaws.reachable:
            middle = (yaws.from_radians + yaws.to_radians) / 2
            if (orientation := _exact(await arm.preview_pose(list(xyz), _grasp(approach, middle)))) is not None:
                return orientation
    return None


async def move_to(
    ctx: Ctx,
    target: Pose | Vec3,
    approach: str | Vec3 | None = None,
    *,
    speed: float = FAST,
) -> bool:
    """Move the jaws to a Pose, or to an XYZ with an optional approach. False if unreachable or cut short."""
    jaw_yaw = None
    if isinstance(target, Pose):
        xyz, approach, jaw_yaw = target.xyz, target.approach, target.jaw_yaw
    else:
        xyz = target
    orientation = await reachable(ctx, xyz, approach, jaw_yaw)
    if orientation is None:
        print(f"move_to: {xyz} with approach {approach} is out of reach")
        return False
    result = await ctx.arm.move_to_pose(list(xyz), orientation, max_joint_speed=speed)
    if not result.completed or result.was_limited:
        print(f"move_to: {xyz} did not complete: {result.outcome} {result.detail}")
        return False
    return True


async def slide(ctx: Ctx, offset: Vec3, *, speed: float = SLOW) -> bool:
    """Move the jaws by `offset` metres while keeping the gripper's orientation exactly."""
    tool = (await ctx.station.arm(ctx.arm_name).state()).tool
    target = [p + d for p, d in zip(tool.position, offset, strict=True)]
    orientation = QuaternionOrientation(quaternion=tool.quaternion)
    if _exact(await ctx.station.arm(ctx.arm_name).preview_pose(target, orientation)) is None:
        print(f"slide: {offset} from {tool.position} is out of reach")
        return False
    result = await ctx.arm.move_to_pose(target, orientation, max_joint_speed=speed)
    return result.completed and not result.was_limited


async def pan(ctx: Ctx, radians: float, *, speed: float = SLOW) -> bool:
    """Turn only the shoulder pan joint by `radians`."""
    joints = list((await ctx.station.arm(ctx.arm_name).state()).measured_joints)
    joints[0] += radians
    result = await ctx.arm.move_to_joints(joints, max_joint_speed=speed)
    return result.completed and not result.was_limited


async def leave_rest(ctx: Ctx) -> None:
    """From the rest pose (jaws almost on the table) a fast first move trips the tracking guard."""
    if (await tool_xyz(ctx))[2] < REST_HEIGHT:
        if not await move_to(ctx, HOME, speed=SLOW):
            raise RuntimeError("Could not lift the arm out of its rest pose")


async def gripper(ctx: Ctx, opening: float) -> bool:
    """0 closed to 1 open. Completes on arrival or on contact."""
    return (await ctx.arm.set_gripper(opening)).completed


async def settle() -> None:
    """Wait for the arm to stop before taking a photo that gets measured."""
    await asyncio.sleep(SETTLE_SECONDS)


async def wrist_jpeg(ctx: Ctx) -> bytes:
    return (await ctx.station.camera_jpeg(ctx.camera)).jpeg


async def tool_xyz(ctx: Ctx) -> Vec3:
    """Where the jaws are now, from forward kinematics."""
    tool = (await ctx.station.arm(ctx.arm_name).state()).tool
    if tool is None:
        raise RuntimeError("The arm has no pose yet; is it enabled?")
    return tuple(tool.position)
