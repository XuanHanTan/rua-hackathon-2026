"""One fry from the upright cup, grasped near its top above the rim, pulled straight up.

Contract (spec: Code layout and contracts): pick starts at HOVER above the food with the gripper open
and ends at CARRY holding it, or back at SURVEY returning False. Import only from common/.
"""

from common.ctx import Ctx
from common.scene_map import Food


async def pick(ctx: Ctx, food: Food) -> bool:
    raise NotImplementedError("skills.fries.pick")


async def release(ctx: Ctx) -> None:
    raise NotImplementedError("skills.fries.release")


async def stow(ctx: Ctx) -> None:
    raise NotImplementedError("skills.fries.stow")
